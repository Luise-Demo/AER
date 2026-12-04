"""Train the Phase-A cortical-region and long-horizon control matrix."""

from __future__ import annotations



import argparse
import copy

from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils.local_artifacts import load_checkpoint
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import (
    NormalizationStats,
    absolute_path,
    fit_normalization,
    load_config,
    prepare_splits,
    session_path_from_config,
    write_json,
)
from src.body.evaluation.reaching_dynamics_controls import (
    evaluate_latent_with_controls,
    select_local_linear_window,
)
from src.body.models.reaching_decoders import DirectGRUDecoder, LatentVelocityModel
from src.body.trainers.reaching import aligned_for_lag, resolve_device, select_ridge_lag
from src.body.trainers.reaching_dynamics import (
    _arm_dynamics,
    fit_direct_future_gru,
    fit_latent_arm,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/dynamics_controls.yaml")
    parser.add_argument("--session")
    parser.add_argument("--region", default="all-regions")
    parser.add_argument("--arm", default="all-arms")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalization_from_json(value: Mapping[str, Any]) -> NormalizationStats:
    return NormalizationStats(
        **{key: np.asarray(item, dtype=np.float64) for key, item in value.items()}
    )


def _load_latent_checkpoint(
    checkpoint_path: Path,
    *,
    config: Mapping[str, Any],
    arm: str,
    input_dim: int,
    device: torch.device,
) -> LatentVelocityModel:
    model_config = config["latent_model"]
    latent_dim = int(model_config["latent_dim"])
    model = LatentVelocityModel(
        int(input_dim),
        projection_dim=int(model_config["projection_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        latent_dim=latent_dim,
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        dynamics=_arm_dynamics(config, arm, latent_dim),
    ).to(device)
    checkpoint = load_checkpoint(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return model


def _regions(config: Mapping[str, Any], request: str) -> list[str]:
    configured = [str(value) for value in config["phase_a"]["regions"]]
    if request == "all-regions":
        return configured
    normalized = "all" if request.lower() == "all" else request.upper()
    if normalized not in configured:
        raise ValueError(f"Unknown region {request!r}; choices={configured}")
    return [normalized]


def _arms(config: Mapping[str, Any], request: str) -> list[str]:
    configured = [str(value) for value in config["phase_a"]["arms"]]
    if request == "all-arms":
        return configured
    if request not in configured:
        raise ValueError(f"Unknown arm {request!r}; choices={configured}")
    return [request]


def main() -> None:
    args = parse_args()
    base_config, config_path = load_config(args.config)
    session_path = session_path_from_config(base_config, args.session)
    root = (
        absolute_path(args.output_dir)
        if args.output_dir
        else absolute_path(base_config["outputs"]["control_root"]) / session_path.stem
    )
    root.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    run_summary: dict[str, Any] = {
        "config": str(config_path),
        "session": session_path.stem,
        "seed": int(args.seed),
        "regions": {},
    }
    for region in _regions(base_config, args.region):
        config = copy.deepcopy(base_config)
        config["data"]["neural_region"] = region
        region_root = root / region
        region_root.mkdir(parents=True, exist_ok=True)
        (region_root / "resolved_config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        splits, metadata = prepare_splits(
            config, session_override=args.session, use_cache=not args.no_cache
        )
        expected_channels = 192 if region == "all" else 96
        actual_channels = int(splits["train"].spikes.shape[1])
        if actual_channels != expected_channels:
            raise ValueError(
                f"Source {region} metadata resolved {actual_channels} channels; "
                f"expected {expected_channels}."
            )
        write_json(region_root / "dataset_metadata.json", metadata)
        stats = fit_normalization(splits["train"])
        write_json(region_root / "source_normalization.json", stats.to_json())
        lag_path = region_root / "lag_selection.json"
        if lag_path.exists() and not args.force:
            lag_record = _read(lag_path)
            lag_ms = float(lag_record["selected_behavior_lag_ms"])
        else:
            lag_ms, lag_rows = select_ridge_lag(splits, stats, config)
            lag_record = {
                "selection_split": "validation",
                "selected_behavior_lag_ms": float(lag_ms),
                "candidates": lag_rows,
                "region": region,
            }
            write_json(lag_path, lag_record)

        region_summary: dict[str, Any] = {
            "num_channels": actual_channels,
            "behavior_lag_ms": lag_ms,
            "arms": {},
        }
        aligned = aligned_for_lag(
            splits,
            stats,
            lag_ms=lag_ms,
            stride_ms=float(config["preprocessing"]["stride_ms"]),
        )
        for arm in _arms(config, args.arm):
            if arm == "direct_future_gru":
                directory = region_root / arm / f"seed{int(args.seed)}"
                metrics_path = directory / "metrics.json"
                if metrics_path.exists() and (directory / "best_checkpoint.pt").exists() and not args.force:
                    metrics = _read(metrics_path)
                else:
                    metrics, _ = fit_direct_future_gru(
                        splits,
                        stats,
                        config,
                        lag_ms=lag_ms,
                        seed=args.seed,
                        device=device,
                        output_dir=directory,
                    )
                region_summary["arms"][arm] = {
                    "current_mean_r2": metrics["test"]["current"]["mean_r2"],
                    "metrics": str(metrics_path),
                }
                continue

            directory = region_root / "latent" / arm / f"seed{int(args.seed)}"
            metrics_path = directory / "metrics.json"
            checkpoint_path = directory / "best_checkpoint.pt"
            if metrics_path.exists() and checkpoint_path.exists() and not args.force:
                metrics = _read(metrics_path)
                checkpoint_stats = _normalization_from_json(metrics["normalization"])
                if not np.allclose(checkpoint_stats.neural_mean, stats.neural_mean):
                    raise ValueError(f"Normalization mismatch while resuming {directory}.")
                model = _load_latent_checkpoint(
                    checkpoint_path,
                    config=config,
                    arm=arm,
                    input_dim=actual_channels,
                    device=device,
                )
            else:
                metrics, model, _ = fit_latent_arm(
                    splits,
                    stats,
                    config,
                    arm=arm,
                    lag_ms=lag_ms,
                    seed=args.seed,
                    device=device,
                    output_dir=directory,
                )
            candidates = tuple(
                int(value)
                for value in config["temporal_controls"]["local_linear_window_candidates"]
            )
            validation_controls, _ = evaluate_latent_with_controls(
                model,
                aligned["validation"],
                stats,
                config,
                device,
                local_linear_windows=candidates,
            )
            selected_window = select_local_linear_window(
                validation_controls,
                candidates=candidates,
                selection_horizons=tuple(
                    int(value)
                    for value in config["temporal_controls"]["selection_horizon_steps"]
                ),
            )
            test_controls, control_arrays = evaluate_latent_with_controls(
                model,
                aligned["test"],
                stats,
                config,
                device,
                local_linear_windows=candidates,
            )
            extended = {
                "arm": arm,
                "seed": int(args.seed),
                "region": region,
                "selected_behavior_lag_ms": lag_ms,
                "local_linear_selection_split": "validation",
                "selected_local_linear_window": selected_window,
                "local_linear_window_candidates": list(candidates),
                "validation": validation_controls,
                "test": test_controls,
            }
            write_json(directory / "extended_controls_metrics.json", extended)
            np.savez_compressed(
                directory / "extended_control_latents.npz",
                indices=control_arrays["indices"],
                current_latent=control_arrays["current_latent"],
                truth_future_velocity_mm_s=control_arrays["truth_future_velocity_mm_s"],
            )
            region_summary["arms"][arm] = {
                "current_mean_r2": metrics["test"]["current"]["mean_r2"],
                "selected_local_linear_window": selected_window,
                "metrics": str(metrics_path),
                "controls": str(directory / "extended_controls_metrics.json"),
            }
        run_summary["regions"][region] = region_summary
        write_json(root / f"run_summary_seed{int(args.seed)}.json", run_summary)
        print(
            f"region={region} channels={actual_channels} lag_ms={lag_ms:g} "
            f"seed={args.seed} arms={list(region_summary['arms'])}"
        )
    print(f"config={config_path}")
    print(f"output_root={root}")


if __name__ == "__main__":
    main()
