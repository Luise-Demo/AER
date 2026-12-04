"""Run Stage-2 through Stage-4 reaching latent-dynamics ablations."""

from __future__ import annotations

import argparse

from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import (
    absolute_path,
    fit_normalization,
    load_config,
    prepare_splits,
    session_path_from_config,
    write_json,
)
from src.body.evaluation.reaching_diagnostics import save_latent_diagnostics
from src.body.trainers.reaching import aligned_for_lag, resolve_device
from src.body.trainers.reaching_dynamics import (
    extract_latent_timeline,
    fit_direct_future_gru,
    fit_latent_arm,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/dynamics.yaml")
    parser.add_argument(
        "--arm",
        default="core",
        help="One arm, direct_future_gru, core (M3-M6), or all (includes nonlinear).",
    )
    parser.add_argument("--session")
    parser.add_argument("--lag-ms", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir")
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _selected_lag(root: Path, override: float | None) -> float:
    if override is not None:
        return float(override)
    path = root / "ridge" / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"Run validation-only Ridge lag selection first: {path}")
    return float(_load_json(path)["selected_behavior_lag_ms"])


def _direct_gru_gate(root: Path, seed: int) -> float:
    path = root / "gru" / f"seed{int(seed)}" / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"Run the direct GRU baseline before dynamics: {path}")
    score = float(_load_json(path)["test"]["mean_r2"])
    if score < 0.30:
        raise RuntimeError(
            f"Direct GRU test mean R2={score:.4f} < 0.30; Stage 2-4 are gated."
        )
    return score


def _arms(config: Mapping[str, Any], request: str) -> list[str]:
    if request == "direct_future_gru":
        return [request]
    if request == "core":
        return [
            "m3_no_dynamics",
            "m4_one_step",
            "m5_multi_step",
            "m6_multi_step_future",
        ]
    if request == "all":
        return [
            "direct_future_gru",
            "m3_no_dynamics",
            "m4_one_step",
            "m5_multi_step",
            "m6_multi_step_future",
            "m6_nonlinear_future",
        ]
    if request not in config["ablation_arms"]:
        raise ValueError(f"Unknown arm {request!r}; choices={list(config['ablation_arms'])}")
    return [request]


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    session_path = session_path_from_config(config, args.session)
    baseline_root = (
        absolute_path(args.output_dir)
        if args.output_dir
        else absolute_path(config["outputs"]["experiment_root"]) / session_path.stem
    )
    baseline_root.mkdir(parents=True, exist_ok=True)
    (baseline_root / "resolved_dynamics_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    splits, metadata = prepare_splits(
        config, session_override=args.session, use_cache=not args.no_cache
    )
    write_json(baseline_root / "dataset_metadata.json", metadata)
    stats = fit_normalization(splits["train"])
    lag_ms = _selected_lag(baseline_root, args.lag_ms)
    direct_score = _direct_gru_gate(baseline_root, args.seed)
    device = resolve_device(args.device)
    aligned = aligned_for_lag(
        splits,
        stats,
        lag_ms=lag_ms,
        stride_ms=float(config["preprocessing"]["stride_ms"]),
    )
    requested = _arms(config, args.arm)
    summary = {
        "session": session_path.stem,
        "seed": int(args.seed),
        "behavior_lag_ms": lag_ms,
        "direct_gru_test_mean_r2": direct_score,
        "arms": {},
    }
    for arm in requested:
        if arm == "direct_future_gru":
            directory = baseline_root / "direct_future_gru" / f"seed{int(args.seed)}"
            metrics, predictions = fit_direct_future_gru(
                splits,
                stats,
                config,
                lag_ms=lag_ms,
                seed=args.seed,
                device=device,
                output_dir=directory,
            )
            np.savez_compressed(
                directory / "test_predictions.npz",
                indices=predictions["indices"],
                truth=predictions["truth"],
                prediction=predictions["prediction"],
            )
            summary["arms"][arm] = metrics
            write_json(baseline_root / "dynamics_run_summary.json", summary)
            continue

        directory = baseline_root / "latent" / arm / f"seed{int(args.seed)}"
        metrics, model, diagnostics = fit_latent_arm(
            splits,
            stats,
            config,
            arm=arm,
            lag_ms=lag_ms,
            seed=args.seed,
            device=device,
            output_dir=directory,
        )
        train_latent = extract_latent_timeline(
            model,
            aligned["train"],
            config,
            device,
            sample_step=int(config["latent_model"]["training_sample_stride"]),
        )
        save_latent_diagnostics(
            model,
            train_latent=train_latent,
            test_diagnostics=diagnostics,
            test_split=aligned["test"],
            config=config,
            device=device,
            output_dir=directory / "diagnostics",
            session_name=session_path.stem,
            arm=arm,
            seed=args.seed,
        )
        np.savez_compressed(
            directory / "test_current_predictions_and_latents.npz",
            indices=diagnostics["indices"],
            truth=diagnostics["truth_current"],
            prediction=diagnostics["prediction_current"],
            latent=diagnostics["latent"],
        )
        summary["arms"][arm] = metrics
        write_json(baseline_root / "dynamics_run_summary.json", summary)
        if arm == "m3_no_dynamics":
            m3_score = float(metrics["test"]["current"]["mean_r2"])
            if m3_score < max(0.30, direct_score - 0.15):
                raise RuntimeError(
                    f"M3 bottleneck gate failed: M3={m3_score:.4f}, direct GRU={direct_score:.4f}. "
                    "Inspect latent capacity/optimization before dynamics."
                )
    print(f"config={config_path}")
    print(f"session={session_path.stem} lag_ms={lag_ms:g} seed={args.seed}")
    for arm, metrics in summary["arms"].items():
        if arm == "direct_future_gru":
            score = metrics["test"]["current"]["mean_r2"]
        else:
            score = metrics["test"]["current"]["mean_r2"]
        print(f"arm={arm} test_current_mean_r2={score:.4f}")
    print(f"output_dir={baseline_root}")


if __name__ == "__main__":
    main()
