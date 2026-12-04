"""Re-evaluate representative Stage-1 checkpoints with the current code."""

from __future__ import annotations



import argparse

from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils.local_artifacts import load_checkpoint
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import (
    absolute_path,
    fit_normalization,
    load_config,
    prepare_splits,
    write_json,
)
from src.body.models.reaching_decoders import DirectGRUDecoder, LatentVelocityModel
from src.body.trainers.reaching import aligned_for_lag, evaluate_direct_gru, resolve_device
from src.body.trainers.reaching_dynamics import (
    _arm_dynamics,
    evaluate_direct_future_gru,
    evaluate_latent_model,
)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/dynamics.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="outputs/reaching/dynamics_controls/checkpoint_reproducibility.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    session = str(config["data"]["session"])
    root = absolute_path(config["outputs"]["experiment_root"]) / session
    splits, _ = prepare_splits(config, use_cache=True)
    stats = fit_normalization(splits["train"])
    lag_ms = float(_read(root / "ridge" / "metrics.json")["selected_behavior_lag_ms"])
    aligned = aligned_for_lag(
        splits,
        stats,
        lag_ms=lag_ms,
        stride_ms=float(config["preprocessing"]["stride_ms"]),
    )
    device = resolve_device(args.device)
    model_config = config["latent_model"]
    input_dim = int(aligned["train"].spikes.shape[1])
    checks: list[dict[str, Any]] = []

    # Direct current GRU.
    directory = root / "gru" / "seed0"
    stored = _read(directory / "metrics.json")
    gru_config = config["gru"]
    direct = DirectGRUDecoder(
        input_dim,
        projection_dim=int(gru_config["projection_dim"]),
        hidden_dim=int(gru_config["hidden_dim"]),
        num_layers=int(gru_config["num_layers"]),
        dropout=float(gru_config["dropout"]),
    ).to(device)
    direct.load_state_dict(
        load_checkpoint(directory / "best_checkpoint.pt", map_location=device, weights_only=False)["model_state"]
    )
    recomputed, _ = evaluate_direct_gru(direct, aligned["test"], stats, config, device)
    checks.append(
        {
            "model": "direct_gru",
            "metric": "test_current_mean_r2",
            "stored": float(stored["test"]["mean_r2"]),
            "recomputed": float(recomputed["mean_r2"]),
        }
    )
    del direct

    for arm in ("m3_no_dynamics", "m6_nonlinear_future"):
        directory = root / "latent" / arm / "seed0"
        stored = _read(directory / "metrics.json")
        latent_dim = int(model_config["latent_dim"])
        model = LatentVelocityModel(
            input_dim,
            projection_dim=int(model_config["projection_dim"]),
            hidden_dim=int(model_config["hidden_dim"]),
            latent_dim=latent_dim,
            num_layers=int(model_config["num_layers"]),
            dropout=float(model_config["dropout"]),
            dynamics=_arm_dynamics(config, arm, latent_dim),
        ).to(device)
        model.load_state_dict(
            load_checkpoint(directory / "best_checkpoint.pt", map_location=device, weights_only=False)["model_state"]
        )
        recomputed, _ = evaluate_latent_model(model, aligned["test"], stats, config, device)
        checks.append(
            {
                "model": arm,
                "metric": "test_current_mean_r2_common_K32_origins",
                "stored": float(stored["test"]["future_velocity"]["identity"]["32"]["num_samples"]),
                "recomputed": float(recomputed["future_velocity"]["identity"]["32"]["num_samples"]),
                "comparison_kind": "timeline_origin_count",
            }
        )
        future_method = "learned" if arm == "m6_nonlinear_future" else "identity"
        checks.append(
            {
                "model": arm,
                "metric": "test_future_128ms_mean_r2",
                "stored": float(stored["test"]["future_velocity"][future_method]["32"]["mean_r2"]),
                "recomputed": float(recomputed["future_velocity"][future_method]["32"]["mean_r2"]),
            }
        )
        del model

    directory = root / "direct_future_gru" / "seed0"
    stored = _read(directory / "metrics.json")
    direct_future = DirectGRUDecoder(
        input_dim,
        projection_dim=int(model_config["projection_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        future_steps=int(config["evaluation"]["rollout_steps"]),
    ).to(device)
    direct_future.load_state_dict(
        load_checkpoint(directory / "best_checkpoint.pt", map_location=device, weights_only=False)["model_state"]
    )
    recomputed, _ = evaluate_direct_future_gru(
        direct_future, aligned["test"], stats, config, device
    )
    checks.append(
        {
            "model": "direct_future_gru",
            "metric": "test_future_128ms_mean_r2",
            "stored": float(stored["test"]["future_velocity"]["32"]["mean_r2"]),
            "recomputed": float(recomputed["future_velocity"]["32"]["mean_r2"]),
        }
    )
    for check in checks:
        check["absolute_difference"] = abs(float(check["stored"]) - float(check["recomputed"]))
        check["passed"] = check["absolute_difference"] <= 1e-7
    result = {
        "config": str(config_path),
        "session": session,
        "checkpoint_code_reproducible": all(bool(check["passed"]) for check in checks),
        "tolerance": 1e-7,
        "checks": checks,
    }
    write_json(absolute_path(args.output), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["checkpoint_code_reproducible"]:
        raise RuntimeError("Existing reaching checkpoints did not reproduce.")


if __name__ == "__main__":
    main()
