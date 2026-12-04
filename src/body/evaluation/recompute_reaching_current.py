"""Recompute full-timeline current metrics from saved latent checkpoints."""

from __future__ import annotations



import argparse

from pathlib import Path
import sys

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
    session_path_from_config,
    write_json,
)
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.trainers.reaching import aligned_for_lag, resolve_device
from src.body.trainers.reaching_dynamics import _arm_dynamics, evaluate_current_only


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/dynamics.yaml")
    parser.add_argument("--session")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, _ = load_config(args.config)
    session_path = session_path_from_config(config, args.session)
    root = (
        absolute_path(args.output_dir)
        if args.output_dir
        else absolute_path(config["outputs"]["experiment_root"]) / session_path.stem
    )
    ridge = json.loads((root / "ridge" / "metrics.json").read_text(encoding="utf-8"))
    lag_ms = float(ridge["selected_behavior_lag_ms"])
    splits, _ = prepare_splits(config, session_override=args.session, use_cache=True)
    stats = fit_normalization(splits["train"])
    aligned = aligned_for_lag(
        splits,
        stats,
        lag_ms=lag_ms,
        stride_ms=float(config["preprocessing"]["stride_ms"]),
    )
    model_config = config["latent_model"]
    latent_dim = int(model_config["latent_dim"])
    device = resolve_device(args.device)
    updated = []
    for arm in config["ablation_arms"]:
        for checkpoint_path in sorted((root / "latent" / arm).glob("seed*/best_checkpoint.pt")):
            model = LatentVelocityModel(
                aligned["train"].spikes.shape[1],
                projection_dim=int(model_config["projection_dim"]),
                hidden_dim=int(model_config["hidden_dim"]),
                latent_dim=latent_dim,
                num_layers=int(model_config["num_layers"]),
                dropout=float(model_config["dropout"]),
                dynamics=_arm_dynamics(config, arm, latent_dim),
            ).to(device)
            checkpoint = load_checkpoint(
                checkpoint_path, map_location=device, weights_only=False
            )
            model.load_state_dict(checkpoint["model_state"])
            metrics_path = checkpoint_path.parent / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            metrics["validation"]["current"] = evaluate_current_only(
                model, aligned["validation"], stats, config, device
            )
            metrics["test"]["current"] = evaluate_current_only(
                model, aligned["test"], stats, config, device
            )
            metrics["current_timeline_recomputed_without_future_truncation"] = True
            write_json(metrics_path, metrics)
            updated.append(str(metrics_path))
            print(
                f"updated arm={arm} seed={checkpoint['seed']} "
                f"test_samples={metrics['test']['current']['num_samples']}"
            )
    print(f"updated_files={len(updated)}")


if __name__ == "__main__":
    main()
