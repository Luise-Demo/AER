"""Run Stage-1 persistence, Wiener/Ridge, and direct-GRU baselines."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.body.data.odoherty_reaching import (
    absolute_path,
    align_and_normalize,
    fit_normalization,
    load_config,
    prepare_splits,
    session_path_from_config,
    write_json,
)
from src.body.trainers.reaching import (
    fit_direct_gru,
    persistence_metrics,
    resolve_device,
    save_ridge_model,
    select_and_evaluate_ridge,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/baselines.yaml")
    parser.add_argument("--stage", choices=("persistence", "ridge", "gru", "all"), default="all")
    parser.add_argument("--session")
    parser.add_argument("--lag-ms", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir")
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def _plot_predictions(
    values: Mapping[str, np.ndarray], output: Path, stride_ms: float, title: str
) -> None:
    truth = np.asarray(values["truth"])
    prediction = np.asarray(values["prediction"])
    duration = min(len(truth), int(round(20_000.0 / float(stride_ms))))
    time_s = np.arange(duration) * float(stride_ms) / 1000.0
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), constrained_layout=True)
    for axis_index, label in enumerate(("vx", "vy")):
        axes[axis_index].plot(time_s, truth[:duration, axis_index], label="true", linewidth=0.8)
        axes[axis_index].plot(
            time_s, prediction[:duration, axis_index], label="predicted", linewidth=0.8, alpha=0.85
        )
        axes[axis_index].set_ylabel(f"{label} (mm/s)")
    axes[0].legend(ncol=2)
    dt = float(stride_ms) / 1000.0
    truth_position = np.cumsum(truth * dt, axis=0)
    prediction_position = np.cumsum(prediction * dt, axis=0)
    axes[2].plot(truth_position[:, 0], truth_position[:, 1], label="true integration", linewidth=0.6)
    axes[2].plot(
        prediction_position[:, 0], prediction_position[:, 1], label="predicted integration", linewidth=0.6
    )
    axes[2].set(xlabel="relative x (mm)", ylabel="relative y (mm)")
    axes[2].legend(ncol=2)
    fig.suptitle(title)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _read_selected_lag(root: Path) -> float:
    path = root / "ridge" / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Ridge lag selection is required before GRU training: {path}"
        )
    from src.body.utils import artifact_json as json
    return float(json.loads(path.read_text(encoding="utf-8"))["selected_behavior_lag_ms"])


def run_persistence(
    splits,
    config: Mapping[str, Any],
    output_root: Path,
    lag_ms: float,
) -> dict[str, Any]:
    stats = fit_normalization(splits["train"])
    aligned, _ = align_and_normalize(
        splits,
        lag_ms=float(lag_ms),
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        stats=stats,
    )
    horizons = tuple(int(value) for value in config["evaluation"]["future_horizon_steps"])
    metrics = {
        "model": "velocity_persistence",
        "behavior_lag_ms": float(lag_ms),
        "horizon_steps": list(horizons),
        "horizon_ms": [float(step * float(config["preprocessing"]["stride_ms"])) for step in horizons],
        "validation": persistence_metrics(aligned["validation"], horizons),
        "test": persistence_metrics(aligned["test"], horizons),
    }
    directory = output_root / "persistence"
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "metrics.json", metrics)
    return metrics


def run_ridge(splits, config: Mapping[str, Any], output_root: Path) -> dict[str, Any]:
    metrics, predictions, model, offsets, _ = select_and_evaluate_ridge(splits, config)
    directory = output_root / "ridge"
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "metrics.json", metrics)
    save_ridge_model(directory / "best_model.npz", model, offsets, metrics)
    _plot_predictions(
        predictions,
        directory / "test_velocity_and_integrated_trajectory.png",
        float(config["preprocessing"]["stride_ms"]),
        "Wiener/Ridge test decoding",
    )
    return metrics


def run_gru(
    splits,
    config: Mapping[str, Any],
    output_root: Path,
    *,
    lag_ms: float,
    seed: int,
    device_name: str,
) -> dict[str, Any]:
    stats = fit_normalization(splits["train"])
    directory = output_root / "gru" / f"seed{int(seed)}"
    metrics, predictions = fit_direct_gru(
        splits,
        stats,
        config,
        lag_ms=float(lag_ms),
        seed=int(seed),
        device=resolve_device(device_name),
        output_dir=directory,
    )
    _plot_predictions(
        predictions,
        directory / "test_velocity_and_integrated_trajectory.png",
        float(config["preprocessing"]["stride_ms"]),
        f"Direct GRU test decoding (seed={seed})",
    )
    return metrics


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    session_path = session_path_from_config(config, args.session)
    output_root = (
        absolute_path(args.output_dir)
        if args.output_dir
        else absolute_path(config["outputs"]["experiment_root"]) / session_path.stem
    )
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    splits, metadata = prepare_splits(
        config, session_override=args.session, use_cache=not args.no_cache
    )
    write_json(output_root / "dataset_metadata.json", metadata)
    print(
        f"session={session_path.stem} train={len(splits['train'].spikes)} "
        f"validation={len(splits['validation'].spikes)} test={len(splits['test'].spikes)}"
    )
    print(f"cache={metadata['cache_path']} hit={metadata['cache_hit']}")

    selected_lag = args.lag_ms
    if args.stage in {"ridge", "all"}:
        ridge = run_ridge(splits, config, output_root)
        selected_lag = float(ridge["selected_behavior_lag_ms"])
        print(
            f"ridge lag_ms={selected_lag:g} test_mean_r2={ridge['test']['mean_r2']:.4f}"
        )
    if args.stage in {"persistence", "all"}:
        if selected_lag is None:
            selected_lag = 0.0
        persistence = run_persistence(splits, config, output_root, selected_lag)
        print(
            "persistence "
            f"test_mean_r2={persistence['test']['current']['mean_r2']:.4f}"
        )
    if args.stage in {"gru", "all"}:
        if selected_lag is None:
            selected_lag = _read_selected_lag(output_root)
        gru = run_gru(
            splits,
            config,
            output_root,
            lag_ms=selected_lag,
            seed=args.seed,
            device_name=args.device,
        )
        print(f"gru test_mean_r2={gru['test']['mean_r2']:.4f}")
    print(f"config={config_path}")
    print(f"output_dir={output_root}")


if __name__ == "__main__":
    main()
