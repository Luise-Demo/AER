"""Generate Stage-0 sanity artifacts for one O'Doherty/Sabes session."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.body.data.odoherty_reaching import (
    absolute_path,
    build_continuous_splits,
    load_config,
    load_session,
    summary_dict,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/base.yaml")
    parser.add_argument("--session", help="Override data.session in the YAML file.")
    parser.add_argument("--output-dir", help="Override outputs/reaching/sanity/<session>.")
    return parser.parse_args()


def _session_path(config: dict[str, Any], override: str | None) -> Path:
    root = absolute_path(config["data"]["root"])
    session = override or str(config["data"]["session"])
    path = Path(session)
    if path.suffix != ".mat":
        path = path.with_suffix(".mat")
    return path if path.is_absolute() else root / path


def _save_trajectory(position: np.ndarray, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)
    axis.plot(position[:, 0], position[:, 1], linewidth=0.35, alpha=0.8)
    axis.set(xlabel="fingertip x (mm)", ylabel="fingertip y (mm)", title="2D fingertip trajectory")
    axis.set_aspect("equal", adjustable="box")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _selected_channels(spikes: np.ndarray, count: int, seed: int) -> np.ndarray:
    active = np.flatnonzero(spikes.sum(axis=0) > 0)
    if len(active) < count:
        raise ValueError(f"Only {len(active)} active channels; requested {count}.")
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(active, size=count, replace=False))


def _save_neural_traces(
    times: np.ndarray,
    spikes: np.ndarray,
    channels: np.ndarray,
    names: tuple[str, ...],
    output: Path,
    duration_s: float,
) -> None:
    selected = times <= times[0] + float(duration_s)
    relative = times[selected] - times[0]
    fig, axes = plt.subplots(len(channels), 1, figsize=(11, 1.7 * len(channels)), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for axis, channel in zip(axes, channels):
        axis.plot(relative, spikes[selected, channel], linewidth=0.6)
        axis.set_ylabel(names[int(channel)])
    axes[-1].set_xlabel("time from split start (s)")
    axes[0].set_title("Causal binned threshold-crossing counts")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _save_velocity(times: np.ndarray, velocity: np.ndarray, output: Path, duration_s: float) -> None:
    selected = times <= times[0] + float(duration_s)
    relative = times[selected] - times[0]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, constrained_layout=True)
    axes[0].plot(relative, velocity[selected, 0], linewidth=0.7, color="tab:blue")
    axes[1].plot(relative, velocity[selected, 1], linewidth=0.7, color="tab:orange")
    axes[0].set(ylabel="vx (mm/s)", title="Fingertip velocity")
    axes[1].set(xlabel="time from split start (s)", ylabel="vy (mm/s)")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _save_population_speed(
    times: np.ndarray,
    spikes: np.ndarray,
    velocity: np.ndarray,
    output: Path,
    duration_s: float,
) -> None:
    population = spikes.sum(axis=1)
    speed = np.linalg.norm(velocity, axis=1)
    selected = times <= times[0] + float(duration_s)
    relative = times[selected] - times[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    left_rate = axes[0]
    left_speed = left_rate.twinx()
    left_rate.plot(relative, population[selected], linewidth=0.55, color="tab:purple", label="population count")
    left_speed.plot(relative, speed[selected], linewidth=0.7, color="tab:green", alpha=0.8, label="speed")
    left_rate.set(xlabel="time (s)", ylabel="population count", title="Population activity and movement speed")
    left_speed.set_ylabel("speed (mm/s)")
    # Thin the scatter deterministically so the diagnostic remains readable.
    step = max(1, len(speed) // 30000)
    axes[1].hexbin(population[::step], speed[::step], gridsize=50, mincnt=1, cmap="viridis")
    axes[1].set(xlabel="population count", ylabel="speed (mm/s)", title="Population count vs speed")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _save_channel_velocity(
    spikes: np.ndarray,
    velocity: np.ndarray,
    channels: np.ndarray,
    names: tuple[str, ...],
    output: Path,
) -> None:
    fig, axes = plt.subplots(len(channels), 2, figsize=(10, 2.5 * len(channels)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    step = max(1, len(velocity) // 20000)
    for row, channel in enumerate(channels):
        for axis_index, label in enumerate(("vx", "vy")):
            axes[row, axis_index].hexbin(
                spikes[::step, channel], velocity[::step, axis_index], gridsize=35, mincnt=1, cmap="magma"
            )
            axes[row, axis_index].set(
                xlabel=f"{names[int(channel)]} count", ylabel=f"{label} (mm/s)"
            )
    fig.suptitle("Selected channel activity vs velocity")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(config: dict[str, Any], session_path: Path, output_dir: Path) -> dict[str, Any]:
    data = config["data"]
    preprocessing = config["preprocessing"]
    split_config = config["split"]
    diagnostics = config["diagnostics"]
    session = load_session(session_path, neural_source=str(data["neural_source"]))
    splits = build_continuous_splits(
        session,
        bin_window_ms=float(preprocessing["bin_window_ms"]),
        stride_ms=float(preprocessing["stride_ms"]),
        split_fractions=tuple(float(value) for value in split_config["fractions"]),
        velocity_smoothing_ms=float(preprocessing["velocity_smoothing_ms"]),
    )
    summary = summary_dict(session, splits)
    summary.update(
        {
            "neural_source": data["neural_source"],
            "neural_feature_sampling_rate_hz": 1000.0 / float(preprocessing["stride_ms"]),
            "bin_window_ms": float(preprocessing["bin_window_ms"]),
            "stride_ms": float(preprocessing["stride_ms"]),
            "velocity_method": "split-local numpy.gradient(edge_order=2)",
            "velocity_smoothing": {
                "method": "causal_moving_average" if float(preprocessing["velocity_smoothing_ms"]) > 0 else "none",
                "window_ms": float(preprocessing["velocity_smoothing_ms"]),
            },
            "timestamp_alignment": {
                "behavior_grid_matches_feature_grid": True,
                "max_behavior_grid_error_s": float(
                    max(
                        np.max(np.abs(np.diff(value.neural_times_s) - float(preprocessing["stride_ms"]) / 1000.0))
                        for value in splits.values()
                    )
                ),
            },
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "dataset_summary.json", summary)

    train = splits["train"]
    channels = _selected_channels(
        train.spikes,
        min(int(diagnostics["num_channels"]), train.spikes.shape[1]),
        int(diagnostics["seed"]),
    )
    duration = float(diagnostics["trace_duration_s"])
    _save_trajectory(session.finger_position_mm, output_dir / "figure1_fingertip_trajectory.png")
    _save_neural_traces(
        train.neural_times_s,
        train.spikes,
        channels,
        session.channel_names,
        output_dir / "figure2_binned_neural_activity.png",
        duration,
    )
    _save_velocity(
        train.neural_times_s,
        train.velocity_mm_s,
        output_dir / "figure3_velocity.png",
        duration,
    )
    _save_population_speed(
        train.neural_times_s,
        train.spikes,
        train.velocity_mm_s,
        output_dir / "figure4_population_vs_speed.png",
        duration,
    )
    _save_channel_velocity(
        train.spikes,
        train.velocity_mm_s,
        channels[: min(3, len(channels))],
        session.channel_names,
        output_dir / "figure5_channel_vs_velocity.png",
    )
    return summary


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    session_path = _session_path(config, args.session)
    output_dir = (
        absolute_path(args.output_dir)
        if args.output_dir
        else absolute_path(config["outputs"]["sanity_root"]) / session_path.stem
    )
    summary = run(config, session_path, output_dir)
    print(f"config={config_path}")
    print(f"session={summary['session_name']}")
    print(f"duration_s={summary['recording_duration_s']:.3f}")
    print(f"channels={summary['num_neural_channels']}")
    print(f"unique_channel_events={summary['num_unique_channel_events']}")
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
