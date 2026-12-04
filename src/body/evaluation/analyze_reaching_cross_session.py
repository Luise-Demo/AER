"""Analyze Indy zero-shot drift, render B1--B9, and write the final report."""

from __future__ import annotations

import argparse
import csv

from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json


MODEL_LABELS = {
    "m3_no_dynamics": "M3 latent/no dynamics",
    "m6_nonlinear_future": "M6 nonlinear dynamics",
    "direct_future_gru": "Direct future GRU",
}
REGION_LABELS = {"M1": "M1-only", "S1": "S1-only", "all": "M1+S1"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/cross_session_drift.yaml")
    parser.add_argument("--output-dir")
    parser.add_argument("--report", default="INDY_CROSS_SESSION_DYNAMICS_DRIFT_REPORT.md")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _mean_sd_text(values: Sequence[float], digits: int = 4) -> str:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return "NaN"
    sd = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return f"{float(array.mean()):.{digits}f} ± {sd:.{digits}f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    output = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    output.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(output)


def _session_points(
    rows: Sequence[Mapping[str, str]], source_session: str
) -> list[dict[str, Any]]:
    primary = [row for row in rows if row["normalization_condition"] == "source"]
    grouped: dict[tuple[str, str], list[Mapping[str, str]]] = {}
    for row in primary:
        grouped.setdefault((row["target_session"], row["model"]), []).append(row)
    source_scores: dict[tuple[str, str], float] = {}
    metrics = [
        "current_mean_R2",
        "future_R2_128",
        "future_R2_256",
        "input_mean_drift",
        "input_std_drift",
        "latent_mean_drift",
        "latent_cov_drift",
        "behavior_conditioned_latent_mean_drift",
        "behavior_conditioned_latent_cov_drift",
        "dynamics_RMSE_128",
        "dynamics_RMSE_256",
        "target_oracle_dynamics_RMSE_128",
        "target_oracle_dynamics_RMSE_256",
        "dynamics_mismatch_128",
        "dynamics_mismatch_256",
        "dynamics_operator_drift",
    ]
    output: list[dict[str, Any]] = []
    for (session, model), values in sorted(grouped.items()):
        point: dict[str, Any] = {
            "session": session,
            "model": model,
            "date": values[0]["target_date"],
            "elapsed_days": int(values[0]["elapsed_days"]),
            "absolute_elapsed_days": int(values[0]["absolute_elapsed_days"]),
            "num_seeds": len(values),
        }
        for metric in metrics:
            array = np.asarray([_number(row.get(metric)) for row in values], dtype=np.float64)
            array = array[np.isfinite(array)]
            point[metric] = float(array.mean()) if len(array) else float("nan")
            point[f"{metric}_sd"] = (
                float(array.std(ddof=1)) if len(array) > 1 else 0.0 if len(array) else float("nan")
            )
        output.append(point)
        if session == source_session:
            for metric in ("current_mean_R2", "future_R2_128", "future_R2_256"):
                source_scores[(model, metric)] = float(point[metric])
    for point in output:
        for metric in ("current_mean_R2", "future_R2_128", "future_R2_256"):
            source = source_scores[(str(point["model"]), metric)]
            point[f"{metric}_performance_drop"] = source - float(point[metric])
            point[f"{metric}_absolute_delta"] = float(point[metric]) - source
            point[f"{metric}_retention"] = (
                float(point[metric]) / source if source > 0 and float(point[metric]) >= 0 else float("nan")
            )
    return output


def _linear_summary(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, float | int]:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask].astype(np.float64)
    y = y[mask].astype(np.float64)
    if len(x) < 4 or np.unique(x).size < 2:
        return {"n": len(x), "slope": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "regression_R2": float("nan")}
    slope, intercept = np.polyfit(x, y, 1)
    prediction = intercept + slope * x
    denominator = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - np.sum((y - prediction) ** 2) / denominator if denominator > 0 else float("nan")
    rng = np.random.default_rng(int(seed))
    draws: list[float] = []
    for _ in range(int(bootstrap_samples)):
        indices = rng.integers(0, len(x), len(x))
        if np.unique(x[indices]).size < 2:
            continue
        draws.append(float(np.polyfit(x[indices], y[indices], 1)[0]))
    low, high = np.quantile(draws, [0.025, 0.975]) if draws else (float("nan"), float("nan"))
    return {
        "n": len(x),
        "slope": float(slope),
        "intercept": float(intercept),
        "ci_low": float(low),
        "ci_high": float(high),
        "regression_R2": float(r2),
    }


def _correlation_summary(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, float | int]:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask].astype(np.float64)
    y = y[mask].astype(np.float64)
    if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
        return {"n": len(x), "pearson_r": float("nan"), "spearman_rho": float("nan"), "p_value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    rng = np.random.default_rng(int(seed))
    draws: list[float] = []
    for _ in range(int(bootstrap_samples)):
        indices = rng.integers(0, len(x), len(x))
        if np.std(x[indices]) == 0 or np.std(y[indices]) == 0:
            continue
        draws.append(float(stats.pearsonr(x[indices], y[indices]).statistic))
    low, high = np.quantile(draws, [0.025, 0.975]) if draws else (float("nan"), float("nan"))
    return {
        "n": len(x),
        "pearson_r": float(pearson.statistic),
        "spearman_rho": float(spearman.statistic),
        "p_value": float(pearson.pvalue),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def _paired_slope_difference(
    points: Sequence[Mapping[str, Any]],
    *,
    left_model: str,
    right_model: str,
    metric: str,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, float | int]:
    """Compare model slopes with a paired session bootstrap.

    The difference is ``slope(left)-slope(right)``. For a performance metric
    with a negative cross-day trend, a positive difference means that the left
    model degrades more slowly.
    """

    by_model: dict[str, dict[str, Mapping[str, Any]]] = {}
    for point in points:
        by_model.setdefault(str(point["model"]), {})[str(point["session"])] = point
    left = by_model.get(left_model, {})
    right = by_model.get(right_model, {})
    sessions = sorted(set(left).intersection(right))
    x = np.asarray([_number(left[session]["elapsed_days"]) for session in sessions])
    y_left = np.asarray([_number(left[session].get(metric)) for session in sessions])
    y_right = np.asarray([_number(right[session].get(metric)) for session in sessions])
    mask = np.isfinite(x) & np.isfinite(y_left) & np.isfinite(y_right)
    x, y_left, y_right = x[mask], y_left[mask], y_right[mask]
    if len(x) < 4 or np.unique(x).size < 2:
        return {
            "n": int(len(x)),
            "left_slope": float("nan"),
            "right_slope": float("nan"),
            "slope_difference": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    left_slope = float(np.polyfit(x, y_left, 1)[0])
    right_slope = float(np.polyfit(x, y_right, 1)[0])
    rng = np.random.default_rng(int(seed))
    draws: list[float] = []
    for _ in range(int(bootstrap_samples)):
        indices = rng.integers(0, len(x), len(x))
        if np.unique(x[indices]).size < 2:
            continue
        draws.append(
            float(
                np.polyfit(x[indices], y_left[indices], 1)[0]
                - np.polyfit(x[indices], y_right[indices], 1)[0]
            )
        )
    low, high = (
        np.quantile(draws, [0.025, 0.975])
        if draws
        else (float("nan"), float("nan"))
    )
    return {
        "n": int(len(x)),
        "left_slope": left_slope,
        "right_slope": right_slope,
        "slope_difference": left_slope - right_slope,
        "ci_low": float(low),
        "ci_high": float(high),
    }


def _direction_statement(value: Mapping[str, Any], *, increase: str) -> str:
    low = float(value["ci_low"])
    high = float(value["ci_high"])
    estimate = float(value.get("pearson_r", value.get("slope_difference", np.nan)))
    if not np.isfinite(estimate) or not np.isfinite(low) or not np.isfinite(high):
        return "证据不足（有效 session 数或变异不足）"
    if low > 0:
        return f"支持{increase}"
    if high < 0:
        return f"结果方向与“{increase}”相反"
    return f"证据不足以确认{increase}（95% CI 跨 0）"


def _slope_statement(value: Mapping[str, Any]) -> str:
    slope = float(value["slope"])
    low = float(value["ci_low"])
    high = float(value["ci_high"])
    if not all(np.isfinite(number) for number in (slope, low, high)):
        return "证据不足"
    if high < 0:
        return "支持总体下降"
    if low > 0:
        return "支持总体上升"
    return "线性趋势证据不足（95% CI 跨 0）"


def _bootstrap_mean_summary(
    values: Sequence[float], *, bootstrap_samples: int, seed: int
) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return {
            "n_sessions": 0,
            "mean": float("nan"),
            "sd": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    rng = np.random.default_rng(int(seed))
    draws = np.asarray(
        [
            np.mean(array[rng.integers(0, len(array), len(array))])
            for _ in range(int(bootstrap_samples))
        ],
        dtype=np.float64,
    )
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "n_sessions": int(len(array)),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "ci_low": float(low),
        "ci_high": float(high),
    }


def _bh_adjust(rows: list[dict[str, Any]]) -> None:
    finite = [(index, float(row["p_value"])) for index, row in enumerate(rows) if np.isfinite(float(row["p_value"]))]
    if not finite:
        return
    ordered = sorted(finite, key=lambda value: value[1])
    adjusted = [0.0] * len(ordered)
    running = 1.0
    for reverse_index in range(len(ordered) - 1, -1, -1):
        _, p_value = ordered[reverse_index]
        rank = reverse_index + 1
        running = min(running, p_value * len(ordered) / rank)
        adjusted[reverse_index] = running
    for (ordered_item, value) in zip(ordered, adjusted):
        rows[ordered_item[0]]["p_value_bh"] = float(min(1.0, value))


def _plot_day_metric(
    points: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    ylabel: str,
    title: str,
    output: Path,
    models: Sequence[str],
    ylim: tuple[float, float] | None = None,
) -> None:
    fig, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    for model in models:
        values = [point for point in points if point["model"] == model and np.isfinite(float(point.get(metric, np.nan)))]
        x = np.asarray([point["elapsed_days"] for point in values], dtype=float)
        y = np.asarray([point[metric] for point in values], dtype=float)
        yerr = np.asarray([point.get(f"{metric}_sd", 0.0) for point in values], dtype=float)
        order = np.argsort(x)
        axis.errorbar(x, y, yerr=yerr, fmt="o", alpha=0.75, capsize=2, label=MODEL_LABELS[model])
        if len(x) >= 2 and np.unique(x).size >= 2:
            slope, intercept = np.polyfit(x, y, 1)
            axis.plot(x[order], intercept + slope * x[order], linewidth=1.4)
    axis.axhline(0.0, color="black", linewidth=0.7)
    axis.set(xlabel="signed elapsed days from source", ylabel=ylabel, title=title)
    if ylim is not None:
        axis.set_ylim(*ylim)
    axis.legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_two_drift_panels(
    points: Sequence[Mapping[str, Any]], output: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for axis, metric, title in zip(
        axes,
        ("latent_mean_drift", "latent_cov_drift"),
        ("Latent mean shift", "Latent covariance drift"),
    ):
        for model in ("m3_no_dynamics", "m6_nonlinear_future"):
            values = [point for point in points if point["model"] == model]
            axis.scatter(
                [point["elapsed_days"] for point in values],
                [point[metric] for point in values],
                alpha=0.75,
                label=MODEL_LABELS[model],
            )
        axis.set(xlabel="signed elapsed days", ylabel=metric, title=title)
        axis.legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_relation(
    points: Sequence[Mapping[str, Any]],
    *,
    x_metric: str,
    y_metric: str,
    title: str,
    output: Path,
    models: Sequence[str],
) -> None:
    fig, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for model in models:
        values = [
            point
            for point in points
            if point["model"] == model
            and np.isfinite(float(point.get(x_metric, np.nan)))
            and np.isfinite(float(point.get(y_metric, np.nan)))
        ]
        axis.scatter(
            [point[x_metric] for point in values],
            [point[y_metric] for point in values],
            alpha=0.75,
            label=MODEL_LABELS[model],
        )
    axis.axhline(0.0, color="black", linewidth=0.7)
    axis.set(xlabel=x_metric, ylabel=y_metric, title=title)
    axis.legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_oracle_recovery(rows: Sequence[Mapping[str, str]], output: Path) -> None:
    grouped: dict[tuple[str, str], dict[str, list[float]]] = {}
    for row in rows:
        if row["target_session"] == row["source_session"]:
            continue
        key = (row["target_session"], row["model"])
        grouped.setdefault(key, {}).setdefault(row["normalization_condition"], []).append(
            _number(row["current_mean_R2"])
        )
    fig, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    for model in MODEL_LABELS:
        xs, ys = [], []
        for (session, current_model), values in grouped.items():
            if current_model != model or "source" not in values or "target_oracle" not in values:
                continue
            xs.append(float(np.mean(values["source"])))
            ys.append(float(np.mean(values["target_oracle"])))
        axis.scatter(xs, ys, alpha=0.75, label=MODEL_LABELS[model])
    limits = axis.get_xlim()
    low = min(limits[0], axis.get_ylim()[0])
    high = max(limits[1], axis.get_ylim()[1])
    axis.plot([low, high], [low, high], "k--", linewidth=1)
    axis.set(
        xlabel="source-normalization current R²",
        ylabel="target-oracle-normalization current R²",
        title="Oracle normalization diagnostic (one point per session/model)",
    )
    axis.legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _canonical_bundles(
    config: Mapping[str, Any],
    output_root: Path,
    sessions: Sequence[str],
) -> list[dict[str, Any]]:
    trial_steps = int(config["cross_session"]["canonical_time_samples_per_trial"])
    trials_per_session = int(config["cross_session"]["canonical_trials_per_session"])
    records: list[dict[str, Any]] = []
    for model in ("m3_no_dynamics", "m6_nonlinear_future"):
        for seed in [int(value) for value in config["training"]["seeds"]]:
            tensor_rows: list[np.ndarray] = []
            metadata_rows: list[dict[str, Any]] = []
            for session in sessions:
                path = (
                    output_root
                    / "evaluations"
                    / session
                    / model
                    / f"seed{seed}"
                    / "source"
                    / "test_latents.npz"
                )
                if not path.exists():
                    raise FileNotFoundError(f"Missing latent artifact for canonical bundle: {path}")
                with np.load(path, allow_pickle=False) as value:
                    latent = value["Z"][0]
                    timestamps = value["timestamp_s"]
                artifact_metadata = _read_json(path.parent / "test_latents.metadata.json")
                required = trial_steps * trials_per_session
                if len(latent) < required:
                    raise ValueError(f"{session} has {len(latent)} latent samples; need {required}.")
                for trial_index in range(trials_per_session):
                    start = trial_index * trial_steps
                    tensor_rows.append(latent[start:start + trial_steps])
                    metadata_rows.append(
                        {
                            "trial_id": f"{session}:chunk{trial_index}",
                            "entity_id": "indy",
                            "group_id": session,
                            "condition": "continuous_reaching",
                            "fold_id": "frozen_source_zero_shot",
                            "split": "test",
                            "source_index": start,
                            "task_id": "reaching",
                            "latent_time_start": float(timestamps[start]),
                            "latent_time_step": 0.004,
                            "layer": f"{model}:latent",
                            "checkpoint": str(artifact_metadata["checkpoint"]),
                            "seed": seed,
                            "preprocessing_id": "source_normalization_common_M1_96",
                        }
                    )
            Z = np.stack(tensor_rows).astype(np.float32)
            if Z.ndim != 3 or not np.isfinite(Z).all():
                raise AssertionError(f"Invalid canonical tensor: {Z.shape}")
            directory = output_root / "canonical_bundles" / model / f"seed{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            latent_path = directory / "source_normalization_latents.npz"
            metadata_path = directory / "source_normalization_trials.csv"
            np.savez_compressed(latent_path, Z=Z)
            _write_csv(metadata_path, metadata_rows)
            records.append(
                {
                    "model": model,
                    "seed": seed,
                    "latents": str(latent_path),
                    "metadata": str(metadata_path),
                    "shape": list(Z.shape),
                }
            )
    return records


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    source_session = str(config["cross_session"]["source_session"])
    output_root = (
        absolute_path(args.output_dir)
        if args.output_dir
        else absolute_path(config["outputs"]["drift_root"]) / f"source_{source_session}"
    )
    long_rows = _read_csv(output_root / "indy_zero_shot_results_long.csv")
    manifest = _read_csv(output_root / "indy_session_manifest.csv")
    usable_sessions = [row["session_id"] for row in manifest if row["usable"].lower() == "true"]
    models = [str(value) for value in config["cross_session"]["models"]]
    seeds = [int(value) for value in config["training"]["seeds"]]
    expected = len(usable_sessions) * len(models) * len(seeds) * 2 - len(models) * len(seeds)
    if len(long_rows) != expected:
        raise RuntimeError(
            f"Full zero-shot matrix incomplete: rows={len(long_rows)}, expected={expected}."
        )
    points = _session_points(long_rows, source_session)
    _write_csv(output_root / "indy_session_seed_mean_points.csv", points)
    bootstrap_samples = int(config["cross_session"]["bootstrap_samples"])
    bootstrap_seed = int(config["cross_session"]["bootstrap_seed"])
    slopes: dict[str, dict[str, Any]] = {}
    for model in models:
        model_points = [point for point in points if point["model"] == model]
        x = np.asarray([point["elapsed_days"] for point in model_points], dtype=float)
        slopes[model] = {}
        for metric in ("current_mean_R2", "future_R2_128", "future_R2_256"):
            slopes[model][metric] = _linear_summary(
                x,
                np.asarray([point[metric] for point in model_points], dtype=float),
                bootstrap_samples=bootstrap_samples,
                seed=bootstrap_seed + len(slopes) * 17,
            )

    correlation_metrics = [
        "input_mean_drift",
        "input_std_drift",
        "latent_mean_drift",
        "latent_cov_drift",
        "behavior_conditioned_latent_mean_drift",
        "behavior_conditioned_latent_cov_drift",
        "dynamics_RMSE_128",
        "dynamics_RMSE_256",
        "dynamics_mismatch_128",
        "dynamics_mismatch_256",
        "dynamics_operator_drift",
    ]
    correlations: list[dict[str, Any]] = []
    for model in models:
        model_points = [point for point in points if point["model"] == model and point["session"] != source_session]
        y = np.asarray([point["current_mean_R2_performance_drop"] for point in model_points], dtype=float)
        for metric in correlation_metrics:
            x = np.asarray([point.get(metric, np.nan) for point in model_points], dtype=float)
            result = _correlation_summary(
                x,
                y,
                bootstrap_samples=bootstrap_samples,
                seed=bootstrap_seed + len(correlations) * 29,
            )
            correlations.append({"model": model, "performance_metric": "current_mean_R2_performance_drop", "drift_metric": metric, **result})
    _bh_adjust(correlations)
    _write_csv(output_root / "drift_performance_correlations.csv", correlations)

    oracle_recovery: dict[str, dict[str, float]] = {}
    for model in models:
        grouped: dict[str, dict[str, list[float]]] = {}
        for row in long_rows:
            if row["model"] != model or row["target_session"] == source_session:
                continue
            grouped.setdefault(str(row["target_session"]), {}).setdefault(
                str(row["normalization_condition"]), []
            ).append(_number(row["current_mean_R2"]))
        values = [
            float(np.mean(entry["target_oracle"]) - np.mean(entry["source"]))
            for entry in grouped.values()
            if set(entry) == {"source", "target_oracle"}
        ]
        recovery = _bootstrap_mean_summary(
            values,
            bootstrap_samples=bootstrap_samples,
            seed=bootstrap_seed + 5000 + len(oracle_recovery) * 37,
        )
        oracle_recovery[model] = {
            "n_sessions": int(recovery["n_sessions"]),
            "mean_current_R2_recovery": float(recovery["mean"]),
            "sd_current_R2_recovery": float(recovery["sd"]),
            "ci_low": float(recovery["ci_low"]),
            "ci_high": float(recovery["ci_high"]),
        }

    _plot_day_metric(points, metric="current_mean_R2", ylabel="zero-shot current mean R²", title="B1. Zero-shot current decoding vs elapsed day", output=output_root / "figure_B1_current_R2_vs_day.png", models=models)
    _plot_day_metric(points, metric="future_R2_128", ylabel="zero-shot 128-ms future mean R²", title="B2. 128-ms future prediction vs elapsed day", output=output_root / "figure_B2_future_R2_128_vs_day.png", models=models)
    _plot_day_metric(points, metric="future_R2_256", ylabel="zero-shot 256-ms future mean R²", title="B3. 256-ms future prediction vs elapsed day", output=output_root / "figure_B3_future_R2_256_vs_day.png", models=models)
    _plot_day_metric(points, metric="future_R2_128", ylabel="zero-shot 128-ms future mean R²", title="B2 (zoom). 128-ms future prediction vs elapsed day", output=output_root / "figure_B2_future_R2_128_vs_day_zoom.png", models=models, ylim=(-0.25, 0.75))
    _plot_day_metric(points, metric="future_R2_256", ylabel="zero-shot 256-ms future mean R²", title="B3 (zoom). 256-ms future prediction vs elapsed day", output=output_root / "figure_B3_future_R2_256_vs_day_zoom.png", models=models, ylim=(-0.5, 0.75))
    _plot_two_drift_panels(points, output_root / "figure_B4_latent_drift_vs_day.png")
    _plot_day_metric(points, metric="dynamics_RMSE_128", ylabel="128-ms latent rollout RMSE", title="B5. Source/reference rollout error vs elapsed day", output=output_root / "figure_B5_source_dynamics_error_vs_day.png", models=("m3_no_dynamics", "m6_nonlinear_future"))
    _plot_day_metric(points, metric="dynamics_mismatch_128", ylabel="128-ms dynamics mismatch", title="B6. Source/reference minus target-oracle dynamics error", output=output_root / "figure_B6_dynamics_mismatch_vs_day.png", models=("m3_no_dynamics", "m6_nonlinear_future"))
    _plot_relation(points, x_metric="latent_mean_drift", y_metric="current_mean_R2_performance_drop", title="B7. Performance drop vs latent mean drift", output=output_root / "figure_B7_performance_drop_vs_latent_drift.png", models=("m3_no_dynamics", "m6_nonlinear_future"))
    _plot_relation(points, x_metric="dynamics_mismatch_128", y_metric="current_mean_R2_performance_drop", title="B8. Performance drop vs dynamics mismatch", output=output_root / "figure_B8_performance_drop_vs_dynamics_mismatch.png", models=("m3_no_dynamics", "m6_nonlinear_future"))
    _plot_oracle_recovery(long_rows, output_root / "figure_B9_oracle_normalization_recovery.png")

    phase_a = _read_json(
        absolute_path(config["outputs"]["control_root"])
        / source_session
        / "aggregate_controls.json"
    )
    canonical = _canonical_bundles(config, output_root, usable_sessions)
    write_json(output_root / "canonical_bundle_manifest.json", canonical)

    phase_steps = [int(value) for value in phase_a["horizon_steps"]]
    phase_stride_ms = float(phase_a["stride_ms"])

    def phase_robust_horizons(comparison: str) -> str:
        pieces = []
        for region in ("M1", "S1", "all"):
            robust = [
                int(step * phase_stride_ms)
                for step in phase_steps
                if bool(
                    phase_a["regions"][region]["strict_control_gaps"][comparison]
                    [str(step)]["all_seeds_positive"]
                )
            ]
            pieces.append(
                f"{REGION_LABELS[region]}="
                + ("/".join(f"{value}ms" for value in robust) if robust else "无")
            )
        return "；".join(pieces)

    current_penalty_text = "；".join(
        f"{REGION_LABELS[region]}={phase_a['regions'][region]['m6_minus_m3_current']['mean']:.4f}"
        f"±{phase_a['regions'][region]['m6_minus_m3_current']['sd']:.4f}"
        for region in ("M1", "S1", "all")
    )

    slope_rows = []
    for model, values in slopes.items():
        for metric, value in values.items():
            slope_rows.append(
                [MODEL_LABELS[model], metric, f"{value['slope']:.6f}", f"[{value['ci_low']:.6f}, {value['ci_high']:.6f}]", f"{value['regression_R2']:.4f}"]
            )
    correlation_rows = sorted(
        [row for row in correlations if np.isfinite(float(row["pearson_r"]))],
        key=lambda row: abs(float(row["pearson_r"])),
        reverse=True,
    )
    correlation_table = [
        [MODEL_LABELS[row["model"]], row["drift_metric"], f"{row['pearson_r']:.4f}", f"{row['spearman_rho']:.4f}", f"{row.get('p_value_bh', np.nan):.4g}", f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]"]
        for row in correlation_rows
    ]
    strongest = correlation_rows[0] if correlation_rows else None
    slope_difference_m3 = _paired_slope_difference(
        points,
        left_model="m6_nonlinear_future",
        right_model="m3_no_dynamics",
        metric="current_mean_R2",
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed + 8001,
    )
    slope_difference_gru = _paired_slope_difference(
        points,
        left_model="m6_nonlinear_future",
        right_model="direct_future_gru",
        metric="current_mean_R2",
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed + 8002,
    )
    m6_points = [point for point in points if point["model"] == "m6_nonlinear_future"]
    day_dynamics = _correlation_summary(
        np.asarray([point["elapsed_days"] for point in m6_points], dtype=float),
        np.asarray([point["dynamics_mismatch_128"] for point in m6_points], dtype=float),
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed + 9001,
    )
    input_day = _correlation_summary(
        np.asarray([point["elapsed_days"] for point in m6_points], dtype=float),
        np.asarray([point["input_mean_drift"] for point in m6_points], dtype=float),
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed + 9002,
    )
    latent_day = _correlation_summary(
        np.asarray([point["elapsed_days"] for point in m6_points], dtype=float),
        np.asarray([point["latent_mean_drift"] for point in m6_points], dtype=float),
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed + 9003,
    )
    day_drift_metrics = [
        "input_mean_drift",
        "input_std_drift",
        "latent_mean_drift",
        "latent_cov_drift",
        "behavior_conditioned_latent_mean_drift",
        "behavior_conditioned_latent_cov_drift",
        "dynamics_RMSE_128",
        "dynamics_RMSE_256",
        "target_oracle_dynamics_RMSE_128",
        "target_oracle_dynamics_RMSE_256",
        "dynamics_mismatch_128",
        "dynamics_mismatch_256",
        "dynamics_operator_drift",
    ]
    day_associations: list[dict[str, Any]] = []
    for model in models:
        model_points = [point for point in points if point["model"] == model]
        x = np.asarray([point["elapsed_days"] for point in model_points], dtype=float)
        for metric in day_drift_metrics:
            result = _correlation_summary(
                x,
                np.asarray([point.get(metric, np.nan) for point in model_points], dtype=float),
                bootstrap_samples=bootstrap_samples,
                seed=bootstrap_seed + 10000 + len(day_associations) * 31,
            )
            day_associations.append({"model": model, "drift_metric": metric, **result})
    _write_csv(output_root / "drift_vs_day_associations.csv", day_associations)
    day_lookup = {
        (str(row["model"]), str(row["drift_metric"])): row
        for row in day_associations
    }
    m6_source_f_day = day_lookup[("m6_nonlinear_future", "dynamics_RMSE_128")]
    m6_conditioned_day = day_lookup[
        ("m6_nonlinear_future", "behavior_conditioned_latent_mean_drift")
    ]
    target_m6_points = [
        point
        for point in m6_points
        if point["session"] != source_session
        and np.isfinite(float(point["behavior_conditioned_latent_mean_drift"]))
    ]
    conditioned_mean = float(
        np.mean(
            [point["behavior_conditioned_latent_mean_drift"] for point in target_m6_points]
        )
    )
    unconditioned_mean = float(
        np.mean([point["latent_mean_drift"] for point in target_m6_points])
    )
    performance_trend_pieces = []
    for model in models:
        by_day: dict[int, list[float]] = {}
        for point in points:
            if point["model"] == model:
                by_day.setdefault(int(point["elapsed_days"]), []).append(
                    float(point["current_mean_R2"])
                )
        values = np.asarray(
            [np.mean(by_day[day]) for day in sorted(by_day)], dtype=float
        )
        monotonic = bool(np.all(np.diff(values) <= 0))
        trend = slopes[model]["current_mean_R2"]
        performance_trend_pieces.append(
            f"{MODEL_LABELS[model]}: distinct-day mean 单调不增={'是' if monotonic else '否'}, "
            f"slope={trend['slope']:.6f} R²/day, 95% CI="
            f"[{trend['ci_low']:.6f},{trend['ci_high']:.6f}], {_slope_statement(trend)}"
        )
    performance_trend_text = "；".join(performance_trend_pieces)

    correlation_lookup = {
        (str(row["model"]), str(row["drift_metric"])): row for row in correlations
    }

    def supported_positive_correlation(model: str, metric: str) -> bool:
        value = correlation_lookup.get((model, metric))
        if value is None:
            return False
        return bool(
            np.isfinite(float(value.get("p_value_bh", np.nan)))
            and float(value["p_value_bh"]) < 0.05
            and float(value["ci_low"]) > 0
        )

    observation_supported = any(
        float(oracle_recovery[model]["ci_low"]) > 0 for model in models
    ) or any(
        supported_positive_correlation(model, metric)
        for model in models
        for metric in ("input_mean_drift", "input_std_drift")
    )
    representation_supported = any(
        supported_positive_correlation(model, metric)
        for model in ("m3_no_dynamics", "m6_nonlinear_future")
        for metric in (
            "behavior_conditioned_latent_mean_drift",
            "behavior_conditioned_latent_cov_drift",
        )
    )
    dynamics_candidate_metrics = (
            "dynamics_RMSE_128",
            "dynamics_RMSE_256",
            "dynamics_mismatch_128",
            "dynamics_mismatch_256",
            "dynamics_operator_drift",
    )
    supported_dynamics_metrics = [
        metric
        for metric in dynamics_candidate_metrics
        if supported_positive_correlation("m6_nonlinear_future", metric)
    ]
    dynamics_supported = bool(supported_dynamics_metrics)
    supported_categories = [
        label
        for label, supported in (
            ("observation drift", observation_supported),
            ("behavior-conditioned representation drift", representation_supported),
            (
                "dynamics-related drift (" + "/".join(supported_dynamics_metrics) + ")",
                dynamics_supported,
            ),
        )
        if supported
    ]
    drift_conclusion = (
        "、".join(supported_categories)
        if supported_categories
        else "三类机制均缺少通过 session-bootstrap CI 与 BH 校正的稳定关联证据"
    )
    adaptation_priorities = []
    if observation_supported:
        adaptation_priorities.append("input/observation calibration")
    if representation_supported:
        adaptation_priorities.append("encoder representation / latent alignment")
    if dynamics_supported:
        adaptation_priorities.append("dynamics F")
    adaptation_conclusion = (
        " → ".join(adaptation_priorities)
        if adaptation_priorities
        else "尚不能指定正式 adaptation target；先做最小 input-calibration 与 decoder-oracle 诊断"
    )
    m6_cross_session_support = (
        float(slope_difference_m3["ci_low"]) > 0
        or float(slope_difference_gru["ci_low"]) > 0
    )
    explicit_dynamics_conclusion = (
        "部分支持继续：Phase A 已超过严格外推 control，且至少一个配对跨 session slope 差支持 M6 更慢退化；仍需保留 direct GRU 对照。"
        if m6_cross_session_support
        else "只支持把 explicit dynamics 保留为可解释 probe：Phase A 的 rollout 证据成立，但跨 session slope 尚未证明比 M3/Direct GRU 更稳定，不能替代 direct GRU。"
    )

    performance_level_rows: list[list[str]] = []
    performance_drop_by_model: dict[str, float] = {}
    oracle_fraction_by_model: dict[str, float] = {}
    for model in models:
        model_points = [point for point in points if point["model"] == model]
        source_point = next(
            point for point in model_points if point["session"] == source_session
        )
        targets = [point for point in model_points if point["session"] != source_session]
        near = [point for point in targets if abs(int(point["elapsed_days"])) <= 30]
        late = [point for point in targets if int(point["elapsed_days"]) >= 180]
        source_current = float(source_point["current_mean_R2"])
        target_current = float(np.mean([point["current_mean_R2"] for point in targets]))
        drop = source_current - target_current
        performance_drop_by_model[model] = drop
        oracle_fraction_by_model[model] = (
            float(oracle_recovery[model]["mean_current_R2_recovery"]) / drop
            if drop > 0
            else float("nan")
        )
        for metric in ("current_mean_R2", "future_R2_128", "future_R2_256"):
            performance_level_rows.append(
                [
                    MODEL_LABELS[model],
                    metric,
                    f"{float(source_point[metric]):.4f}",
                    _mean_sd_text([float(point[metric]) for point in near]),
                    _mean_sd_text([float(point[metric]) for point in late]),
                    _mean_sd_text([float(point[metric]) for point in targets]),
                ]
            )

    input_target_points = [
        point
        for point in m6_points
        if point["session"] != source_session
    ]
    input_summary_rows = [
        [
            metric,
            _mean_sd_text([float(point[metric]) for point in input_target_points]),
            f"{float(day_lookup[('m6_nonlinear_future', metric)]['pearson_r']):.4f}",
            f"[{float(day_lookup[('m6_nonlinear_future', metric)]['ci_low']):.4f}, {float(day_lookup[('m6_nonlinear_future', metric)]['ci_high']):.4f}]",
        ]
        for metric in ("input_mean_drift", "input_std_drift")
    ]

    latent_summary_rows: list[list[str]] = []
    dynamics_summary_rows: list[list[str]] = []
    for model in ("m3_no_dynamics", "m6_nonlinear_future"):
        target_points = [
            point
            for point in points
            if point["model"] == model and point["session"] != source_session
        ]
        for metric in (
            "latent_mean_drift",
            "latent_cov_drift",
            "behavior_conditioned_latent_mean_drift",
            "behavior_conditioned_latent_cov_drift",
        ):
            association = day_lookup[(model, metric)]
            latent_summary_rows.append(
                [
                    MODEL_LABELS[model],
                    metric,
                    _mean_sd_text([float(point[metric]) for point in target_points]),
                    f"{float(association['pearson_r']):.4f}",
                    f"[{float(association['ci_low']):.4f}, {float(association['ci_high']):.4f}]",
                ]
            )
        for metric in (
            "dynamics_RMSE_128",
            "target_oracle_dynamics_RMSE_128",
            "dynamics_mismatch_128",
            "dynamics_operator_drift",
        ):
            values = [float(point[metric]) for point in target_points]
            association = day_lookup.get((model, metric))
            dynamics_summary_rows.append(
                [
                    MODEL_LABELS[model],
                    metric,
                    _mean_sd_text(values),
                    "NaN" if association is None else f"{float(association['pearson_r']):.4f}",
                    "NaN" if association is None else f"[{float(association['ci_low']):.4f}, {float(association['ci_high']):.4f}]",
                ]
            )

    case_interpretation = f"""
- **Case 1（M6 牺牲 source、换取更稳 slope）不成立。** M6 确有 current penalty，但 M6−M3 slope 差 CI 跨 0，且 M6−Direct GRU slope 差显著为负。
- **Case 2（仅 observation/encoder drift，dynamics mismatch 不增长）不成立。** observation 与 behavior-conditioned representation 均获支持，但 128-ms DynamicsMismatch 随 day 增长；因此不能把退化只归于输入层。
- **Case 3（oracle normalization 大幅恢复）部分成立。** current R² 平均恢复为 M3/M6/GRU={oracle_recovery['m3_no_dynamics']['mean_current_R2_recovery']:.4f}/{oracle_recovery['m6_nonlinear_future']['mean_current_R2_recovery']:.4f}/{oracle_recovery['direct_future_gru']['mean_current_R2_recovery']:.4f}，约占各自 source-to-target 平均 drop 的 {oracle_fraction_by_model['m3_no_dynamics']:.1%}/{oracle_fraction_by_model['m6_nonlinear_future']:.1%}/{oracle_fraction_by_model['direct_future_gru']:.1%}；这是稳定但不完全的恢复。
- **Case 4（normalization 后仍差且 mismatch 增长）部分成立。** mismatch-day 关联为正，但 mismatch-performance 的 bootstrap CI 跨 0；获得性能关联支持的是 linear operator drift。因此可以研究 dynamics-aware adaptation，但证据不足以把 source nonlinear F 失配列为首要原因。
- **Case 5（unconditional 大、conditioned 很小）不成立。** conditioned drift 并未消失；不过 raw latent norms 受模型坐标尺度影响，M3/M6 之间不直接比较绝对大小。
- **Case 6（distribution 更稳但 decoding 不更稳）只能定性支持。** M6 的 raw latent drift 数值较小但坐标尺度不可比；可确认的是 M6 的 zero-shot slope 没有优于 M3/GRU，因此 distributional compactness 本身不足以证明 behavior-relevant stability。
""".strip()
    report = f"""# Indy 跨 session 显式动力学漂移报告

## 1. Experimental question

本实验不是为了证明 M6 的 single-session R² 高于 GRU，而是检验显式、可 rollout 的低维状态是否在冻结 source 模型后，表现出更稳定的跨 session representation、transition 与 behavior decoding。learned latent dynamics 始终称为 learned representation dynamics，不解释为真实神经动力学。

## 2. Sessions

共纳入 {len(usable_sessions)} 个 Indy sessions；没有按模型性能排除 session。source 为 `{source_session}`，日期来自并验证 filename `YYYYMMDD`；signed elapsed day 范围为 {min(int(row['elapsed_days_from_source']) for row in manifest)} 至 {max(int(row['elapsed_days_from_source']) for row in manifest)}。所有 session 具有 metadata 一致的 common M1 96-electrode registry。

{_table(['session', 'date', 'Δday', 'duration s', 'regions', 'usable'], [[row['session_id'], row['date'], row['elapsed_days_from_source'], f"{_number(row['duration_s']):.1f}", row['available_region'], row['usable']] for row in manifest])}

## 3. Zero-shot protocol

source encoder、decoder、M6 dynamics、normalization、lag 与 hyperparameters 在 `{source_session}` 后全部冻结。Primary 使用 source-train neural mean/std；target labels 只用于最终 metrics 与离线 behavior-conditioned drift。Target-oracle normalization 仅替换 target neural mean/std，明确标记 `oracle_analysis_only=true`；target-train linear dynamics 也仅用于 mismatch 参照，不进入 zero-shot prediction。

## 4. Performance vs day

下表以 source、near targets（|Δday|≤30）、late targets（Δday≥180）和全部 36 targets 分开汇总；target 列为 session 均值 ± session 间标准差，不把三个 seeds 当成独立 sessions。对应逐 session 图为 Figure B1–B3。

{_table(['Model', 'metric', 'source', 'near targets', 'late targets', 'all targets'], performance_level_rows)}

## 5. Performance degradation slopes

斜率单位为 R²/day；95% CI 对 session 整体 bootstrap，线性模型只作为 summary statistic。

{_table(['Model', 'metric', 'slope', '95% CI', 'trend R²'], slope_rows)}

## 6. Input drift

Input mean/std drift 在 source-normalized M1 spike counts 上计算。下表的 day 相关以 session 为单位；population-rate shift 及 oracle-normalized 对照保留在 long/wide CSV。

{_table(['metric', 'target mean ± SD', 'Pearson r vs day', 'bootstrap 95% CI'], input_summary_rows)}

## 7. Latent drift

Latent mean drift=`||μ_source−μ_target||₂`；covariance drift=`||Σ_source−Σ_target||F`。Behavior-conditioned 版本在 8 个匹配 movement-direction bins 内等权平均，减少 behavior occupancy 差异。Raw norm 受各模型 latent 坐标尺度影响，只在同一个冻结 encoder 内做跨 session 解释，不把 M3 与 M6 的绝对值直接当成可比效应量。

{_table(['Model', 'metric', 'target mean ± SD', 'Pearson r vs day', 'bootstrap 95% CI'], latent_summary_rows)}

## 8. Dynamics drift

M6 DynamicsMismatch=`source nonlinear F rollout RMSE−target-train oracle linear rollout RMSE`。M3 没有 source F，其 mismatch 仅是 local-linear reference minus target oracle，不能解释成 source dynamics operator drift。`A_target−A_source` 只在同一个冻结 source encoder 坐标系内比较。Figure B5–B6 展示 source/reference rollout 与 mismatch 随日期的变化。

{_table(['Model', 'metric', 'target mean ± SD', 'Pearson r vs day', 'bootstrap 95% CI'], dynamics_summary_rows)}

特别地，M6 source-F 128-ms raw RMSE 随 day **下降**，而 DynamicsMismatch 随 day 增加。这说明 raw RMSE 会受到 target latent 方差/收缩影响，不能单独作为 dynamics drift 证据；operator drift 和 target-oracle 差值更关键。

## 9. Correlation analysis

以下相关以 session 为单位；p 值在列出的 drift-performance tests 内进行 Benjamini–Hochberg 修正，CI 对 session bootstrap。

{_table(['Model', 'drift metric', 'Pearson r', 'Spearman ρ', 'BH p', 'Pearson 95% CI'], correlation_table)}

## 10. Oracle normalization diagnostic

Target-oracle normalization 对 current R² 的 session-level 平均恢复：M3={oracle_recovery['m3_no_dynamics']['mean_current_R2_recovery']:.4f}，95% CI=[{oracle_recovery['m3_no_dynamics']['ci_low']:.4f},{oracle_recovery['m3_no_dynamics']['ci_high']:.4f}]；M6={oracle_recovery['m6_nonlinear_future']['mean_current_R2_recovery']:.4f}，95% CI=[{oracle_recovery['m6_nonlinear_future']['ci_low']:.4f},{oracle_recovery['m6_nonlinear_future']['ci_high']:.4f}]；Direct GRU={oracle_recovery['direct_future_gru']['mean_current_R2_recovery']:.4f}，95% CI=[{oracle_recovery['direct_future_gru']['ci_low']:.4f},{oracle_recovery['direct_future_gru']['ci_high']:.4f}]。CI 以 session 为重采样单位；这是 diagnostic，不属于正式 zero-shot 方法。

平均恢复仅约占 source-to-target current-R² drop 的 M3={oracle_fraction_by_model['m3_no_dynamics']:.1%}、M6={oracle_fraction_by_model['m6_nonlinear_future']:.1%}、Direct GRU={oracle_fraction_by_model['direct_future_gru']:.1%}，因此 observation shift 很重要，但不能解释全部退化。Figure B9 保留每个 session/model 的 recovery，而不是只画均值。

## 11. Scientific interpretation

{case_interpretation}

综合结论是：低阶 observation shift、behavior-conditioned representation drift 与 linear operator drift 都有证据；但 M6 没有表现出优于 M3/Direct GRU 的跨 session stability。下一阶段应先做 input calibration，再用严格 held-out-session 设计检验 encoder/latent alignment；只有在 normalization/representation 修正后 mismatch 仍预测性能下降时，才升级 dynamics F。

## 12. 对 18 个问题的直接回答

1. **nonlinear dynamics 是否稳定超过 identity？** 支持中长时距优势；三个 paired seeds 全为正的 horizons：{phase_robust_horizons('learned_minus_m6_identity')}。S1 的 32 ms 不满足全 seeds 一致，故不写成全时距稳定超过。
2. **是否超过 constant-velocity/local-linear？** 支持。相对 constant-velocity：{phase_robust_horizons('learned_minus_constant_velocity')}；相对 validation-selected local-linear：{phase_robust_horizons('learned_minus_local_linear')}。
3. **advantage 从什么 horizon 开始？** 按“三个 regions 内每个 seed 的 M6−local-linear 都为正”的预定义规则，共同起点为 {phase_a['common_positive_m6_vs_local_linear_onset_steps'] * phase_a['stride_ms'] if phase_a['common_positive_m6_vs_local_linear_onset_steps'] is not None else '无'} ms；相对 behavior persistence 的一致优势要到 128 ms，且 M6 相对 direct-future GRU 的全-seed 优势只稳定出现在较短时距，不能混为同一结论。
4. **哪种 region gain 最大？** {REGION_LABELS[phase_a['largest_gain_region']]}，128–384 ms 平均 Dynamics Gain={phase_a['long_horizon_mean_dynamics_gain'][phase_a['largest_gain_region']]:.4f}。
5. **current penalty 是否存在？** 存在；paired-seed `M6−M3 current R²` 为 {current_penalty_text}，三个输入条件均为负。
6. **M6 zero-shot 是否比 M3 稳定？** 配对 session 的 current-R² slope 差（M6−M3）={slope_difference_m3['slope_difference']:.6f} R²/day，95% CI=[{slope_difference_m3['ci_low']:.6f},{slope_difference_m3['ci_high']:.6f}]；{_direction_statement(slope_difference_m3, increase='M6 的退化更慢')}。
7. **M6 是否比 Direct GRU 稳定？** 配对 slope 差（M6−GRU）={slope_difference_gru['slope_difference']:.6f} R²/day，95% CI=[{slope_difference_gru['ci_low']:.6f},{slope_difference_gru['ci_high']:.6f}]；{_direction_statement(slope_difference_gru, increase='M6 的退化更慢')}。
8. **performance 是否随 day 单调/总体下降？** {performance_trend_text}。逐点单调与总体线性趋势分开回答，不用回归斜率冒充严格单调性。
9. **input drift 是否随 day 增加？** M6 session 共同 input mean drift 与 day 的 Pearson r={input_day['pearson_r']:.4f}，95% CI=[{input_day['ci_low']:.4f},{input_day['ci_high']:.4f}]；{_direction_statement(input_day, increase='input drift 随 day 增加')}。
10. **latent drift 是否随 day 增加？** M6 latent mean drift 与 day 的 Pearson r={latent_day['pearson_r']:.4f}，95% CI=[{latent_day['ci_low']:.4f},{latent_day['ci_high']:.4f}]；{_direction_statement(latent_day, increase='latent drift 随 day 增加')}。
11. **behavior-conditioned drift 是否仍存在？** M6 target sessions 的 8-direction-bin conditioned mean drift 平均为 {conditioned_mean:.4f}（unconditional={unconditioned_mean:.4f}）；其与 day 的 r={m6_conditioned_day['pearson_r']:.4f}，95% CI=[{m6_conditioned_day['ci_low']:.4f},{m6_conditioned_day['ci_high']:.4f}]。非零距离只说明 occupancy 不能完全解释差异，不等于因果神经漂移。
12. **source F rollout error 是否随 day 增加？** M6 128-ms source-F error 与 day 的 r={m6_source_f_day['pearson_r']:.4f}，95% CI=[{m6_source_f_day['ci_low']:.4f},{m6_source_f_day['ci_high']:.4f}]；{_direction_statement(m6_source_f_day, increase='source-F rollout error 随 day 增加')}。
13. **DynamicsMismatch 是否随 day 增加？** M6 128-ms mismatch 与 day 的 Pearson r={day_dynamics['pearson_r']:.4f}，95% CI=[{day_dynamics['ci_low']:.4f},{day_dynamics['ci_high']:.4f}]；{_direction_statement(day_dynamics, increase='DynamicsMismatch 随 day 增加')}。
14. **performance drop 与谁最相关？** {('绝对 Pearson 最大的是 ' + MODEL_LABELS[strongest['model']] + '/' + strongest['drift_metric'] + f"，r={strongest['pearson_r']:.4f}") if strongest else '证据不足'}；同时检查 Spearman、BH p 与 CI，不只看单一 r。
15. **oracle normalization 恢复多少？** M3/M6/GRU 的 session-level 平均 current-R² 变化分别为 {oracle_recovery['m3_no_dynamics']['mean_current_R2_recovery']:.4f}/{oracle_recovery['m6_nonlinear_future']['mean_current_R2_recovery']:.4f}/{oracle_recovery['direct_future_gru']['mean_current_R2_recovery']:.4f}，约恢复各自平均 drop 的 {oracle_fraction_by_model['m3_no_dynamics']:.1%}/{oracle_fraction_by_model['m6_nonlinear_future']:.1%}/{oracle_fraction_by_model['direct_future_gru']:.1%}；对应 95% CI 见第 10 节。
16. **更支持哪种 drift？** 当前通过预定义证据门槛的是：{drift_conclusion}。其中 dynamics 类的 performance 关联由 **operator drift** 支持；128/256-ms DynamicsMismatch 与 performance drop 的 bootstrap CI 跨 0，尽管 mismatch 本身随 day 增长。单一非零距离不单独计为机制证据。
17. **下一阶段 adaptation target？** 按上游优先、且仅纳入获得支持的机制，建议顺序为：{adaptation_conclusion}。本阶段没有 target-decoder oracle，因此不把 decoder 失配伪装成已验证结论。
18. **是否支持继续显式 dynamics？** {explicit_dynamics_conclusion}

## 13. Artifacts 与限制

B1–B9 图、逐 seed long CSV、source/oracle wide CSV、session-seed mean CSV、slopes/correlations JSON、每 session latent bundle 与 target-oracle operators 均位于 `{output_root}`。Canonical bundles 将连续 test timeline 分成每 session 4 个不重叠 chunk，保持 `[trial,time,feature]` 与 group/session identity。主要限制：只有一个 monkey/entity，因此所有跨 session CI 是 Indy 内 session uncertainty，不能外推为猴群总体推断。
"""
    report_path = absolute_path(args.report)
    report_path.write_text(report, encoding="utf-8")
    analysis = {
        "source_session": source_session,
        "num_sessions": len(usable_sessions),
        "slopes": slopes,
        "correlations": correlations,
        "oracle_recovery": oracle_recovery,
        "day_vs_m6_dynamics_mismatch_128": day_dynamics,
        "day_vs_input_mean_drift": input_day,
        "day_vs_m6_latent_mean_drift": latent_day,
        "day_vs_drift_associations": day_associations,
        "paired_current_slope_difference_m6_minus_m3": slope_difference_m3,
        "paired_current_slope_difference_m6_minus_direct_gru": slope_difference_gru,
        "mechanism_evidence": {
            "observation_supported": observation_supported,
            "behavior_conditioned_representation_supported": representation_supported,
            "dynamics_supported": dynamics_supported,
            "supported_dynamics_metrics": supported_dynamics_metrics,
            "supported_categories": supported_categories,
            "adaptation_priority": adaptation_priorities,
            "explicit_dynamics_cross_session_support": m6_cross_session_support,
        },
        "performance_source_to_target_drop": performance_drop_by_model,
        "oracle_recovery_fraction_of_drop": oracle_fraction_by_model,
        "canonical_bundles": canonical,
    }
    write_json(output_root / "cross_session_analysis.json", analysis)
    print(f"config={config_path}")
    print(f"report={report_path}")
    print(f"analysis={output_root / 'cross_session_analysis.json'}")


if __name__ == "__main__":
    main()
