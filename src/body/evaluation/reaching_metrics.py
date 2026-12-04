"""Metrics and leakage-safe timeline aggregation for reaching regression."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import r2_score

from src.body.data.odoherty_reaching import NormalizationStats


def _axis_correlation(truth: np.ndarray, prediction: np.ndarray) -> list[float]:
    output = []
    for axis in range(2):
        if np.std(truth[:, axis]) < 1e-12 or np.std(prediction[:, axis]) < 1e-12:
            output.append(float("nan"))
        else:
            output.append(float(np.corrcoef(truth[:, axis], prediction[:, axis])[0, 1]))
    return output


def regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != 2:
        raise ValueError(f"Expected matching [N,2] arrays, got {truth.shape}, {prediction.shape}")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Regression metrics require finite values.")
    r2 = [float(r2_score(truth[:, axis], prediction[:, axis])) for axis in range(2)]
    rmse = np.sqrt(np.mean((truth - prediction) ** 2, axis=0)).astype(float).tolist()
    correlation = _axis_correlation(truth, prediction)
    return {
        "num_samples": int(len(truth)),
        "r2_x": r2[0],
        "r2_y": r2[1],
        "mean_r2": float(np.mean(r2)),
        "rmse_x_mm_s": rmse[0],
        "rmse_y_mm_s": rmse[1],
        "rmse_mm_s": float(np.sqrt(np.mean((truth - prediction) ** 2))),
        "pearson_r_x": correlation[0],
        "pearson_r_y": correlation[1],
        "mean_pearson_r": float(np.nanmean(correlation)),
    }


def denormalize_velocity(values: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values * stats.velocity_std + stats.velocity_mean


def persistence_current(velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    velocity = np.asarray(velocity)
    if len(velocity) < 2:
        raise ValueError("Persistence needs at least two samples.")
    return velocity[1:], velocity[:-1]


def persistence_future(
    velocity: np.ndarray, horizons: Sequence[int]
) -> dict[int, dict[str, Any]]:
    velocity = np.asarray(velocity)
    result = {}
    for horizon in horizons:
        step = int(horizon)
        if step < 1 or step >= len(velocity):
            raise ValueError(f"Invalid persistence horizon {step}.")
        result[step] = regression_metrics(velocity[step:], velocity[:-step])
    return result


def future_regression_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    horizons: Sequence[int],
) -> dict[int, dict[str, Any]]:
    """Evaluate selected steps from matching ``[N,K,2]`` arrays."""

    truth = np.asarray(truth)
    prediction = np.asarray(prediction)
    if truth.shape != prediction.shape or truth.ndim != 3 or truth.shape[-1] != 2:
        raise ValueError(f"Expected matching [N,K,2] arrays, got {truth.shape}, {prediction.shape}")
    result = {}
    for horizon in horizons:
        index = int(horizon) - 1
        if not 0 <= index < truth.shape[1]:
            raise ValueError(f"Horizon {horizon} is outside K={truth.shape[1]}.")
        result[int(horizon)] = regression_metrics(truth[:, index], prediction[:, index])
    return result


def merge_duplicate_predictions(
    indices: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average repeated predictions for an absolute timeline index."""

    indices = np.asarray(indices, dtype=np.int64)
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if len(indices) != len(truth) or truth.shape != prediction.shape:
        raise ValueError("Timeline aggregation inputs have inconsistent shapes.")
    unique, inverse = np.unique(indices, return_inverse=True)
    truth_sum = np.zeros((len(unique), truth.shape[1]), dtype=np.float64)
    pred_sum = np.zeros_like(truth_sum)
    counts = np.zeros(len(unique), dtype=np.float64)
    np.add.at(truth_sum, inverse, truth)
    np.add.at(pred_sum, inverse, prediction)
    np.add.at(counts, inverse, 1.0)
    return unique, truth_sum / counts[:, None], pred_sum / counts[:, None]


def metrics_by_horizon_ms(
    values: Mapping[int, dict[str, Any]], stride_ms: float
) -> dict[str, dict[str, Any]]:
    return {f"{int(step * stride_ms)}ms": metrics for step, metrics in values.items()}
