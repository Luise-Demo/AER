"""Pure metrics for the frozen-M6 latent-transition timescale diagnostic."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.signal import welch


def _as_displacements(
    current: np.ndarray, teacher: np.ndarray, learned: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    current = np.asarray(current, dtype=np.float64)
    teacher = np.asarray(teacher, dtype=np.float64)
    learned = np.asarray(learned, dtype=np.float64)
    if current.ndim != 2 or teacher.ndim != 3 or learned.shape != teacher.shape:
        raise ValueError("Expected current=[N,Z], teacher=learned=[N,H,Z].")
    if teacher.shape[0] != current.shape[0] or teacher.shape[2] != current.shape[1]:
        raise ValueError("Latent array dimensions do not agree.")
    return learned - current[:, None, :], teacher - current[:, None, :]


def _cosine_rows(left: np.ndarray, right: np.ndarray, epsilon: float) -> np.ndarray:
    numerator = np.sum(left * right, axis=-1)
    denominator = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    return numerator / np.maximum(denominator, float(epsilon))


def transition_metric_rows(
    current: np.ndarray,
    teacher: np.ndarray,
    learned: np.ndarray,
    decoder_weight: np.ndarray,
    horizon_steps: Sequence[int],
    *,
    epsilon: float = 1e-8,
) -> list[dict[str, Any]]:
    """Summarize full-latent and decoder-sensitive displacements by horizon."""

    learned_delta, true_delta = _as_displacements(current, teacher, learned)
    weight = np.asarray(decoder_weight, dtype=np.float64)
    if weight.ndim != 2 or weight.shape[1] != current.shape[1]:
        raise ValueError("decoder_weight must have shape [output, latent].")
    learned_behavior = learned_delta @ weight.T
    true_behavior = true_delta @ weight.T
    output: list[dict[str, Any]] = []
    for index, step in enumerate(horizon_steps):
        lf = learned_delta[:, index]
        lt = true_delta[:, index]
        bf = learned_behavior[:, index]
        bt = true_behavior[:, index]
        learned_norm = np.linalg.norm(lf, axis=1)
        true_norm = np.linalg.norm(lt, axis=1)
        behavior_learned_norm = np.linalg.norm(bf, axis=1)
        behavior_true_norm = np.linalg.norm(bt, axis=1)
        pointwise_ratio = learned_norm / (true_norm + float(epsilon))
        behavior_pointwise_ratio = behavior_learned_norm / (
            behavior_true_norm + float(epsilon)
        )
        cosine = _cosine_rows(lf, lt, epsilon)
        behavior_cosine = _cosine_rows(bf, bt, epsilon)
        f_rmse = float(np.sqrt(np.mean(np.square(learned[:, index] - teacher[:, index]))))
        identity_rmse = float(
            np.sqrt(np.mean(np.square(current - teacher[:, index])))
        )
        relative_error = f_rmse / (identity_rmse + float(epsilon))
        row = {
            "horizon_steps": int(step),
            "n_samples": int(len(current)),
            "step_ratio": float(learned_norm.mean() / (true_norm.mean() + epsilon)),
            "pointwise_ratio_mean": float(pointwise_ratio.mean()),
            "pointwise_ratio_median": float(np.median(pointwise_ratio)),
            "pointwise_ratio_p05": float(np.percentile(pointwise_ratio, 5)),
            "pointwise_ratio_p25": float(np.percentile(pointwise_ratio, 25)),
            "pointwise_ratio_p75": float(np.percentile(pointwise_ratio, 75)),
            "pointwise_ratio_p95": float(np.percentile(pointwise_ratio, 95)),
            "cosine_mean": float(cosine.mean()),
            "cosine_median": float(np.median(cosine)),
            "cosine_fraction_gt_0": float(np.mean(cosine > 0.0)),
            "cosine_fraction_gt_0_5": float(np.mean(cosine > 0.5)),
            "behavior_step_ratio": float(
                behavior_learned_norm.mean() / (behavior_true_norm.mean() + epsilon)
            ),
            "behavior_pointwise_ratio_mean": float(behavior_pointwise_ratio.mean()),
            "behavior_pointwise_ratio_median": float(np.median(behavior_pointwise_ratio)),
            "behavior_cosine_mean": float(behavior_cosine.mean()),
            "behavior_cosine_median": float(np.median(behavior_cosine)),
            "behavior_cosine_fraction_gt_0": float(np.mean(behavior_cosine > 0.0)),
            "behavior_cosine_fraction_gt_0_5": float(
                np.mean(behavior_cosine > 0.5)
            ),
            "f_rmse": f_rmse,
            "identity_rmse": identity_rmse,
            "relative_error_ratio": float(relative_error),
            "latent_f_gain": float(identity_rmse - f_rmse),
            "normalized_f_gain": float(1.0 - relative_error),
            "mean_learned_displacement_norm": float(learned_norm.mean()),
            "mean_true_displacement_norm": float(true_norm.mean()),
        }
        output.append(row)
    return output


def fit_displacement_scale(
    current: np.ndarray, teacher: np.ndarray, learned: np.ndarray, *, epsilon: float = 1e-12
) -> float:
    """Fit one scalar for z_t + a * (F^h(z_t) - z_t), never recursive scaling."""

    learned_delta = np.asarray(learned, dtype=np.float64) - np.asarray(
        current, dtype=np.float64
    )
    true_delta = np.asarray(teacher, dtype=np.float64) - np.asarray(
        current, dtype=np.float64
    )
    denominator = float(np.sum(np.square(learned_delta)))
    if denominator <= float(epsilon):
        return 0.0
    return float(np.sum(learned_delta * true_delta) / denominator)


def scale_diagnostic(
    current: np.ndarray,
    teacher: np.ndarray,
    learned: np.ndarray,
    truth_velocity: np.ndarray,
    decoder_weight: np.ndarray,
    decoder_bias: np.ndarray,
    velocity_mean: np.ndarray,
    velocity_std: np.ndarray,
    scale: float,
) -> dict[str, float]:
    """Evaluate an externally selected displacement scale on one test horizon."""

    from src.body.evaluation.reaching_metrics import regression_metrics

    current = np.asarray(current, dtype=np.float64)
    teacher = np.asarray(teacher, dtype=np.float64)
    learned = np.asarray(learned, dtype=np.float64)
    scaled = current + float(scale) * (learned - current)
    original_rmse = float(np.sqrt(np.mean(np.square(learned - teacher))))
    scaled_rmse = float(np.sqrt(np.mean(np.square(scaled - teacher))))
    weight = np.asarray(decoder_weight, dtype=np.float64)
    bias = np.asarray(decoder_bias, dtype=np.float64)
    original_normalized = learned @ weight.T + bias
    scaled_normalized = scaled @ weight.T + bias
    velocity_mean = np.asarray(velocity_mean, dtype=np.float64)
    velocity_std = np.asarray(velocity_std, dtype=np.float64)
    original_velocity = original_normalized * velocity_std + velocity_mean
    scaled_velocity = scaled_normalized * velocity_std + velocity_mean
    original_behavior = regression_metrics(truth_velocity, original_velocity)
    scaled_behavior = regression_metrics(truth_velocity, scaled_velocity)
    return {
        "original_latent_rmse": original_rmse,
        "scaled_latent_rmse": scaled_rmse,
        "latent_rmse_improvement": original_rmse - scaled_rmse,
        "original_behavior_mean_r2": float(original_behavior["mean_r2"]),
        "scaled_behavior_mean_r2": float(scaled_behavior["mean_r2"]),
        "behavior_mean_r2_improvement": float(
            scaled_behavior["mean_r2"] - original_behavior["mean_r2"]
        ),
    }


def increment_psd(
    true_increment: np.ndarray,
    f_increment: np.ndarray,
    *,
    sampling_rate_hz: float,
    bands_hz: Sequence[Sequence[float]],
) -> tuple[dict[str, np.ndarray], list[dict[str, float]]]:
    """Welch PSD averaged over latent dimensions plus descriptive band fractions."""

    true_increment = np.asarray(true_increment, dtype=np.float64)
    f_increment = np.asarray(f_increment, dtype=np.float64)
    if true_increment.shape != f_increment.shape or true_increment.ndim != 2:
        raise ValueError("Increment arrays must share [time, latent] shape.")
    nperseg = min(2048, len(true_increment))
    frequency, true_power = welch(
        true_increment, fs=float(sampling_rate_hz), axis=0, nperseg=nperseg
    )
    f_frequency, f_power = welch(
        f_increment, fs=float(sampling_rate_hz), axis=0, nperseg=nperseg
    )
    if not np.array_equal(frequency, f_frequency):
        raise AssertionError("PSD frequency grids differ.")
    spectra = {
        "frequency_hz": frequency,
        "true_psd": true_power.mean(axis=1),
        "f_psd": f_power.mean(axis=1),
    }
    rows: list[dict[str, float]] = []
    for name, power in (("true", true_power), ("f", f_power)):
        averaged = power.mean(axis=1)
        total = float(np.trapz(averaged, frequency))
        for band_index, (low, high) in enumerate(bands_hz):
            is_last = band_index == len(bands_hz) - 1
            mask = (frequency >= float(low)) & (
                (frequency <= float(high)) if is_last else (frequency < float(high))
            )
            band_power = float(np.trapz(averaged[mask], frequency[mask]))
            rows.append(
                {
                    "series": name,
                    "low_hz": float(low),
                    "high_hz": float(high),
                    "absolute_power": band_power,
                    "fraction_total_power": band_power / total if total > 0 else float("nan"),
                }
            )
    return spectra, rows


def seed_mean_rows(
    rows: Sequence[Mapping[str, Any]], group_keys: Sequence[str], metric_keys: Sequence[str]
) -> list[dict[str, Any]]:
    """Small dependency-free aggregation helper used by the report builder."""

    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    output: list[dict[str, Any]] = []
    for key, values in sorted(groups.items()):
        item = dict(zip(group_keys, key))
        item["n_seeds"] = len(values)
        for metric in metric_keys:
            array = np.asarray([float(value[metric]) for value in values], dtype=np.float64)
            item[metric] = float(array.mean())
            item[f"{metric}_seed_sd"] = float(array.std(ddof=1)) if len(array) > 1 else 0.0
        output.append(item)
    return output
