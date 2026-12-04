"""Leakage-separated observation, representation, and dynamics drift metrics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
import torch
from torch.utils.data import DataLoader, Subset

from src.body.data.odoherty_reaching import (
    AlignedSplit,
    CausalWindowDataset,
    NormalizationStats,
)
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.trainers.reaching_dynamics import _sequence_steps


def target_oracle_neural_stats(
    source_stats: NormalizationStats,
    target_train_stats: NormalizationStats,
) -> NormalizationStats:
    """Use target neural moments while retaining source label units/contracts."""

    if source_stats.neural_mean.shape != target_train_stats.neural_mean.shape:
        raise ValueError("Source/target neural dimensions differ.")
    return NormalizationStats(
        neural_mean=target_train_stats.neural_mean.copy(),
        neural_std=target_train_stats.neural_std.copy(),
        velocity_mean=source_stats.velocity_mean.copy(),
        velocity_std=source_stats.velocity_std.copy(),
        position_mean=source_stats.position_mean.copy(),
        position_std=source_stats.position_std.copy(),
    )


def observation_summary(
    normalized_spikes: np.ndarray,
    raw_spikes: np.ndarray,
) -> dict[str, np.ndarray | float]:
    if normalized_spikes.ndim != 2 or raw_spikes.shape != normalized_spikes.shape:
        raise ValueError("Observation arrays must both have shape [T,C].")
    population = np.sum(raw_spikes, axis=1, dtype=np.float64)
    covariance = LedoitWolf().fit(np.asarray(normalized_spikes, dtype=np.float64)).covariance_
    return {
        "normalized_mean": np.mean(normalized_spikes, axis=0, dtype=np.float64),
        "normalized_std": np.std(normalized_spikes, axis=0, dtype=np.float64),
        "normalized_covariance": covariance,
        "population_count_per_bin": float(np.mean(population)),
        "population_count_std_per_bin": float(np.std(population)),
    }


def observation_drift(
    source: Mapping[str, Any], target: Mapping[str, Any]
) -> dict[str, float]:
    source_mean = np.asarray(source["normalized_mean"], dtype=np.float64)
    target_mean = np.asarray(target["normalized_mean"], dtype=np.float64)
    source_std = np.asarray(source["normalized_std"], dtype=np.float64)
    target_std = np.asarray(target["normalized_std"], dtype=np.float64)
    if source_mean.shape != target_mean.shape or source_std.shape != target_std.shape:
        raise ValueError("Observation summary dimensions differ.")
    delta = target_mean - source_mean
    eps = 1e-8
    source_cov = np.asarray(source["normalized_covariance"], dtype=np.float64)
    target_cov = np.asarray(target["normalized_covariance"], dtype=np.float64)
    if source_cov.shape != target_cov.shape:
        raise ValueError("Observation covariance dimensions differ.")
    covariance_denominator = max(float(np.linalg.norm(source_cov, ord="fro")), eps)
    return {
        "input_mean_drift": float(np.mean(np.abs(delta))),
        "input_mean_l2_drift": float(np.linalg.norm(delta)),
        "input_mean_max_drift": float(np.max(np.abs(delta))),
        "input_scale_drift": float(
            np.mean(np.abs(np.log(np.maximum(target_std, eps) / np.maximum(source_std, eps))))
        ),
        "input_std_drift": float(np.sqrt(np.mean((target_std - source_std) ** 2))),
        "input_cov_drift": float(
            np.linalg.norm(target_cov - source_cov, ord="fro") / covariance_denominator
        ),
        "source_population_mean_count": float(source["population_count_per_bin"]),
        "target_population_mean_count": float(target["population_count_per_bin"]),
        "source_population_std_count": float(source["population_count_std_per_bin"]),
        "target_population_std_count": float(target["population_count_std_per_bin"]),
        "population_rate_shift": float(
            target["population_count_per_bin"] - source["population_count_per_bin"]
        ),
        "population_std_shift": float(
            target["population_count_std_per_bin"]
            - source["population_count_std_per_bin"]
        ),
    }


def latent_distribution_summary(latent: np.ndarray) -> dict[str, np.ndarray]:
    values = np.asarray(latent, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Latent values must be finite [T,Z] with T>=2.")
    return {
        "mean": np.mean(values, axis=0),
        "covariance": np.cov(values, rowvar=False),
    }


def latent_distribution_drift(
    source: Mapping[str, np.ndarray],
    target: Mapping[str, np.ndarray],
    *,
    source_scale: np.ndarray | None = None,
) -> dict[str, float]:
    source_mean = np.asarray(source["mean"], dtype=np.float64)
    target_mean = np.asarray(target["mean"], dtype=np.float64)
    source_cov = np.asarray(source["covariance"], dtype=np.float64)
    target_cov = np.asarray(target["covariance"], dtype=np.float64)
    if source_mean.shape != target_mean.shape or source_cov.shape != target_cov.shape:
        raise ValueError("Latent distribution dimensions differ.")
    scale = (
        np.ones_like(source_mean)
        if source_scale is None
        else np.maximum(np.asarray(source_scale, dtype=np.float64), 1e-8)
    )
    if scale.shape != source_mean.shape:
        raise ValueError("Source latent scale dimension differs from latent mean.")
    scaled_mean_delta = (target_mean - source_mean) / scale
    source_cov_scaled = source_cov / np.outer(scale, scale)
    target_cov_scaled = target_cov / np.outer(scale, scale)
    covariance_denominator = max(
        float(np.linalg.norm(source_cov_scaled, ord="fro")), 1e-8
    )
    return {
        "latent_mean_drift": float(np.linalg.norm(scaled_mean_delta)),
        "latent_cov_drift": float(
            np.linalg.norm(target_cov_scaled - source_cov_scaled, ord="fro")
            / covariance_denominator
        ),
    }


def behavior_conditioned_latent_drift(
    source_latent: np.ndarray,
    source_velocity: np.ndarray,
    target_latent: np.ndarray,
    target_velocity: np.ndarray,
    *,
    direction_bins: int,
    minimum_samples: int,
    speed_edges: Sequence[float] | None = None,
    source_scale: np.ndarray | None = None,
    minimum_valid_bins: int = 1,
) -> dict[str, float | int]:
    """Equal-weight latent drift in shared direction-by-fixed-speed bins."""

    arrays = (source_latent, source_velocity, target_latent, target_velocity)
    if any(np.asarray(value).ndim != 2 for value in arrays):
        raise ValueError("Latent and velocity inputs must be two-dimensional.")
    if len(source_latent) != len(source_velocity) or len(target_latent) != len(target_velocity):
        raise ValueError("Latent/behavior timelines are not aligned.")
    source_direction = np.arctan2(source_velocity[:, 1], source_velocity[:, 0])
    target_direction = np.arctan2(target_velocity[:, 1], target_velocity[:, 0])
    edges = np.linspace(-np.pi, np.pi, int(direction_bins) + 1)
    speed_thresholds = (
        np.asarray([-np.inf, np.inf], dtype=np.float64)
        if speed_edges is None
        else np.concatenate(
            ([-np.inf], np.asarray(speed_edges, dtype=np.float64), [np.inf])
        )
    )
    source_speed = np.linalg.norm(source_velocity, axis=1)
    target_speed = np.linalg.norm(target_velocity, axis=1)
    mean_values: list[float] = []
    cov_values: list[float] = []
    for direction_index in range(int(direction_bins)):
        for speed_index in range(len(speed_thresholds) - 1):
            source_mask = (
                (source_direction >= edges[direction_index])
                & (source_direction < edges[direction_index + 1])
                & (source_speed >= speed_thresholds[speed_index])
                & (source_speed < speed_thresholds[speed_index + 1])
            )
            target_mask = (
                (target_direction >= edges[direction_index])
                & (target_direction < edges[direction_index + 1])
                & (target_speed >= speed_thresholds[speed_index])
                & (target_speed < speed_thresholds[speed_index + 1])
            )
            if (
                source_mask.sum() < int(minimum_samples)
                or target_mask.sum() < int(minimum_samples)
            ):
                continue
            drift = latent_distribution_drift(
                latent_distribution_summary(source_latent[source_mask]),
                latent_distribution_summary(target_latent[target_mask]),
                source_scale=source_scale,
            )
            mean_values.append(drift["latent_mean_drift"])
            cov_values.append(drift["latent_cov_drift"])
    if not mean_values:
        return {
            "behavior_conditioned_latent_mean_drift": float("nan"),
            "behavior_conditioned_latent_cov_drift": float("nan"),
            "behavior_conditioned_bins_used": 0,
            "behavior_conditioned_total_bins": int(
                direction_bins * (len(speed_thresholds) - 1)
            ),
            "behavior_conditioned_reliable": False,
        }
    return {
        "behavior_conditioned_latent_mean_drift": float(np.mean(mean_values)),
        "behavior_conditioned_latent_cov_drift": float(np.mean(cov_values)),
        "behavior_conditioned_bins_used": len(mean_values),
        "behavior_conditioned_total_bins": int(
            direction_bins * (len(speed_thresholds) - 1)
        ),
        "behavior_conditioned_reliable": len(mean_values) >= int(minimum_valid_bins),
    }


@torch.no_grad()
def extract_consecutive_latents(
    model: LatentVelocityModel,
    split: AlignedSplit,
    config: Mapping[str, Any],
    device: torch.device,
    *,
    maximum_samples: int,
) -> dict[str, np.ndarray]:
    """Extract a bounded consecutive train segment for oracle transition fitting."""

    sequence_steps = _sequence_steps(config)
    dataset = CausalWindowDataset(split, sequence_steps=sequence_steps, sample_step=1)
    count = min(len(dataset), int(maximum_samples))
    if count < 3:
        raise ValueError("Too few consecutive latent samples for transition fitting.")
    subset = Subset(dataset, range(count))
    loader = DataLoader(
        subset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
    )
    model.eval()
    latents: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        z = model.encoder(x)[:, sequence_steps - 1]
        latents.append(z.cpu().numpy())
        indices.append(batch["center_index"].numpy())
    index = np.concatenate(indices)
    if not np.all(np.diff(index) == 1):
        raise AssertionError("Oracle transition fit samples are not consecutive.")
    return {"latent": np.concatenate(latents), "indices": index}


def fit_oracle_linear_dynamics(
    train_latent: np.ndarray,
    *,
    alpha: float,
    maximum_pairs: int,
) -> dict[str, np.ndarray | float | int]:
    """Fit target-train-only one-step ridge dynamics in frozen source coordinates."""

    values = np.asarray(train_latent, dtype=np.float64)
    if values.ndim != 2 or len(values) < 3 or not np.isfinite(values).all():
        raise ValueError("train_latent must be finite [T,Z].")
    pair_count = min(len(values) - 1, int(maximum_pairs))
    model = Ridge(alpha=float(alpha), fit_intercept=True, solver="lsqr")
    model.fit(values[:pair_count], values[1:pair_count + 1])
    return {
        "coefficient": np.asarray(model.coef_, dtype=np.float64),
        "intercept": np.asarray(model.intercept_, dtype=np.float64),
        "alpha": float(alpha),
        "num_fit_pairs": pair_count,
    }


def rollout_oracle_linear_dynamics(
    model: Mapping[str, Any],
    initial_latent: np.ndarray,
    target_future_latent: np.ndarray,
    *,
    horizons: Sequence[int],
) -> dict[str, float]:
    coefficient = np.asarray(model["coefficient"], dtype=np.float64)
    intercept = np.asarray(model["intercept"], dtype=np.float64)
    state = np.asarray(initial_latent, dtype=np.float64)
    targets = np.asarray(target_future_latent, dtype=np.float64)
    if state.ndim != 2 or targets.ndim != 3:
        raise ValueError("Expected initial [N,Z] and target future [N,K,Z].")
    if state.shape != (targets.shape[0], targets.shape[2]):
        raise ValueError("Oracle rollout initial/target shapes disagree.")
    requested = set(int(value) for value in horizons)
    if max(requested) > targets.shape[1]:
        raise ValueError("Oracle horizon exceeds target future length.")
    output: dict[str, float] = {}
    for step in range(1, max(requested) + 1):
        state = state @ coefficient.T + intercept
        if step in requested:
            output[str(step)] = float(
                np.sqrt(np.mean((state - targets[:, step - 1]) ** 2))
            )
    return output


def operator_drift(
    source_model: Mapping[str, Any], target_model: Mapping[str, Any]
) -> float:
    source = np.asarray(source_model["coefficient"], dtype=np.float64)
    target = np.asarray(target_model["coefficient"], dtype=np.float64)
    if source.shape != target.shape:
        raise ValueError("Oracle dynamics operators use different coordinates.")
    return float(
        np.linalg.norm(target - source, ord="fro")
        / max(np.linalg.norm(source, ord="fro"), 1e-12)
    )


def one_step_transition_alignment(
    current: np.ndarray,
    true_next: np.ndarray,
    predicted_next: np.ndarray,
) -> dict[str, float]:
    """Describe one-step transition magnitude and directional alignment."""

    current = np.asarray(current, dtype=np.float64)
    true_next = np.asarray(true_next, dtype=np.float64)
    predicted_next = np.asarray(predicted_next, dtype=np.float64)
    if current.shape != true_next.shape or current.shape != predicted_next.shape:
        raise ValueError("One-step latent arrays must have identical [N,Z] shapes.")
    true_step = true_next - current
    predicted_step = predicted_next - current
    true_norm = np.linalg.norm(true_step, axis=1)
    predicted_norm = np.linalg.norm(predicted_step, axis=1)
    cosine = np.sum(true_step * predicted_step, axis=1) / np.maximum(
        true_norm * predicted_norm, 1e-12
    )
    return {
        "transition_true_step_magnitude_mean": float(np.mean(true_norm)),
        "transition_predicted_step_magnitude_mean": float(np.mean(predicted_norm)),
        "transition_step_ratio": float(
            np.mean(predicted_norm) / max(np.mean(true_norm), 1e-12)
        ),
        "transition_cosine_mean": float(np.mean(cosine)),
        "transition_cosine_median": float(np.median(cosine)),
    }
