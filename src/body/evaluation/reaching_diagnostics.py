"""Qualitative diagnostics for time-resolved reaching latents."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
import torch

from src.body.data.odoherty_reaching import AlignedSplit, write_json
from src.body.models.reaching_decoders import LatentVelocityModel


def mean_feature_autocorrelation(values: np.ndarray, max_steps: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or len(values) <= int(max_steps):
        raise ValueError("Autocorrelation expects [time,feature] with enough samples.")
    centered = values - values.mean(axis=0, keepdims=True)
    variance = np.mean(centered * centered, axis=0)
    valid = variance > 1e-12
    if not valid.any():
        return np.ones(int(max_steps) + 1, dtype=np.float64)
    centered = centered[:, valid]
    variance = variance[valid]
    output = [1.0]
    for lag in range(1, int(max_steps) + 1):
        covariance = np.mean(centered[:-lag] * centered[lag:], axis=0)
        output.append(float(np.mean(covariance / variance)))
    return np.asarray(output)


@torch.no_grad()
def _latent_delta(
    model: LatentVelocityModel,
    latent: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    if model.dynamics is None:
        return np.zeros_like(latent)
    rows = []
    model.eval()
    for start in range(0, len(latent), int(batch_size)):
        state = torch.from_numpy(latent[start:start + int(batch_size)]).to(device)
        rows.append((model.dynamics(state) - state).cpu().numpy())
    return np.concatenate(rows)


def _save_pca_panels(
    projected: np.ndarray, velocity: np.ndarray, output: Path
) -> None:
    speed = np.linalg.norm(velocity, axis=1)
    direction = np.arctan2(velocity[:, 1], velocity[:, 0])
    values = (
        (velocity[:, 0], "vx (mm/s)", "coolwarm"),
        (velocity[:, 1], "vy (mm/s)", "coolwarm"),
        (speed, "speed (mm/s)", "viridis"),
        (direction, "movement direction (rad)", "hsv"),
    )
    step = max(1, len(projected) // 30000)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    for axis, (color, title, cmap) in zip(axes.ravel(), values):
        scatter = axis.scatter(
            projected[::step, 0],
            projected[::step, 1],
            c=color[::step],
            s=2,
            alpha=0.55,
            cmap=cmap,
            rasterized=True,
        )
        axis.set(xlabel="train-PCA PC1", ylabel="train-PCA PC2", title=title)
        fig.colorbar(scatter, ax=axis, shrink=0.8)
    fig.suptitle("Test latent projected through training-only PCA")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _save_autocorrelation(
    latent: np.ndarray,
    raw_spikes: np.ndarray,
    max_steps: int,
    stride_ms: float,
    output: Path,
) -> dict[str, list[float]]:
    latent_ac = mean_feature_autocorrelation(latent, max_steps)
    raw_ac = mean_feature_autocorrelation(raw_spikes, max_steps)
    time_ms = np.arange(max_steps + 1) * float(stride_ms)
    fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    axis.plot(time_ms, raw_ac, label="normalized spike features")
    axis.plot(time_ms, latent_ac, label="GRU latent")
    axis.axhline(0.0, color="black", linewidth=0.6)
    axis.set(xlabel="lag (ms)", ylabel="mean feature autocorrelation", title="Test temporal autocorrelation")
    axis.legend()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return {"lag_ms": time_ms.tolist(), "raw_spikes": raw_ac.tolist(), "latent": latent_ac.tolist()}


def _save_vector_field(
    projected: np.ndarray,
    projected_delta: np.ndarray,
    output: Path,
) -> None:
    step = max(1, len(projected) // 1200)
    fig, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    axis.quiver(
        projected[::step, 0],
        projected[::step, 1],
        projected_delta[::step, 0],
        projected_delta[::step, 1],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        alpha=0.35,
        width=0.002,
    )
    axis.set(
        xlabel="train-PCA PC1",
        ylabel="train-PCA PC2",
        title="Learned one-step latent displacement (qualitative only)",
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _direction_transitions(
    projected: np.ndarray,
    projected_delta: np.ndarray,
    velocity: np.ndarray,
    bins: int,
    output: Path,
) -> list[dict[str, Any]]:
    direction = np.mod(np.arctan2(velocity[:, 1], velocity[:, 0]), 2.0 * np.pi)
    edges = np.linspace(0.0, 2.0 * np.pi, int(bins) + 1)
    labels = np.clip(np.digitize(direction, edges) - 1, 0, int(bins) - 1)
    rows = []
    fig, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    colors = plt.get_cmap("hsv")(np.linspace(0.0, 1.0, int(bins), endpoint=False))
    for index in range(int(bins)):
        selected = labels == index
        mean_state = projected[selected].mean(axis=0)
        mean_delta = projected_delta[selected].mean(axis=0)
        axis.quiver(
            mean_state[0], mean_state[1], mean_delta[0], mean_delta[1],
            color=colors[index], angles="xy", scale_units="xy", scale=1.0,
        )
        axis.scatter(mean_state[0], mean_state[1], color=colors[index], label=f"bin {index}")
        rows.append(
            {
                "direction_bin": index,
                "start_rad": float(edges[index]),
                "end_rad": float(edges[index + 1]),
                "num_samples": int(selected.sum()),
                "mean_pc": mean_state.astype(float).tolist(),
                "mean_delta_pc": mean_delta.astype(float).tolist(),
            }
        )
    axis.set(
        xlabel="train-PCA PC1",
        ylabel="train-PCA PC2",
        title="Velocity-direction-conditioned latent transition",
    )
    axis.legend(ncol=2, fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return rows


def save_latent_diagnostics(
    model: LatentVelocityModel,
    *,
    train_latent: Mapping[str, np.ndarray],
    test_diagnostics: Mapping[str, np.ndarray],
    test_split: AlignedSplit,
    config: Mapping[str, Any],
    device: torch.device,
    output_dir: Path,
    session_name: str,
    arm: str,
    seed: int,
) -> dict[str, Any]:
    """Fit every data-dependent visualization transform on training data only."""

    output_dir.mkdir(parents=True, exist_ok=True)
    train_z = np.asarray(train_latent["latent"], dtype=np.float32)
    test_z = np.asarray(test_diagnostics["latent"], dtype=np.float32)
    if train_z.ndim != 2 or test_z.ndim != 2 or train_z.shape[1] != test_z.shape[1]:
        raise ValueError("Latent diagnostics require matching [time,feature] arrays.")
    pca = PCA(n_components=2, svd_solver="full").fit(train_z)
    projected = pca.transform(test_z)
    delta = _latent_delta(model, test_z, device)
    projected_delta = delta @ pca.components_.T
    velocity = np.asarray(test_diagnostics["truth_current"])
    indices = np.asarray(test_diagnostics["indices"], dtype=np.int64)
    raw_spikes = test_split.spikes[indices]
    _save_pca_panels(projected, velocity, output_dir / "latent_pca_velocity.png")
    autocorrelation = _save_autocorrelation(
        test_z,
        raw_spikes,
        int(config["evaluation"]["autocorrelation_max_steps"]),
        float(config["preprocessing"]["stride_ms"]),
        output_dir / "latent_autocorrelation.png",
    )
    _save_vector_field(projected, projected_delta, output_dir / "dynamics_vector_field.png")
    direction_rows = _direction_transitions(
        projected,
        projected_delta,
        velocity,
        int(config["evaluation"]["direction_bins"]),
        output_dir / "velocity_conditioned_transition.png",
    )
    result = {
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.astype(float).tolist(),
        "pca_fit_split": "train",
        "autocorrelation": autocorrelation,
        "direction_transitions": direction_rows,
        "interpretation_boundary": "PCA/quiver plots are qualitative learned-state diagnostics, not evidence of biological neural dynamics.",
    }
    write_json(output_dir / "diagnostic_metrics.json", result)
    # One unsegmented continuous recording is represented as one trial-like sequence.
    np.savez_compressed(
        output_dir / "canonical_test_latents.npz",
        Z=test_z[None, :, :],
        time_s=test_split.neural_times_s[indices],
    )
    with (output_dir / "canonical_test_metadata.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "trial_id", "entity_id", "group_id", "condition", "split", "layer", "seed"
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "trial_id": f"{session_name}:continuous_test",
                "entity_id": session_name.split("_")[0],
                "group_id": session_name,
                "condition": "continuous_reaching",
                "split": "test",
                "layer": f"{arm}:latent",
                "seed": int(seed),
            }
        )
    return result
