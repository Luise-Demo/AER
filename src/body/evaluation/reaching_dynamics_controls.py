"""Causal latent extrapolation controls for reaching dynamics experiments."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.body.data.odoherty_reaching import (
    AlignedSplit,
    CausalWindowDataset,
    NormalizationStats,
)
from src.body.evaluation.reaching_metrics import (
    denormalize_velocity,
    future_regression_metrics,
)
from src.body.models.reaching_decoders import LatentVelocityModel, rollout_dynamics
from src.body.trainers.reaching_dynamics import _sequence_steps


def latent_extrapolation_rollouts(
    latent_sequence: torch.Tensor,
    *,
    current_index: int,
    rollout_steps: int,
    local_linear_windows: Sequence[int],
) -> dict[str, torch.Tensor]:
    """Predict future latent states using parameter-free causal controls.

    Args:
        latent_sequence: Teacher-encoded states ``[B,T,Z]``. Predictions below
            read only ``latent_sequence[:, :current_index + 1]``.
        current_index: Index of the causal current state.
        rollout_steps: Number of 4-ms steps to extrapolate.
        local_linear_windows: Past-state counts used for least-squares slopes.
    """

    if latent_sequence.ndim != 3:
        raise ValueError("latent_sequence must have shape [B,T,Z].")
    index = int(current_index)
    steps = int(rollout_steps)
    if index < 1 or steps < 1 or index >= latent_sequence.shape[1]:
        raise ValueError("Invalid current index or rollout length.")
    current = latent_sequence[:, index]  # [B,Z]
    future_k = torch.arange(
        1, steps + 1, device=latent_sequence.device, dtype=latent_sequence.dtype
    ).view(1, steps, 1)
    delta = current - latent_sequence[:, index - 1]
    output = {
        "identity": current[:, None, :].expand(-1, steps, -1),
        "constant_velocity": current[:, None, :] + future_k * delta[:, None, :],
    }
    for raw_window in local_linear_windows:
        window = int(raw_window)
        if window < 2 or window > index + 1:
            raise ValueError(
                f"local-linear window={window} is incompatible with current_index={index}."
            )
        history = latent_sequence[:, index - window + 1:index + 1]  # [B,W,Z]
        tau = torch.arange(window, device=history.device, dtype=history.dtype)
        centered = tau - tau.mean()
        denominator = centered.square().sum()
        slope = (history * centered.view(1, window, 1)).sum(dim=1) / denominator
        intercept = history.mean(dim=1) - slope * tau.mean()
        future_tau = (window - 1) + future_k
        prediction = intercept[:, None, :] + future_tau * slope[:, None, :]
        if prediction.shape != (len(history), steps, history.shape[-1]):
            raise AssertionError(f"Unexpected local-linear shape: {prediction.shape}")
        output[f"local_linear_w{window}"] = prediction
    return output


def select_local_linear_window(
    validation_metrics: Mapping[str, Any],
    *,
    candidates: Sequence[int],
    selection_horizons: Sequence[int],
) -> int:
    """Select one local-linear history window using validation R² only."""

    scores: dict[int, float] = {}
    for candidate in candidates:
        method = f"local_linear_w{int(candidate)}"
        values = validation_metrics["future_velocity"][method]
        scores[int(candidate)] = float(
            np.mean([float(values[str(int(step))]["mean_r2"]) for step in selection_horizons])
        )
    return max(scores, key=scores.get)


@torch.no_grad()
def evaluate_latent_with_controls(
    model: LatentVelocityModel,
    split: AlignedSplit,
    stats: NormalizationStats,
    config: Mapping[str, Any],
    device: torch.device,
    *,
    local_linear_windows: Sequence[int],
    return_target_future_latent: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate learned dynamics and all temporal controls on one split."""

    model.eval()
    sequence_steps = _sequence_steps(config)
    rollout_steps = int(config["evaluation"]["rollout_steps"])
    horizons = tuple(int(value) for value in config["evaluation"]["future_horizon_steps"])
    if max(horizons) > rollout_steps:
        raise ValueError("Evaluation horizon exceeds rollout_steps.")
    dataset = CausalWindowDataset(
        split,
        sequence_steps=sequence_steps,
        future_steps=rollout_steps,
        sample_step=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
    )
    truth_rows: list[np.ndarray] = []
    prediction_rows: dict[str, list[np.ndarray]] = {}
    latent_squared_rows: dict[str, list[np.ndarray]] = {}
    index_rows: list[np.ndarray] = []
    current_latent_rows: list[np.ndarray] = []
    target_future_rows: list[np.ndarray] = []
    for batch in loader:
        full_x = batch["x"].to(device, non_blocking=True)
        # The encoder is causal. Future x samples produce teacher targets only;
        # every control below slices states at or before current_index.
        latent_sequence = model.encoder(full_x)
        current_index = sequence_steps - 1
        target_latent = latent_sequence[
            :, current_index + 1:current_index + rollout_steps + 1
        ]
        controls = latent_extrapolation_rollouts(
            latent_sequence,
            current_index=current_index,
            rollout_steps=rollout_steps,
            local_linear_windows=local_linear_windows,
        )
        current_latent = latent_sequence[:, current_index]
        if model.dynamics is None:
            controls["learned"] = controls["identity"]
        else:
            controls["learned"] = rollout_dynamics(
                model.dynamics, current_latent, rollout_steps
            )
        for method, predicted_latent in controls.items():
            if predicted_latent.shape != target_latent.shape:
                raise AssertionError(
                    f"{method} latent shape {predicted_latent.shape} != {target_latent.shape}"
                )
            predicted_velocity = model.velocity_decoder(predicted_latent)
            prediction_rows.setdefault(method, []).append(predicted_velocity.cpu().numpy())
            latent_squared_rows.setdefault(method, []).append(
                (predicted_latent - target_latent).square().mean(dim=-1).cpu().numpy()
            )
        truth_rows.append(batch["velocity"].numpy()[:, 1:])
        index_rows.append(batch["center_index"].numpy())
        current_latent_rows.append(current_latent.cpu().numpy())
        if return_target_future_latent:
            target_future_rows.append(target_latent.cpu().numpy())

    truth_normalized = np.concatenate(truth_rows)
    truth = denormalize_velocity(truth_normalized, stats)
    future_velocity: dict[str, Any] = {}
    latent_rmse: dict[str, Any] = {}
    for method in prediction_rows:
        prediction = denormalize_velocity(np.concatenate(prediction_rows[method]), stats)
        future_velocity[method] = {
            str(step): value
            for step, value in future_regression_metrics(truth, prediction, horizons).items()
        }
        squared = np.concatenate(latent_squared_rows[method])
        latent_rmse[method] = {
            str(step): float(np.sqrt(np.mean(squared[:, step - 1]))) for step in horizons
        }

    indices = np.concatenate(index_rows)
    current_velocity = split.velocity_mm_s[indices]
    previous_velocity = split.velocity_mm_s[indices - 1]
    horizon_k = np.arange(1, rollout_steps + 1, dtype=np.float32)[None, :, None]
    behavior_predictions = {
        "behavior_persistence": np.repeat(
            current_velocity[:, None, :], rollout_steps, axis=1
        ),
        "behavior_constant_acceleration": (
            current_velocity[:, None, :]
            + horizon_k * (current_velocity - previous_velocity)[:, None, :]
        ),
    }
    for method, prediction in behavior_predictions.items():
        future_velocity[method] = {
            str(step): value
            for step, value in future_regression_metrics(truth, prediction, horizons).items()
        }

    arrays = {
        "indices": indices,
        "current_latent": np.concatenate(current_latent_rows),
        "truth_future_velocity_mm_s": truth,
    }
    if return_target_future_latent:
        arrays["target_future_latent"] = np.concatenate(target_future_rows)
    return {
        "future_velocity": future_velocity,
        "latent_rmse": latent_rmse,
        "num_origins": int(len(indices)),
        "local_linear_windows": [int(value) for value in local_linear_windows],
    }, arrays
