from __future__ import annotations

import numpy as np
import torch

from src.body.evaluation.reaching_metrics import (
    merge_duplicate_predictions,
    persistence_future,
    regression_metrics,
)
from src.body.evaluation.reaching_diagnostics import mean_feature_autocorrelation
from src.body.models.reaching_decoders import (
    DirectGRUDecoder,
    IdentityLatentDynamics,
    LatentVelocityModel,
    LinearLatentDynamics,
    rollout_dynamics,
)
from src.body.trainers.reaching_dynamics import _loss


def test_direct_gru_and_latent_shapes_are_explicit() -> None:
    spikes = torch.randn(3, 25 + 8, 12)
    direct = DirectGRUDecoder(12, projection_dim=8, hidden_dim=10, future_steps=8)
    direct_velocity = direct(spikes[:, :25], current_index=24)
    assert direct_velocity.shape == (3, 9, 2)

    latent = LatentVelocityModel(
        12,
        projection_dim=8,
        hidden_dim=10,
        latent_dim=4,
        dynamics=LinearLatentDynamics(4),
    )
    output = latent(spikes, current_index=24, rollout_steps=8)
    assert output["latent_sequence"].shape == (3, 33, 4)
    assert output["current_velocity"].shape == (3, 2)
    assert output["future_latent"].shape == (3, 8, 4)
    assert output["target_future_latent"].shape == (3, 8, 4)
    assert output["future_velocity"].shape == (3, 8, 2)


def test_identity_rollout_is_exact_persistence() -> None:
    initial = torch.randn(5, 4)
    rollout = rollout_dynamics(IdentityLatentDynamics(), initial, 6)
    torch.testing.assert_close(rollout, initial[:, None].expand(-1, 6, -1))


def test_regression_and_timeline_aggregation() -> None:
    truth = np.column_stack((np.arange(10.0), -np.arange(10.0)))
    metrics = regression_metrics(truth, truth.copy())
    assert metrics["mean_r2"] == 1.0
    assert metrics["rmse_mm_s"] == 0.0
    future = persistence_future(truth, (1, 2))
    assert set(future) == {1, 2}

    index = np.asarray([1, 1, 2])
    repeated_truth = np.asarray([[2.0, 4.0], [2.0, 4.0], [3.0, 6.0]])
    prediction = np.asarray([[1.0, 3.0], [3.0, 5.0], [3.0, 6.0]])
    unique, merged_truth, merged_prediction = merge_duplicate_predictions(
        index, repeated_truth, prediction
    )
    np.testing.assert_array_equal(unique, [1, 2])
    np.testing.assert_allclose(merged_truth, [[2.0, 4.0], [3.0, 6.0]])
    np.testing.assert_allclose(merged_prediction, merged_truth)


def test_future_latent_target_uses_stop_gradient() -> None:
    current = torch.randn(2, 2, requires_grad=True)
    predicted_latent = torch.randn(2, 3, 4, requires_grad=True)
    target_latent = torch.randn(2, 3, 4, requires_grad=True)
    future_velocity = torch.randn(2, 3, 2, requires_grad=True)
    velocity = torch.randn(2, 4, 2)
    loss, _ = _loss(
        {
            "current_velocity": current,
            "future_latent": predicted_latent,
            "target_future_latent": target_latent,
            "future_velocity": future_velocity,
        },
        velocity,
        lambda_latent=1.0,
        lambda_future_velocity=1.0,
    )
    loss.backward()
    assert predicted_latent.grad is not None
    assert target_latent.grad is None
    assert future_velocity.grad is not None


def test_autocorrelation_preserves_time_axis() -> None:
    values = np.column_stack((np.arange(20.0), np.arange(20.0)))
    autocorrelation = mean_feature_autocorrelation(values, 4)
    assert autocorrelation.shape == (5,)
    assert autocorrelation[0] == 1.0
    assert np.all(np.isfinite(autocorrelation))
