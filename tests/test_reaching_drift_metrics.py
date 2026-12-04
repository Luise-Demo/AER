from __future__ import annotations

import numpy as np

from src.body.evaluation.reaching_drift_metrics import (
    behavior_conditioned_latent_drift,
    fit_oracle_linear_dynamics,
    latent_distribution_drift,
    latent_distribution_summary,
    rollout_oracle_linear_dynamics,
)
from src.body.evaluation.analyze_reaching_cross_session import (
    _bootstrap_mean_summary,
    _correlation_summary,
    _linear_summary,
    _paired_slope_difference,
)


def test_session_bootstrap_mean_does_not_expand_seed_pseudoreplicates() -> None:
    result = _bootstrap_mean_summary(
        [0.1, 0.2, 0.3, 0.4], bootstrap_samples=200, seed=2
    )
    assert result["n_sessions"] == 4
    assert np.isclose(result["mean"], 0.25)
    assert result["ci_low"] < result["mean"] < result["ci_high"]


def test_oracle_linear_dynamics_recovers_known_transition() -> None:
    values = [np.asarray([1.0, -2.0])]
    coefficient = np.asarray([[0.9, 0.1], [-0.2, 0.8]])
    intercept = np.asarray([0.2, -0.1])
    for _ in range(400):
        values.append(values[-1] @ coefficient.T + intercept)
    latent = np.asarray(values)
    model = fit_oracle_linear_dynamics(latent, alpha=1e-8, maximum_pairs=350)
    initial = latent[350:360]
    target = np.stack(
        [latent[351 + offset:361 + offset] for offset in range(4)], axis=1
    )
    rmse = rollout_oracle_linear_dynamics(
        model, initial, target, horizons=(1, 2, 4)
    )
    assert max(rmse.values()) < 1e-5


def test_behavior_conditioning_removes_pure_occupancy_shift() -> None:
    rng = np.random.default_rng(4)
    direction = np.repeat(np.linspace(-np.pi, np.pi, 8, endpoint=False), 200)
    velocity = np.column_stack((np.cos(direction), np.sin(direction)))
    latent = np.column_stack((np.cos(direction), np.sin(direction))) + rng.normal(
        scale=0.02, size=(len(direction), 2)
    )
    target_order = np.concatenate((np.arange(0, 800), np.arange(0, 800), np.arange(800, 1600)))
    drift = behavior_conditioned_latent_drift(
        latent,
        velocity,
        latent[target_order],
        velocity[target_order],
        direction_bins=8,
        minimum_samples=50,
    )
    assert drift["behavior_conditioned_bins_used"] >= 7
    assert float(drift["behavior_conditioned_latent_mean_drift"]) < 0.02
    unconditional = latent_distribution_drift(
        latent_distribution_summary(latent),
        latent_distribution_summary(latent[target_order]),
    )
    assert unconditional["latent_mean_drift"] > 0.1


def test_session_level_slope_and_correlation_summaries() -> None:
    x = np.arange(12, dtype=np.float64)
    y = 0.8 - 0.01 * x
    slope = _linear_summary(x, y, bootstrap_samples=100, seed=3)
    assert np.isclose(slope["slope"], -0.01)
    assert slope["regression_R2"] > 0.999
    correlation = _correlation_summary(x, -y, bootstrap_samples=100, seed=4)
    assert correlation["pearson_r"] > 0.999
    assert correlation["spearman_rho"] > 0.999


def test_paired_model_slope_difference_preserves_session_pairing() -> None:
    points = []
    for day in range(12):
        points.extend(
            [
                {
                    "session": f"s{day}",
                    "model": "left",
                    "elapsed_days": day,
                    "score": 0.8 - 0.01 * day,
                },
                {
                    "session": f"s{day}",
                    "model": "right",
                    "elapsed_days": day,
                    "score": 0.8 - 0.02 * day,
                },
            ]
        )
    result = _paired_slope_difference(
        points,
        left_model="left",
        right_model="right",
        metric="score",
        bootstrap_samples=100,
        seed=5,
    )
    assert np.isclose(result["slope_difference"], 0.01)
    assert result["ci_low"] > 0
