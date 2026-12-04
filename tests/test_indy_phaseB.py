from __future__ import annotations

import numpy as np

from src.body.evaluation.evaluate_indy_phaseB import select_smoke_sessions
from src.body.evaluation.reaching_drift_metrics import (
    behavior_conditioned_latent_drift,
    observation_drift,
    operator_drift,
)


def test_smoke_selection_uses_elapsed_day_quantiles_only() -> None:
    rows = [
        {
            "session_id": f"indy_s{index}",
            "usable": True,
            "abs_days_from_source": index,
        }
        for index in range(10)
    ]
    selected = select_smoke_sessions(rows, "indy_s0", 3)
    days = [
        next(row["abs_days_from_source"] for row in rows if row["session_id"] == session)
        for session in selected
    ]
    assert days[0] <= 2
    assert 4 <= days[1] <= 6
    assert days[2] == 9


def test_observation_drift_uses_mean_absolute_log_scale_and_normalized_covariance() -> None:
    source = {
        "normalized_mean": [0.0, 0.0],
        "normalized_std": [1.0, 2.0],
        "normalized_covariance": [[1.0, 0.0], [0.0, 2.0]],
        "population_count_per_bin": 4.0,
        "population_count_std_per_bin": 1.5,
    }
    target = {
        "normalized_mean": np.asarray([1.0, -3.0]),
        "normalized_std": np.asarray([2.0, 1.0]),
        "normalized_covariance": np.asarray([[2.0, 0.0], [0.0, 1.0]]),
        "population_count_per_bin": 5.0,
        "population_count_std_per_bin": 2.0,
    }
    result = observation_drift(source, target)
    assert np.isclose(result["input_mean_drift"], 2.0)
    assert np.isclose(result["input_scale_drift"], np.log(2.0))
    assert np.isclose(result["population_rate_shift"], 1.0)
    assert result["input_cov_drift"] > 0


def test_direction_speed_conditioning_uses_fixed_24_cell_grid() -> None:
    rng = np.random.default_rng(3)
    directions = np.repeat(np.linspace(-np.pi, np.pi, 8, endpoint=False), 300)
    speeds = np.tile(np.repeat([0.5, 1.5, 3.0], 100), 8)
    velocity = speeds[:, None] * np.column_stack(
        (np.cos(directions), np.sin(directions))
    )
    latent = np.column_stack((np.cos(directions), np.sin(directions), speeds))
    latent = latent + rng.normal(scale=0.001, size=latent.shape)
    result = behavior_conditioned_latent_drift(
        latent,
        velocity,
        latent.copy(),
        velocity.copy(),
        direction_bins=8,
        speed_edges=(1.0, 2.0),
        minimum_samples=90,
        minimum_valid_bins=12,
        source_scale=np.ones(3),
    )
    assert result["behavior_conditioned_total_bins"] == 24
    assert result["behavior_conditioned_bins_used"] >= 21
    assert result["behavior_conditioned_reliable"]
    assert result["behavior_conditioned_latent_mean_drift"] < 1e-10


def test_operator_drift_is_source_norm_normalized() -> None:
    source = {"coefficient": np.eye(2)}
    target = {"coefficient": 2.0 * np.eye(2)}
    assert np.isclose(operator_drift(source, target), 1.0)
