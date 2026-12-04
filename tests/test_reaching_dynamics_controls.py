from __future__ import annotations

import numpy as np
import torch

from src.body.evaluation.reaching_dynamics_controls import (
    latent_extrapolation_rollouts,
    select_local_linear_window,
)


def test_constant_velocity_and_local_linear_are_exact_on_linear_latent() -> None:
    time = torch.arange(12, dtype=torch.float32)
    latent = torch.stack((2.0 * time + 1.0, -3.0 * time + 4.0), dim=-1)[None]
    values = latent_extrapolation_rollouts(
        latent,
        current_index=7,
        rollout_steps=4,
        local_linear_windows=(5, 7),
    )
    truth = latent[:, 8:12]
    assert values["identity"].shape == (1, 4, 2)
    torch.testing.assert_close(values["constant_velocity"], truth)
    torch.testing.assert_close(values["local_linear_w5"], truth, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(values["local_linear_w7"], truth, atol=1e-5, rtol=1e-5)


def test_local_linear_window_selection_uses_requested_validation_horizons() -> None:
    metrics = {
        "future_velocity": {
            "local_linear_w5": {
                "32": {"mean_r2": 0.8},
                "64": {"mean_r2": 0.2},
            },
            "local_linear_w10": {
                "32": {"mean_r2": 0.6},
                "64": {"mean_r2": 0.5},
            },
        }
    }
    selected = select_local_linear_window(
        metrics, candidates=(5, 10), selection_horizons=(32, 64)
    )
    assert selected == 10
    assert np.isclose(np.mean([0.6, 0.5]), 0.55)
