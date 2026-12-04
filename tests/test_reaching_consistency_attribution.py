from __future__ import annotations

import numpy as np

from src.body.evaluation.evaluate_m6_transition_attribution import (
    paired_block_bootstrap_r2_gain,
)
from src.body.trainers.run_direct_gru_span_control import _condition_names


def test_paired_block_bootstrap_detects_known_positive_gain() -> None:
    time = np.linspace(0.0, 20.0, 2000)
    truth = np.column_stack((np.sin(time), np.cos(time)))
    identity = np.zeros_like(truth)
    learned = truth + 0.05 * np.column_stack((np.cos(time), np.sin(time)))
    result = paired_block_bootstrap_r2_gain(
        truth,
        identity,
        learned,
        block_steps=200,
        bootstrap_samples=300,
        seed=7,
    )
    assert result["complete_blocks"] == 10
    assert result["tail_samples_excluded_from_interval_only"] == 0
    assert result["ci_low"] > 0.9


def test_span_control_condition_selection_is_explicit() -> None:
    config = {
        "consistency_control": {
            "conditions": {
                "short_span_loss": {"loss_stop_step": 32},
                "long_span_loss": {"loss_stop_step": 96},
            }
        }
    }
    assert _condition_names(config, "all") == [
        "short_span_loss",
        "long_span_loss",
    ]
    assert _condition_names(config, "short_span_loss") == ["short_span_loss"]
