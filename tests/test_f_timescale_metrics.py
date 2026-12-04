import numpy as np

from src.body.evaluation.f_timescale_metrics import (
    fit_displacement_scale,
    transition_metric_rows,
)


def test_transition_metrics_distinguish_ratio_of_means_from_pointwise_ratio():
    current = np.zeros((2, 2))
    teacher = np.asarray([[[1.0, 0.0]], [[10.0, 0.0]]])
    learned = np.asarray([[[0.5, 0.0]], [[1.0, 0.0]]])
    row = transition_metric_rows(current, teacher, learned, np.eye(2), [1])[0]
    assert np.isclose(row["step_ratio"], 1.5 / 11.0)
    assert np.isclose(row["pointwise_ratio_mean"], 0.3)
    assert np.isclose(row["cosine_mean"], 1.0)
    assert np.isclose(row["behavior_step_ratio"], row["step_ratio"])


def test_validation_scale_scales_cumulative_displacement_once():
    current = np.asarray([[2.0, -1.0], [0.0, 3.0]])
    learned = current + np.asarray([[1.0, 2.0], [-2.0, 1.0]])
    teacher = current + 4.0 * (learned - current)
    assert np.isclose(fit_displacement_scale(current, teacher, learned), 4.0)


def test_decoder_sensitive_metrics_use_decoder_rowspace():
    current = np.zeros((2, 3))
    teacher = np.asarray([[[1.0, 10.0, 0.0]], [[1.0, -10.0, 0.0]]])
    learned = np.asarray([[[1.0, -10.0, 0.0]], [[1.0, 10.0, 0.0]]])
    weight = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    row = transition_metric_rows(current, teacher, learned, weight, [1])[0]
    assert row["cosine_mean"] < 0.0
    assert np.isclose(row["behavior_cosine_mean"], 1.0)
