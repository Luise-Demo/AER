from __future__ import annotations

import numpy as np

from src.body.data.odoherty_reaching import (
    ReachingSession,
    SessionSummary,
    align_and_normalize,
    bin_spike_counts,
    build_continuous_splits,
    fit_normalization,
    select_channel_indices,
)


def _session(length: int = 1000, dt: float = 0.004) -> ReachingSession:
    times = 10.0 + np.arange(length) * dt
    position = np.column_stack((2.0 * times, -3.0 * times))
    spikes = (
        np.asarray([times[10], times[10] + 0.001, times[20]]),
        np.asarray([times[30], times[31]]),
    )
    summary = SessionSummary(
        session_name="synthetic",
        source_path="synthetic.mat",
        recording_start_s=float(times[0]),
        recording_end_s=float(times[-1]),
        recording_duration_s=float(times[-1] - times[0]),
        num_behavior_samples=length,
        behavior_sampling_rate_hz=1.0 / dt,
        num_neural_channels=2,
        num_unit_slots=1,
        num_raw_unit_events=5,
        num_unique_channel_events=5,
        duplicate_channel_timestamps_removed=0,
        events_outside_behavior_range=0,
        finger_position_columns=(1, 2),
        finger_position_scale=-10.0,
        channel_names=("M1 001", "M1 002"),
    )
    return ReachingSession(
        session_name="synthetic",
        timestamps_s=times,
        finger_position_mm=position,
        cursor_position_mm=position.copy(),
        target_position_mm=np.zeros_like(position),
        channel_names=summary.channel_names,
        spike_times_s=spikes,
        summary=summary,
    )


def test_causal_spike_window_is_closed() -> None:
    samples = np.asarray([1.000, 1.004])
    events = (np.asarray([0.972, 0.999, 1.000, 1.004, 1.005]),)
    counts = bin_spike_counts(events, samples, window_s=0.028)
    assert counts.shape == (2, 1)
    assert counts[:, 0].tolist() == [3, 3]


def test_temporal_splits_and_velocity_do_not_cross_boundaries() -> None:
    splits = build_continuous_splits(
        _session(), bin_window_ms=28.0, stride_ms=4.0, split_fractions=(0.7, 0.15, 0.15)
    )
    assert len(splits["train"].spikes) == 700
    assert len(splits["validation"].spikes) == 150
    assert len(splits["test"].spikes) == 150
    assert splits["train"].neural_times_s[-1] < splits["validation"].neural_times_s[0]
    np.testing.assert_allclose(
        splits["train"].velocity_mm_s,
        np.tile([2.0, -3.0], (len(splits["train"].velocity_mm_s), 1)),
        atol=2e-4,
    )


def test_normalization_is_fitted_on_train_only_and_lag_can_be_50_ms() -> None:
    splits = build_continuous_splits(_session(), bin_window_ms=28.0, stride_ms=4.0)
    splits["validation"].spikes[:] = 1000.0
    splits["test"].velocity_mm_s[:] = 5000.0
    stats = fit_normalization(splits["train"])
    aligned, fitted = align_and_normalize(splits, lag_ms=50.0, stride_ms=4.0)
    np.testing.assert_allclose(fitted.neural_mean, stats.neural_mean)
    np.testing.assert_allclose(fitted.velocity_mean, stats.velocity_mean)
    np.testing.assert_allclose(
        aligned["train"].behavior_times_s - aligned["train"].neural_times_s,
        0.050,
    )
    assert aligned["validation"].spikes.mean() > 100.0
    assert aligned["test"].velocity.mean() > 100.0


def test_region_selection_uses_metadata_and_explicit_registry() -> None:
    names = ("S1 002", "M1 002", "S1 001", "M1 001")
    assert select_channel_indices(names, neural_region="M1").tolist() == [1, 3]
    assert select_channel_indices(
        names,
        neural_region="M1",
        channel_registry=("M1 001", "M1 002"),
    ).tolist() == [3, 1]
    with np.testing.assert_raises(ValueError):
        select_channel_indices(
            names,
            neural_region="M1",
            channel_registry=("M1 001", "M1 003"),
        )
