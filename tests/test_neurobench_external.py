from __future__ import annotations

import numpy as np
import torch

from src.body.benchmarks.neurobench_reaching_adapter import (
    gather_windows,
    neurobench_r2,
    regression_metrics,
    resolve_reach_splits,
    split_centers,
)
from src.body.benchmarks.run_neurobench_external import _build_model


def test_published_reach_split_keeps_final_quarter_for_test() -> None:
    segments = np.column_stack((np.arange(40), np.arange(1, 41)))
    splits = resolve_reach_splits(segments)
    assert splits["train"].reach_ids == tuple(range(24))
    assert splits["validation"].reach_ids == tuple(range(24, 30))
    assert splits["test"].reach_ids == tuple(range(30, 40))
    assert not (
        set(splits["train"].reach_ids)
        & set(splits["validation"].reach_ids)
        | set(splits["train"].reach_ids)
        & set(splits["test"].reach_ids)
        | set(splits["validation"].reach_ids)
        & set(splits["test"].reach_ids)
    )


def test_history_padding_never_reads_before_split_boundary() -> None:
    neural = torch.arange(12, dtype=torch.float32)[:, None]
    centers = torch.tensor([5, 6, 8])
    windows = gather_windows(neural, centers, split_start=5, history_steps=4)
    torch.testing.assert_close(
        windows[:, :, 0],
        torch.tensor(
            [
                [0.0, 0.0, 0.0, 5.0],
                [0.0, 0.0, 5.0, 6.0],
                [5.0, 6.0, 7.0, 8.0],
            ]
        ),
    )


def test_future_centers_stop_before_split_end() -> None:
    segments = np.column_stack((np.arange(40), np.arange(1, 41)))
    split = resolve_reach_splits(segments)["train"]
    centers = split_centers(split, sample_stride=1, future_steps=5)
    assert centers[0] == split.start_index
    assert centers[-1] + 5 < split.stop_index


def test_metric_matches_neurobench_harness() -> None:
    rng = np.random.default_rng(7)
    truth = rng.normal(size=(200, 2)).astype(np.float32)
    prediction = truth + rng.normal(scale=0.3, size=truth.shape).astype(np.float32)
    ours = regression_metrics(truth, prediction)["mean_R2"]
    official = neurobench_r2(truth, prediction)
    assert abs(ours - official) < 1e-6


def test_m3_and_m6_share_encoder_and_current_decoder_architecture() -> None:
    config = {
        "neurobench": {"stride_s": 0.004},
        "models": {
            "projection_dim": 8,
            "hidden_dim": 10,
            "num_layers": 1,
            "dropout": 0.0,
            "latent_dim": 4,
            "m6_dynamics_hidden_dim": 6,
        },
    }
    m3 = _build_model(config, "M3", input_dim=12)
    m6 = _build_model(config, "M6-h0", input_dim=12)
    m3_shared = {
        name: tuple(value.shape)
        for name, value in m3.state_dict().items()
        if not name.startswith("dynamics.")
    }
    m6_shared = {
        name: tuple(value.shape)
        for name, value in m6.state_dict().items()
        if not name.startswith("dynamics.")
    }
    assert m3_shared == m6_shared
    spikes = torch.randn(3, 12, 12)
    current_only = m6(spikes, current_index=7)["current_velocity"]
    with_rollout = m6(spikes, current_index=7, rollout_steps=4)["current_velocity"]
    torch.testing.assert_close(current_only, with_rollout)
