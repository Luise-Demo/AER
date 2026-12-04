"""Auditable adapter for the NeuroBench NHP motor-prediction task.

The primary arrays are materialized by the installed NeuroBench package and
then cached without normalization.  The reach split is resolved separately so
that the published 75/25 boundary is not replaced by the package's 0.8 default.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import inspect
from src.body.utils import artifact_json as json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch

from src.body.data.odoherty_reaching import (
    absolute_path,
    bin_spike_counts,
    load_session,
    write_json,
)


@dataclass(frozen=True)
class BenchmarkSplit:
    name: str
    reach_ids: tuple[int, ...]
    start_index: int
    stop_index: int

    @property
    def sample_count(self) -> int:
        return self.stop_index - self.start_index


@dataclass(frozen=True)
class CachedBenchmarkSession:
    session: str
    neural: np.ndarray
    velocity: np.ndarray
    reach_segments: np.ndarray
    splits: Mapping[str, BenchmarkSplit]
    metadata: Mapping[str, Any]


def file_hash(path: str | Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def neurobench_version() -> str:
    return importlib.metadata.version("neurobench")


def neurobench_package_details() -> dict[str, Any]:
    from neurobench.datasets.primate_reaching import PrimateReaching
    from neurobench.metrics.workload import R2

    dataset_path = Path(inspect.getsourcefile(PrimateReaching) or "").resolve()
    metric_path = Path(inspect.getsourcefile(R2) or "").resolve()
    signature = inspect.signature(PrimateReaching.__init__)
    defaults = {
        name: parameter.default
        for name, parameter in signature.parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    return {
        "version": neurobench_version(),
        "package_path": str(dataset_path.parents[1]),
        "dataset_source_path": str(dataset_path),
        "dataset_source_sha256": file_hash(dataset_path),
        "metric_source_path": str(metric_path),
        "metric_source_sha256": file_hash(metric_path),
        "PrimateReaching_defaults": defaults,
    }


def _source_fingerprint(path: Path, settings: Mapping[str, Any]) -> str:
    payload = {
        "mat_md5": file_hash(path, "md5"),
        "mat_size": path.stat().st_size,
        "neurobench_version": neurobench_version(),
        "settings": dict(settings),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def resolve_reach_splits(
    reach_segments: np.ndarray,
    *,
    train_validation_fraction: float = 0.75,
    train_fraction_within_pool: float = 0.80,
) -> dict[str, BenchmarkSplit]:
    segments = np.asarray(reach_segments, dtype=np.int64)
    if segments.ndim != 2 or segments.shape[1] != 2 or len(segments) < 4:
        raise ValueError(f"Invalid reach segments: {segments.shape}")
    if segments[0, 0] != 0 or not np.array_equal(segments[:-1, 1], segments[1:, 0]):
        raise ValueError("Reach segments must be an exhaustive contiguous partition.")
    count = len(segments)
    pool_stop = int(math.floor(float(train_validation_fraction) * count))
    train_stop = int(math.floor(float(train_fraction_within_pool) * pool_stop))
    if not (0 < train_stop < pool_stop < count):
        raise ValueError("Reach fractions produced an empty split.")
    reach_ranges = {
        "train": range(0, train_stop),
        "validation": range(train_stop, pool_stop),
        "test": range(pool_stop, count),
    }
    result: dict[str, BenchmarkSplit] = {}
    for name, reach_range in reach_ranges.items():
        ids = tuple(int(value) for value in reach_range)
        result[name] = BenchmarkSplit(
            name=name,
            reach_ids=ids,
            start_index=int(segments[ids[0], 0]),
            stop_index=int(segments[ids[-1], 1]),
        )
    if result["train"].stop_index != result["validation"].start_index:
        raise AssertionError("Train/validation samples are not contiguous.")
    if result["validation"].stop_index != result["test"].start_index:
        raise AssertionError("Validation/test samples are not contiguous.")
    return result


def split_manifest(
    session: str,
    reach_segments: np.ndarray,
    splits: Mapping[str, BenchmarkSplit],
) -> dict[str, Any]:
    count = len(reach_segments)
    package_train = int(math.floor(0.5 * count))
    package_validation = int(math.floor((count - package_train) / 2))
    package_test_start = package_train + package_validation
    return {
        "session": session,
        "split_unit": "reach",
        "number_of_reaches": count,
        "published_boundary": "initial 75% reaches train+validation; last 25% test",
        "resolved_training_policy": "first 80% of initial 75% train; remaining 20% validation",
        "rounding": "floor(0.75*N), then floor(0.8*pool)",
        "official_example_train_ratio": 0.5,
        "official_example_test_reach_start": package_test_start,
        "official_example_test_boundary_matches_primary": package_test_start
        == splits["test"].reach_ids[0],
        "splits": {
            name: {
                "reach_ids": list(split.reach_ids),
                "reach_count": len(split.reach_ids),
                "start_index": split.start_index,
                "stop_index_exclusive": split.stop_index,
                "sample_count": split.sample_count,
            }
            for name, split in splits.items()
        },
    }


def prepare_neurobench_cache(
    config: Mapping[str, Any],
    session: str,
    *,
    force: bool = False,
) -> CachedBenchmarkSession:
    from neurobench.datasets import PrimateReaching

    root = absolute_path(config["data"]["root"])
    mat_path = (root / f"{session}.mat").resolve()
    output_root = absolute_path(config["outputs"]["root"])
    cache_dir = output_root / "cache" / session
    settings = {
        "num_steps": 1,
        # This value only asks the package to build its index lists; the primary
        # split below is independently reconstructed from published reach rules.
        "train_ratio": 0.5,
        "label_series": False,
        "biological_delay": int(config["neurobench"]["biological_delay_steps"]),
        "spike_sorting": bool(config["neurobench"]["spike_sorting"]),
        "stride": float(config["neurobench"]["stride_s"]),
        "bin_width": float(config["neurobench"]["bin_width_s"]),
        "remove_segments_inactive": False,
    }
    fingerprint = _source_fingerprint(mat_path, settings)
    metadata_path = cache_dir / "metadata.json"
    neural_path = cache_dir / "neural.npy"
    velocity_path = cache_dir / "velocity.npy"
    segments_path = cache_dir / "reach_segments.npy"
    valid_cache = False
    if metadata_path.is_file() and neural_path.is_file() and velocity_path.is_file() and segments_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        valid_cache = metadata.get("fingerprint") == fingerprint
    if force or not valid_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        dataset = PrimateReaching(
            file_path=str(root),
            filename=session,
            download=False,
            **settings,
        )
        neural = dataset.samples.detach().cpu().numpy().T
        velocity = dataset.labels.detach().cpu().numpy().T
        segments = np.asarray(dataset.time_segments, dtype=np.int64)
        original_neural_shape = list(neural.shape)
        # Floating-point arange can leave one extra terminal neural bin in some
        # sessions.  NeuroBench indices are defined by labels/time_segments, so
        # that terminal bin is unreachable through the official Dataset API.
        if len(neural) >= len(velocity):
            neural = neural[: len(velocity)]
        if neural.shape[0] != velocity.shape[0] or segments[-1, 1] != len(velocity):
            raise AssertionError(
                f"NeuroBench arrays/segments disagree: {neural.shape}, {velocity.shape}, {segments[-1]}"
            )
        if neural.min() < 0 or neural.max() > np.iinfo(np.uint8).max:
            raise ValueError("NeuroBench spike counts do not fit uint8 cache.")
        np.save(neural_path, neural.astype(np.uint8, copy=False), allow_pickle=False)
        np.save(velocity_path, velocity.astype(np.float32, copy=False), allow_pickle=False)
        np.save(segments_path, segments, allow_pickle=False)
        metadata = {
            "session": session,
            "fingerprint": fingerprint,
            "mat_path": str(mat_path),
            "mat_md5": file_hash(mat_path, "md5"),
            "mat_sha256": file_hash(mat_path, "sha256"),
            "neurobench_version": neurobench_version(),
            "settings": settings,
            "original_neural_shape_before_unreachable_terminal_trim": original_neural_shape,
            "neural_shape": list(neural.shape),
            "velocity_shape": list(velocity.shape),
            "reach_count": int(len(segments)),
            "normalization": "none",
            "target_definition": "torch.gradient(cursor_pos, dim=1), native discrete-step units",
        }
        write_json(metadata_path, metadata)
        del dataset, neural, velocity, segments
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    neural = np.load(neural_path, mmap_mode="r", allow_pickle=False)
    velocity = np.load(velocity_path, mmap_mode="r", allow_pickle=False)
    segments = np.load(segments_path, allow_pickle=False)
    splits = resolve_reach_splits(
        segments,
        train_validation_fraction=float(
            config["neurobench"]["published_train_validation_fraction"]
        ),
        train_fraction_within_pool=float(
            config["neurobench"]["train_fraction_within_pool"]
        ),
    )
    manifest = split_manifest(session, segments, splits)
    write_json(output_root / f"split_manifest_{session}.json", manifest)
    return CachedBenchmarkSession(session, neural, velocity, segments, splits, metadata)


def regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != 2:
        raise ValueError(f"Expected matching [T,2] arrays, got {truth.shape}/{prediction.shape}.")
    residual = np.sum((truth - prediction) ** 2, axis=0)
    denominator = np.sum((truth - truth.mean(axis=0)) ** 2, axis=0)
    r2 = 1.0 - residual / denominator
    rmse = np.sqrt(np.mean((truth - prediction) ** 2, axis=0))
    pearson = []
    for axis in range(2):
        if np.std(truth[:, axis]) == 0 or np.std(prediction[:, axis]) == 0:
            pearson.append(float("nan"))
        else:
            pearson.append(float(np.corrcoef(truth[:, axis], prediction[:, axis])[0, 1]))
    return {
        "R2_x": float(r2[0]),
        "R2_y": float(r2[1]),
        "mean_R2": float(np.mean(r2)),
        "RMSE_x": float(rmse[0]),
        "RMSE_y": float(rmse[1]),
        "Pearson_x": pearson[0],
        "Pearson_y": pearson[1],
    }


def neurobench_r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    from neurobench.metrics.workload import R2

    metric = R2()
    labels = torch.as_tensor(np.asarray(truth), dtype=torch.float32)
    preds = torch.as_tensor(np.asarray(prediction), dtype=torch.float32)
    return float(metric(None, preds, (torch.empty((len(labels), 0)), labels)))


def run_parity_audit(
    config: Mapping[str, Any], cached: CachedBenchmarkSession
) -> dict[str, Any]:
    if cached.session != "indy_20160622_01":
        raise ValueError("The prespecified parity session is indy_20160622_01.")
    rng = np.random.default_rng(20260903)
    sample_indices = np.sort(rng.choice(len(cached.neural), size=100, replace=False))
    channel_indices = np.sort(rng.choice(cached.neural.shape[1], size=20, replace=False))
    session = load_session(
        cached.metadata["mat_path"],
        neural_source="threshold_crossings",
        neural_region="all",
    )
    if len(session.timestamps_s) != len(cached.neural):
        raise AssertionError("Project and NeuroBench timeline lengths differ.")
    selected_streams = [session.spike_times_s[int(index)] for index in channel_indices]
    project_neural = bin_spike_counts(
        selected_streams,
        session.timestamps_s[sample_indices],
        window_s=float(config["neurobench"]["bin_width_s"]),
    )
    official_neural = np.asarray(
        cached.neural[np.ix_(sample_indices, channel_indices)], dtype=np.int32
    )
    neural_diff = np.abs(project_neural.astype(np.float64) - official_neural)

    project_velocity = np.gradient(
        session.finger_position_mm,
        session.timestamps_s,
        axis=0,
        edge_order=2,
    )[sample_indices]
    official_velocity = np.asarray(cached.velocity[sample_indices], dtype=np.float64)
    velocity_corr = [
        float(np.corrcoef(project_velocity[:, axis], official_velocity[:, axis])[0, 1])
        for axis in range(2)
    ]
    velocity_scales = [
        float(
            np.dot(project_velocity[:, axis], official_velocity[:, axis])
            / np.dot(project_velocity[:, axis], project_velocity[:, axis])
        )
        for axis in range(2)
    ]
    project_scaled = project_velocity * np.asarray(velocity_scales)[None, :]

    target_diff = np.diff(
        session.target_position_mm,
        axis=0,
        append=session.target_position_mm[-1:].copy(),
    )
    changes = np.nonzero(np.sum(np.abs(target_diff), axis=1))[0]
    boundaries = np.concatenate(([0], changes, [len(session.target_position_mm)]))
    project_segments = np.column_stack((boundaries[:-1], boundaries[1:])).astype(np.int64)
    segmentation_exact = np.array_equal(project_segments, cached.reach_segments)

    truth = official_velocity
    prediction = truth + rng.normal(scale=np.std(truth, axis=0) * 0.2, size=truth.shape)
    ours = regression_metrics(truth, prediction)["mean_R2"]
    harness = neurobench_r2(truth, prediction)
    manifest_path = absolute_path(config["outputs"]["root"]) / f"split_manifest_{cached.session}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = {
        "session": cached.session,
        "random_seed": 20260903,
        "neural_check_timestamps": 100,
        "neural_check_channels": 20,
        "neural_max_abs_difference": float(neural_diff.max()),
        "neural_mean_abs_difference": float(neural_diff.mean()),
        "neural_fraction_exact_match": float(np.mean(neural_diff == 0)),
        "preprocessing_parity": bool(np.all(neural_diff == 0)),
        "preprocessing_parity_interpretation": (
            "exact" if np.all(neural_diff == 0) else
            "different event aggregation/inclusion details; primary uses NeuroBench arrays"
        ),
        "velocity_target_max_abs_diff_native_units": float(
            np.max(np.abs(project_velocity - official_velocity))
        ),
        "velocity_target_corr_x": velocity_corr[0],
        "velocity_target_corr_y": velocity_corr[1],
        "velocity_best_linear_scale_x": velocity_scales[0],
        "velocity_best_linear_scale_y": velocity_scales[1],
        "velocity_scaled_max_abs_diff": float(np.max(np.abs(project_scaled - official_velocity))),
        "velocity_target_parity": bool(np.array_equal(project_velocity, official_velocity)),
        "reach_segmentation_exact": bool(segmentation_exact),
        "reach_segments_neurobench": int(len(cached.reach_segments)),
        "reach_segments_project_reconstruction": int(len(project_segments)),
        "official_example_test_boundary_matches_primary": bool(
            manifest["official_example_test_boundary_matches_primary"]
        ),
        "metric_our_R2": ours,
        "metric_neurobench_R2": harness,
        "metric_abs_difference": abs(ours - harness),
        "metric_parity": abs(ours - harness) < 1e-6,
        "primary_representation": "NeuroBench-defined cached arrays",
    }
    return result


def gather_windows(
    neural: torch.Tensor,
    centers: torch.Tensor,
    *,
    split_start: int,
    history_steps: int,
    future_steps: int = 0,
) -> torch.Tensor:
    offsets = torch.arange(
        -int(history_steps) + 1,
        int(future_steps) + 1,
        device=centers.device,
        dtype=torch.long,
    )
    indices = centers[:, None] + offsets[None, :]
    valid = indices >= int(split_start)
    clipped = indices.clamp_min(int(split_start))
    windows = neural[clipped]
    return windows * valid[..., None].to(windows.dtype)


def split_centers(
    split: BenchmarkSplit,
    *,
    sample_stride: int,
    future_steps: int = 0,
) -> np.ndarray:
    stop = split.stop_index - int(future_steps)
    if stop <= split.start_index:
        raise ValueError(f"No valid centers in {split.name}.")
    return np.arange(split.start_index, stop, int(sample_stride), dtype=np.int64)


def independent_raw_audit(path: str | Path) -> dict[str, Any]:
    """Small raw-MAT audit used by the protocol report without loading spikes."""

    with h5py.File(path, "r") as handle:
        return {
            "keys": sorted(handle.keys()),
            "behavior_samples": int(np.asarray(handle["t"]).size),
            "channel_count": int(np.asarray(handle["spikes"]).shape[1]),
            "unit_slots": int(np.asarray(handle["spikes"]).shape[0]),
        }
