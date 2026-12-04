"""Leakage-safe preprocessing for the O'Doherty/Sabes reaching dataset.

The original MATLAB v7.3 files store one cell per sorted/hash unit.  The
default feature here discards unit identity: all unit event streams on an
electrode are merged into one channel-level threshold-crossing stream.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from src.body.utils import artifact_json as json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CACHE_SCHEMA_VERSION = 1
SplitName = Literal["train", "validation", "test"]
NeuralRegion = Literal["all", "M1", "S1"]


def absolute_path(value: str | Path) -> Path:
    from src.body.utils.local_artifacts import relocate
    path = Path(relocate(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    resolved = absolute_path(path).resolve()
    from src.body.utils.local_artifacts import relocate
    config = relocate(yaml.safe_load(resolved.read_text(encoding="utf-8")))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {resolved}.")
    parent = config.pop("extends", None)
    if parent is not None:
        base, _ = load_config(parent)
        config = _deep_merge(base, config)
    return config, resolved


def _deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


@dataclass(frozen=True)
class SessionSummary:
    session_name: str
    source_path: str
    recording_start_s: float
    recording_end_s: float
    recording_duration_s: float
    num_behavior_samples: int
    behavior_sampling_rate_hz: float
    num_neural_channels: int
    num_unit_slots: int
    num_raw_unit_events: int
    num_unique_channel_events: int
    duplicate_channel_timestamps_removed: int
    events_outside_behavior_range: int
    finger_position_columns: tuple[int, int]
    finger_position_scale: float
    channel_names: tuple[str, ...]


@dataclass(frozen=True)
class ReachingSession:
    """One raw continuous session; arrays use time-major layout."""

    session_name: str
    timestamps_s: np.ndarray  # [N]
    finger_position_mm: np.ndarray  # [N, 2]
    cursor_position_mm: np.ndarray  # [N, 2]
    target_position_mm: np.ndarray  # [N, 2]
    channel_names: tuple[str, ...]
    spike_times_s: tuple[np.ndarray, ...]  # C arrays
    summary: SessionSummary


@dataclass(frozen=True)
class ContinuousSplit:
    """One isolated temporal split before lag alignment/normalization."""

    name: SplitName
    neural_times_s: np.ndarray  # [T]
    spikes: np.ndarray  # [T, C]
    position_mm: np.ndarray  # [T, 2]
    velocity_mm_s: np.ndarray  # [T, 2]


@dataclass(frozen=True)
class NormalizationStats:
    neural_mean: np.ndarray  # [C]
    neural_std: np.ndarray  # [C]
    velocity_mean: np.ndarray  # [2]
    velocity_std: np.ndarray  # [2]
    position_mean: np.ndarray  # [2]
    position_std: np.ndarray  # [2]

    def to_json(self) -> dict[str, list[float]]:
        return {
            key: np.asarray(value).astype(float).tolist()
            for key, value in self.__dict__.items()
        }


@dataclass(frozen=True)
class AlignedSplit:
    """Causal pairs where neural time t predicts behavior time t + lag."""

    name: SplitName
    neural_times_s: np.ndarray  # [T]
    behavior_times_s: np.ndarray  # [T]
    spikes: np.ndarray  # normalized [T, C]
    velocity: np.ndarray  # normalized [T, 2]
    velocity_mm_s: np.ndarray  # physical units [T, 2]
    position_mm: np.ndarray  # physical units [T, 2]


def _matlab_string(handle: h5py.File, reference: h5py.Reference) -> str:
    values = np.asarray(handle[reference]).reshape(-1)
    return "".join(chr(int(value)) for value in values if int(value) != 0)


def _read_time_major(handle: h5py.File, key: str, dimensions: int) -> np.ndarray:
    value = np.asarray(handle[key], dtype=np.float64).T
    if value.ndim != 2 or value.shape[1] < dimensions:
        raise ValueError(f"Unexpected {key} shape in MATLAB file: {value.shape}")
    return value[:, :dimensions]


def channel_region(channel_name: str) -> str:
    """Return the cortical-array label encoded in a MATLAB channel name."""

    fields = str(channel_name).strip().split()
    if len(fields) < 2 or fields[0].upper() not in {"M1", "S1"}:
        raise ValueError(f"Unrecognized reaching channel metadata: {channel_name!r}")
    return fields[0].upper()


def select_channel_indices(
    channel_names: Sequence[str],
    *,
    neural_region: str = "all",
    channel_registry: Sequence[str] | None = None,
) -> np.ndarray:
    """Resolve a metadata-driven channel selection in an explicit output order.

    ``channel_registry`` is the cross-session contract: every requested channel
    must exist exactly once. Missing channels are an error rather than being
    silently zero-filled.
    """

    region = str(neural_region).strip()
    region = "all" if region.lower() == "all" else region.upper()
    if region not in {"all", "M1", "S1"}:
        raise ValueError("neural_region must be one of: all, M1, S1")
    names = tuple(str(value) for value in channel_names)
    if len(set(names)) != len(names):
        raise ValueError("Channel metadata contains duplicate names.")
    allowed = {
        name: index
        for index, name in enumerate(names)
        if region == "all" or channel_region(name) == region
    }
    if channel_registry is None:
        selected = list(allowed.values())
    else:
        requested = tuple(str(value) for value in channel_registry)
        if len(set(requested)) != len(requested):
            raise ValueError("channel_registry contains duplicate names.")
        missing = [name for name in requested if name not in allowed]
        if missing:
            raise ValueError(
                f"Requested channels are absent from {region}: {missing[:8]}"
                + (" ..." if len(missing) > 8 else "")
            )
        selected = [allowed[name] for name in requested]
    if not selected:
        raise ValueError(f"No channels found for neural_region={region!r}.")
    return np.asarray(selected, dtype=np.int64)


def _merge_channel_events(
    handle: h5py.File,
    spike_references: np.ndarray,
    channel_index: int,
    mode: Literal["threshold_crossings", "hash_unit"],
) -> tuple[np.ndarray, int, int]:
    unit_indices = range(spike_references.shape[0]) if mode == "threshold_crossings" else (0,)
    streams = [
        np.asarray(handle[spike_references[unit, channel_index]], dtype=np.float64).reshape(-1)
        for unit in unit_indices
    ]
    raw_count = sum(len(stream) for stream in streams)
    merged = np.concatenate(streams) if streams else np.empty(0, dtype=np.float64)
    if merged.size:
        merged = np.unique(merged)
    return merged, raw_count, raw_count - len(merged)


def load_session(
    path: str | Path,
    *,
    neural_source: Literal["threshold_crossings", "hash_unit"] = "threshold_crossings",
    neural_region: str = "all",
    channel_registry: Sequence[str] | None = None,
) -> ReachingSession:
    """Load kinematics and channel-level spike timestamps without waveforms."""

    resolved = absolute_path(path).resolve()
    with h5py.File(resolved, "r") as handle:
        required = {"chan_names", "cursor_pos", "finger_pos", "spikes", "t", "target_pos"}
        missing = sorted(required.difference(handle.keys()))
        if missing:
            raise ValueError(f"Missing variables in {resolved}: {missing}")
        timestamps = np.asarray(handle["t"], dtype=np.float64).reshape(-1)
        if timestamps.ndim != 1 or len(timestamps) < 3 or not np.all(np.diff(timestamps) > 0):
            raise ValueError(f"Behavior timestamps are not strictly increasing in {resolved}.")

        finger_raw = np.asarray(handle["finger_pos"], dtype=np.float64).T
        if finger_raw.ndim != 2 or finger_raw.shape[1] < 3:
            raise ValueError(f"Unexpected finger_pos shape: {finger_raw.shape}")
        # Dataset convention is (z, -x, -y) in cm. This maps to cursor-aligned mm.
        finger_xy = -10.0 * finger_raw[:, 1:3]
        cursor = _read_time_major(handle, "cursor_pos", 2)
        target = _read_time_major(handle, "target_pos", 2)
        if not (len(timestamps) == len(finger_xy) == len(cursor) == len(target)):
            raise ValueError("Behavior variables have inconsistent sample counts.")

        channel_references = np.asarray(handle["chan_names"])
        all_channel_names = tuple(
            _matlab_string(handle, channel_references.reshape(-1)[index])
            for index in range(channel_references.size)
        )
        spike_references = np.asarray(handle["spikes"])
        if spike_references.ndim != 2 or spike_references.shape[1] != len(all_channel_names):
            raise ValueError(
                f"Spike/channel mismatch: spikes={spike_references.shape}, "
                f"channels={len(all_channel_names)}"
            )
        channel_indices = select_channel_indices(
            all_channel_names,
            neural_region=neural_region,
            channel_registry=channel_registry,
        )
        channel_names = tuple(all_channel_names[int(index)] for index in channel_indices)
        streams: list[np.ndarray] = []
        raw_events = duplicate_events = outside_events = 0
        for channel_index in channel_indices:
            stream, raw_count, duplicates = _merge_channel_events(
                handle, spike_references, int(channel_index), neural_source
            )
            raw_events += raw_count
            duplicate_events += duplicates
            outside_events += int(np.count_nonzero((stream < timestamps[0]) | (stream > timestamps[-1])))
            streams.append(stream)

    dt = np.diff(timestamps)
    finite_arrays = (timestamps, finger_xy, cursor, target)
    if any(not np.isfinite(value).all() for value in finite_arrays):
        raise ValueError(f"Non-finite behavior values in {resolved}.")
    summary = SessionSummary(
        session_name=resolved.stem,
        source_path=str(resolved),
        recording_start_s=float(timestamps[0]),
        recording_end_s=float(timestamps[-1]),
        recording_duration_s=float(timestamps[-1] - timestamps[0]),
        num_behavior_samples=int(len(timestamps)),
        behavior_sampling_rate_hz=float(1.0 / np.median(dt)),
        num_neural_channels=len(channel_names),
        num_unit_slots=int(spike_references.shape[0]),
        num_raw_unit_events=int(raw_events),
        num_unique_channel_events=int(sum(len(value) for value in streams)),
        duplicate_channel_timestamps_removed=int(duplicate_events),
        events_outside_behavior_range=int(outside_events),
        finger_position_columns=(1, 2),
        finger_position_scale=-10.0,
        channel_names=channel_names,
    )
    return ReachingSession(
        session_name=resolved.stem,
        timestamps_s=timestamps,
        finger_position_mm=finger_xy,
        cursor_position_mm=cursor,
        target_position_mm=target,
        channel_names=channel_names,
        spike_times_s=tuple(streams),
        summary=summary,
    )


def regular_time_grid(timestamps_s: np.ndarray, stride_s: float) -> np.ndarray:
    if stride_s <= 0:
        raise ValueError("stride_s must be positive.")
    count = int(np.floor((timestamps_s[-1] - timestamps_s[0]) / stride_s + 1e-8)) + 1
    grid = timestamps_s[0] + np.arange(count, dtype=np.float64) * stride_s
    if grid[-1] > timestamps_s[-1] + 1e-9:
        raise AssertionError("Regular time grid extends beyond recorded behavior.")
    return grid


def bin_spike_counts(
    spike_times_s: Sequence[np.ndarray],
    sample_times_s: np.ndarray,
    *,
    window_s: float,
) -> np.ndarray:
    """Count events in the causal closed interval ``[t-window, t]``."""

    if window_s <= 0:
        raise ValueError("window_s must be positive.")
    counts = np.empty((len(sample_times_s), len(spike_times_s)), dtype=np.int32)
    starts = sample_times_s - float(window_s)
    for channel_index, events in enumerate(spike_times_s):
        left = np.searchsorted(events, starts, side="left")
        right = np.searchsorted(events, sample_times_s, side="right")
        counts[:, channel_index] = right - left
    if np.any(counts < 0):
        raise AssertionError("Spike binning produced negative counts.")
    return counts


def _causal_moving_average(values: np.ndarray, steps: int) -> np.ndarray:
    if steps <= 1:
        return values.copy()
    prefix = np.concatenate(
        (np.zeros((1, values.shape[1]), dtype=np.float64), np.cumsum(values, axis=0)),
        axis=0,
    )
    indices = np.arange(len(values))
    starts = np.maximum(0, indices - int(steps) + 1)
    totals = prefix[indices + 1] - prefix[starts]
    return totals / (indices - starts + 1)[:, None]


def split_bounds(length: int, fractions: Sequence[float]) -> dict[SplitName, tuple[int, int]]:
    if len(fractions) != 3 or not np.isclose(sum(fractions), 1.0):
        raise ValueError("split_fractions must contain three values summing to one.")
    train_end = int(np.floor(length * float(fractions[0])))
    validation_end = train_end + int(np.floor(length * float(fractions[1])))
    if train_end < 3 or validation_end - train_end < 3 or length - validation_end < 3:
        raise ValueError("Each temporal split needs at least three samples.")
    return {
        "train": (0, train_end),
        "validation": (train_end, validation_end),
        "test": (validation_end, length),
    }


def build_continuous_splits(
    session: ReachingSession,
    *,
    bin_window_ms: float = 28.0,
    stride_ms: float = 4.0,
    split_fractions: Sequence[float] = (0.70, 0.15, 0.15),
    velocity_smoothing_ms: float = 0.0,
) -> dict[SplitName, ContinuousSplit]:
    """Bin spikes, resample behavior, then derive velocity inside each split."""

    stride_s = float(stride_ms) / 1000.0
    grid = regular_time_grid(session.timestamps_s, stride_s)
    spikes = bin_spike_counts(
        session.spike_times_s, grid, window_s=float(bin_window_ms) / 1000.0
    )
    position = np.column_stack(
        [np.interp(grid, session.timestamps_s, session.finger_position_mm[:, axis]) for axis in range(2)]
    )
    bounds = split_bounds(len(grid), split_fractions)
    smoothing_steps = int(round(float(velocity_smoothing_ms) / float(stride_ms)))
    output: dict[SplitName, ContinuousSplit] = {}
    for name, (start, stop) in bounds.items():
        times_part = grid[start:stop].copy()
        position_part = position[start:stop].copy()
        # Computing gradients after splitting prevents cross-boundary label leakage.
        velocity = np.gradient(position_part, times_part, axis=0, edge_order=2)
        velocity = _causal_moving_average(velocity, smoothing_steps)
        output[name] = ContinuousSplit(
            name=name,
            neural_times_s=times_part,
            spikes=spikes[start:stop].astype(np.float32),
            position_mm=position_part.astype(np.float32),
            velocity_mm_s=velocity.astype(np.float32),
        )
    validate_split_isolation(output)
    return output


def validate_split_isolation(splits: Mapping[SplitName, ContinuousSplit]) -> None:
    ordered = [splits[name] for name in ("train", "validation", "test")]
    for split in ordered:
        lengths = {
            len(split.neural_times_s), len(split.spikes), len(split.position_mm), len(split.velocity_mm_s)
        }
        if len(lengths) != 1:
            raise ValueError(f"Inconsistent arrays in {split.name} split: {lengths}")
        if not np.isfinite(split.spikes).all() or not np.isfinite(split.velocity_mm_s).all():
            raise ValueError(f"Non-finite values in {split.name} split.")
    for left, right in zip(ordered[:-1], ordered[1:]):
        if not left.neural_times_s[-1] < right.neural_times_s[0]:
            raise ValueError(f"Temporal split overlap between {left.name} and {right.name}.")


def _safe_std(values: np.ndarray) -> np.ndarray:
    scale = np.asarray(values, dtype=np.float64).std(axis=0)
    return np.where(scale < 1e-8, 1.0, scale)


def fit_normalization(train: ContinuousSplit) -> NormalizationStats:
    return NormalizationStats(
        neural_mean=np.asarray(train.spikes, dtype=np.float64).mean(axis=0),
        neural_std=_safe_std(train.spikes),
        velocity_mean=np.asarray(train.velocity_mm_s, dtype=np.float64).mean(axis=0),
        velocity_std=_safe_std(train.velocity_mm_s),
        position_mean=np.asarray(train.position_mm, dtype=np.float64).mean(axis=0),
        position_std=_safe_std(train.position_mm),
    )


def align_and_normalize(
    splits: Mapping[SplitName, ContinuousSplit],
    *,
    lag_ms: float,
    stride_ms: float,
    stats: NormalizationStats | None = None,
) -> tuple[dict[SplitName, AlignedSplit], NormalizationStats]:
    del stride_ms  # Kept in the API because it is part of the recorded preprocessing contract.
    lag_s = float(lag_ms) / 1000.0
    if lag_s < 0:
        raise ValueError("Only non-negative causal behavior lags are supported.")
    fitted = fit_normalization(splits["train"]) if stats is None else stats
    output: dict[SplitName, AlignedSplit] = {}
    for name in ("train", "validation", "test"):
        split = splits[name]
        behavior_times = split.neural_times_s + lag_s
        valid = behavior_times <= split.neural_times_s[-1] + 1e-10
        neural_stop = int(np.count_nonzero(valid))
        if neural_stop < 3:
            raise ValueError(f"Lag leaves too few samples in {name} split.")
        spikes = split.spikes[:neural_stop]
        behavior_times = behavior_times[:neural_stop]
        velocity_physical = np.column_stack(
            [
                np.interp(behavior_times, split.neural_times_s, split.velocity_mm_s[:, axis])
                for axis in range(2)
            ]
        ).astype(np.float32)
        position = np.column_stack(
            [
                np.interp(behavior_times, split.neural_times_s, split.position_mm[:, axis])
                for axis in range(2)
            ]
        ).astype(np.float32)
        if len(spikes) != len(velocity_physical):
            raise AssertionError("Lag alignment produced inconsistent lengths.")
        output[name] = AlignedSplit(
            name=name,
            neural_times_s=split.neural_times_s[:neural_stop].copy(),
            behavior_times_s=behavior_times,
            spikes=((spikes - fitted.neural_mean) / fitted.neural_std).astype(np.float32),
            velocity=((velocity_physical - fitted.velocity_mean) / fitted.velocity_std).astype(np.float32),
            velocity_mm_s=velocity_physical.copy(),
            position_mm=position.copy(),
        )
        actual = output[name].behavior_times_s - output[name].neural_times_s
        if not np.allclose(actual, lag_s, atol=1e-8):
            raise AssertionError(f"Incorrect lag alignment in {name} split.")
    return output, fitted


def preprocessing_fingerprint(config: Mapping[str, Any], session_path: Path) -> str:
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "session": str(session_path.resolve()),
        "size": session_path.stat().st_size,
        "mtime_ns": session_path.stat().st_mtime_ns,
        "data": config["data"],
        "preprocessing": config["preprocessing"],
        "split": config["split"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def summary_dict(session: ReachingSession, splits: Mapping[SplitName, ContinuousSplit]) -> dict[str, Any]:
    result = asdict(session.summary)
    result["channel_names"] = list(session.channel_names)
    result["position_range_mm"] = {
        "min": np.min(session.finger_position_mm, axis=0).astype(float).tolist(),
        "max": np.max(session.finger_position_mm, axis=0).astype(float).tolist(),
    }
    result["cursor_finger_rmse_mm"] = np.sqrt(
        np.mean((session.cursor_position_mm - session.finger_position_mm) ** 2, axis=0)
    ).astype(float).tolist()
    result["splits"] = {}
    for name, split in splits.items():
        result["splits"][name] = {
            "samples": len(split.spikes),
            "duration_s": float(split.neural_times_s[-1] - split.neural_times_s[0]),
            "start_s": float(split.neural_times_s[0]),
            "end_s": float(split.neural_times_s[-1]),
            "velocity_range_mm_s": {
                "min": np.min(split.velocity_mm_s, axis=0).astype(float).tolist(),
                "max": np.max(split.velocity_mm_s, axis=0).astype(float).tolist(),
            },
            "spike_count_range": [float(np.min(split.spikes)), float(np.max(split.spikes))],
            "missing_values": int(
                np.isnan(split.spikes).sum()
                + np.isnan(split.position_mm).sum()
                + np.isnan(split.velocity_mm_s).sum()
            ),
            "non_finite_values": int(
                (~np.isfinite(split.spikes)).sum()
                + (~np.isfinite(split.position_mm)).sum()
                + (~np.isfinite(split.velocity_mm_s)).sum()
            ),
        }
    return result


def session_path_from_config(
    config: Mapping[str, Any], session_override: str | None = None
) -> Path:
    root = absolute_path(config["data"]["root"])
    session = Path(session_override or str(config["data"]["session"]))
    if session.suffix != ".mat":
        session = session.with_suffix(".mat")
    return session if session.is_absolute() else root / session


def prepare_splits(
    config: Mapping[str, Any],
    *,
    session_override: str | None = None,
    use_cache: bool = True,
) -> tuple[dict[SplitName, ContinuousSplit], dict[str, Any]]:
    """Prepare continuous splits and reuse a compressed, config-keyed cache."""

    session_path = session_path_from_config(config, session_override).resolve()
    fingerprint = preprocessing_fingerprint(config, session_path)
    cache_root = absolute_path(
        config["data"].get("cache_root", "data/cache/odoherty_reaching_v1")
    )
    cache_path = cache_root / f"{session_path.stem}_{fingerprint[:16]}.npz"
    if use_cache and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            metadata = json.loads(str(cached["metadata_json"].item()))
            if metadata["fingerprint"] != fingerprint:
                raise ValueError(f"Cache fingerprint mismatch in {cache_path}.")
            splits: dict[SplitName, ContinuousSplit] = {}
            for name in ("train", "validation", "test"):
                splits[name] = ContinuousSplit(
                    name=name,
                    neural_times_s=cached[f"{name}_times"].astype(np.float64),
                    spikes=cached[f"{name}_spikes"].astype(np.float32),
                    position_mm=cached[f"{name}_position"].astype(np.float32),
                    velocity_mm_s=cached[f"{name}_velocity"].astype(np.float32),
                )
        validate_split_isolation(splits)
        metadata["cache_path"] = str(cache_path)
        metadata["cache_hit"] = True
        return splits, metadata

    session = load_session(
        session_path,
        neural_source=str(config["data"].get("neural_source", "threshold_crossings")),
        neural_region=str(config["data"].get("neural_region", "all")),
        channel_registry=config["data"].get("channel_registry"),
    )
    preprocessing = config["preprocessing"]
    splits = build_continuous_splits(
        session,
        bin_window_ms=float(preprocessing["bin_window_ms"]),
        stride_ms=float(preprocessing["stride_ms"]),
        split_fractions=tuple(float(value) for value in config["split"]["fractions"]),
        velocity_smoothing_ms=float(preprocessing.get("velocity_smoothing_ms", 0.0)),
    )
    metadata = summary_dict(session, splits)
    metadata.update(
        {
            "fingerprint": fingerprint,
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "cache_path": str(cache_path),
            "cache_hit": False,
        }
    )
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
        }
        for name, split in splits.items():
            maximum = float(np.max(split.spikes))
            spike_dtype = np.uint8 if maximum <= np.iinfo(np.uint8).max else np.uint16
            arrays.update(
                {
                    f"{name}_times": split.neural_times_s,
                    f"{name}_spikes": split.spikes.astype(spike_dtype),
                    f"{name}_position": split.position_mm,
                    f"{name}_velocity": split.velocity_mm_s,
                }
            )
        np.savez_compressed(cache_path, **arrays)
    return splits, metadata


class CausalWindowDataset(Dataset[dict[str, torch.Tensor]]):
    """Windows confined to one split, with current and K future targets.

    Returned shapes are ``x=[sequence_steps + future_steps, C]`` and
    ``velocity=[future_steps + 1, 2]``. The current latent/output index in x is
    always ``sequence_steps - 1``; samples after it are teacher-only inputs.
    """

    def __init__(
        self,
        split: AlignedSplit,
        *,
        sequence_steps: int,
        future_steps: int = 0,
        sample_step: int = 1,
    ) -> None:
        if sequence_steps < 1 or future_steps < 0 or sample_step < 1:
            raise ValueError("Invalid causal window geometry.")
        first = int(sequence_steps) - 1
        stop = len(split.spikes) - int(future_steps)
        centers = np.arange(first, stop, int(sample_step), dtype=np.int64)
        if centers.size == 0:
            raise ValueError(f"No valid windows in {split.name} split.")
        self.split = split
        self.sequence_steps = int(sequence_steps)
        self.future_steps = int(future_steps)
        self.centers = centers

    def __len__(self) -> int:
        return int(len(self.centers))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        center = int(self.centers[index])
        start = center - self.sequence_steps + 1
        stop = center + self.future_steps + 1
        target_stop = center + self.future_steps + 1
        x = self.split.spikes[start:stop]
        velocity = self.split.velocity[center:target_stop]
        velocity_physical = self.split.velocity_mm_s[center:target_stop]
        if x.shape != (self.sequence_steps + self.future_steps, self.split.spikes.shape[1]):
            raise AssertionError(f"Unexpected x window shape: {x.shape}")
        if velocity.shape != (self.future_steps + 1, 2):
            raise AssertionError(f"Unexpected velocity target shape: {velocity.shape}")
        return {
            "x": torch.from_numpy(x),
            "velocity": torch.from_numpy(velocity),
            "velocity_mm_s": torch.from_numpy(velocity_physical),
            "center_index": torch.tensor(center, dtype=torch.int64),
            "neural_time_s": torch.tensor(self.split.neural_times_s[center], dtype=torch.float64),
            "behavior_time_s": torch.tensor(self.split.behavior_times_s[center], dtype=torch.float64),
        }
