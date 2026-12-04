"""Small, explicit contracts; no dependency on historical Experiment flows."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def write_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n'
    if exclusive:
        with path.open('x') as stream:
            stream.write(payload)
    else:
        temp = path.with_suffix(path.suffix + '.tmp')
        temp.write_text(payload)
        temp.replace(path)


def load_config(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    path = Path(path).resolve()
    allowed = Path(__file__).resolve().parents[4] / 'configs/reaching/aer_benchmark'
    if path.parent != allowed or path in _seen:
        raise ValueError('Only acyclic inheritance within this benchmark is permitted')
    own = yaml.safe_load(path.read_text())
    parent = own.pop('extends', None)
    base = load_config(path.parent / parent, (*_seen, path)) if parent else {}
    def merge(a: dict, b: dict) -> dict:
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        return out
    return merge(base, own)


def seal(path: Path, kind: str, files: list[Path], **metadata: Any) -> dict:
    value = dict(kind=kind, status='locked', at_utc=timestamp(),
                 files={str(p.resolve()): digest(p) for p in files}, **metadata)
    write_json(path, value, exclusive=True)
    return value


def verify_seal(path: Path, kind: str) -> dict:
    value = json.loads(Path(path).read_text())
    if value.get('kind') != kind or value.get('status') != 'locked' or not value.get('files'):
        raise PermissionError('Missing or wrong lock')
    for name, expected in value['files'].items():
        if digest(Path(name)) != expected:
            raise PermissionError(f'Locked artifact changed: {name}')
    return value


@dataclass(frozen=True)
class TimeContract:
    stride_ms: int = 4
    count_ms: int = 28
    history_ms: int = 400
    behavior_grid_ms: int = 4
    behavior_lag_ms: int = 50
    count_interval: str = 'closed'

    def __post_init__(self) -> None:
        if min(self.stride_ms, self.count_ms, self.history_ms, self.behavior_grid_ms) <= 0:
            raise ValueError('Positive time scales required')
        if self.history_ms % self.stride_ms or self.count_ms % self.stride_ms:
            raise ValueError('Time scales must map to integer neural bins')
        if self.count_interval not in ('closed', 'left_open_right_closed'):
            raise ValueError('Unknown event endpoint convention')
        if self.stride_ms == self.count_ms and self.count_interval != 'left_open_right_closed':
            raise ValueError('Non-overlapping bins must own a shared boundary once')

    @property
    def history_bins(self) -> int:
        return self.history_ms // self.stride_ms

    @property
    def raw_history_s(self) -> float:
        return ((self.history_bins - 1) * self.stride_ms + self.count_ms) / 1000

    @property
    def sha256(self) -> str:
        return identity(asdict(self))

    def neural_support(self, endpoints: np.ndarray) -> np.ndarray:
        ends = np.asarray(endpoints, dtype=np.float64)
        return np.column_stack((ends - self.raw_history_s, ends))

    def query_endpoints(self, start: float, stop: float, context_seconds: float = 60,
                        step_ms: int = 20) -> np.ndarray:
        if step_ms % self.stride_ms:
            raise ValueError('Query stride must be representable on neural grid')
        # Extra behavioral margin covers grid differencing and raw interpolation.
        left = start + context_seconds + self.raw_history_s
        right = stop - self.behavior_lag_ms / 1000 - 3 * self.behavior_grid_ms / 1000
        stride = step_ms / 1000
        k = np.arange(np.ceil((left - start) / stride + 1e-8),
                      np.floor((right - start) / stride), dtype=np.int64)
        return start + k * stride


def assert_contained(support: np.ndarray, allowed: tuple[float, float]) -> None:
    bounds = np.asarray(support, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or not np.isfinite(bounds).all():
        raise ValueError('Finite [N,2] physical support required')
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError('Reversed support')
    if np.any(bounds[:, 0] < allowed[0] - 1e-9) or np.any(bounds[:, 1] > allowed[1] + 1e-9):
        raise PermissionError('Read exceeds permitted physical interval')


def assert_disjoint(support: np.ndarray, intervals: np.ndarray) -> None:
    for a, b in np.asarray(intervals):
        if np.any((support[:, 0] <= b + 1e-9) & (support[:, 1] >= a - 1e-9)):
            raise PermissionError('Raw supports overlap or share a boundary')


@dataclass(frozen=True)
class NeuralContext:
    chunks: tuple  # torch tensors only, no behavior-bearing session object
    intervals_s: np.ndarray
    endpoint_times_s: tuple[np.ndarray, ...]
    duration_seconds: float
    contract_sha256: str

    def __post_init__(self) -> None:
        if len(self.chunks) != len(self.intervals_s) or len(self.chunks) != len(self.endpoint_times_s):
            raise ValueError('Context chunk/interval mismatch')
        intervals = np.asarray(self.intervals_s)
        if np.any(intervals[:, 1] <= intervals[:, 0]) or np.any(intervals[1:, 0] < intervals[:-1, 1]):
            raise ValueError('Context intervals must be ordered and nonoverlapping')
        if not np.isclose(np.diff(intervals, axis=1).sum(), self.duration_seconds):
            raise ValueError('Context budget must equal union of raw support intervals')
        for x, t in zip(self.chunks, self.endpoint_times_s):
            if x.ndim != 2 or x.shape != (len(t), 96) or not np.all(np.diff(t) > 0):
                raise ValueError('Invalid context neural tensor or time index')

    def to(self, device) -> 'NeuralContext':
        return NeuralContext(tuple(x.to(device) for x in self.chunks), self.intervals_s,
                             self.endpoint_times_s, self.duration_seconds, self.contract_sha256)


class AccessLedger:
    """Application capability boundary, not an OS security sandbox."""
    def __init__(self, path: Path, roles: dict[str, str], scope: str, model_lock: Path | None = None):
        self.path, self.roles, self.scope, self.model_lock = Path(path), dict(roles), scope, model_lock

    def record(self, session: str, kind: str, interval: tuple[float, float], *,
               allowed: tuple[float, float], purpose: str) -> None:
        role = self.roles.get(session)
        if role is None or kind not in ('neural', 'behavior', 'metadata'):
            raise PermissionError('Unregistered data access')
        assert_contained(np.asarray([interval]), allowed)
        if role == 'test' and kind == 'behavior':
            if purpose != 'score' or self.model_lock is None:
                raise PermissionError('Target behavior is restricted to isolated locked scoring')
            verify_seal(self.model_lock, 'final_model')
        if kind == 'behavior' and purpose in ('context', 'target_adaptation'):
            raise PermissionError('Behavior cannot enter context or adaptation')
        row = dict(at_utc=timestamp(), scope=self.scope, session=session, role=role,
                   kind=kind, purpose=purpose, interval_s=interval, permitted_s=allowed)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a') as f:
            f.write(json.dumps(row, sort_keys=True) + '\n')


def five_folds(records: list[dict], seed: int = 20261012) -> list[dict]:
    """Same-day sessions share a bucket; each date is test exactly once."""
    output = []
    for animal in sorted({r['animal'] for r in records}):
        rows = [r for r in records if r['animal'] == animal and r['eligible']]
        dates = np.asarray(sorted({r['date'] for r in rows}))
        if len(dates) < 10:
            raise ValueError('Five folds require at least ten eligible dates per animal')
        rng = np.random.default_rng(int(identity([seed, animal])[:8], 16))
        buckets = [set(x.tolist()) for x in np.array_split(rng.permutation(dates), 5)]
        for fold in range(5):
            for row in rows:
                role = 'test' if row['date'] in buckets[fold] else (
                    'validation' if row['date'] in buckets[(fold+1) % 5] else 'train')
                output.append(dict(fold=fold, animal=animal, date=row['date'],
                                   session=row['session'], role=role))
    return output


def cache_identity(*, interval_s: list, preprocessing: str, normalization_source: str,
                   checkpoint: str, code: str, data: str) -> str:
    return identity(dict(interval_s=interval_s, preprocessing=preprocessing,
                         normalization_source=normalization_source, checkpoint=checkpoint,
                         code=code, data=data))
