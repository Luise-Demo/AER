"""Phase C episode contract; labels are absent from the context API."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import copy
import csv
import hashlib
from src.body.utils import artifact_json as json
import numpy as np
import torch

from src.body.data.odoherty_reaching import (
    AlignedSplit, ContinuousSplit, NormalizationStats, align_and_normalize,
    absolute_path, prepare_splits, preprocessing_fingerprint, session_path_from_config,
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(path)


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f'Cannot write empty result table: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def stable_seed(*parts: Any) -> int:
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:8], 16)


def resolve_secondary(primary: list[dict[str, str]]) -> list[dict[str, str]]:
    """Date groups stay together, including the September repeated dates."""
    rows = copy.deepcopy(primary)
    eligible = [r for r in rows if r['role'] not in ('source', 'excluded')]
    strata = ((0, 30), (30, 120), (120, 220), (220, 1000))
    for lower, upper in strata:
        local = [r for r in eligible if lower < int(r['elapsed_days']) <= upper]
        dates = sorted({r['date'] for r in local})
        if len(dates) < 3:
            raise ValueError('Each time stratum needs at least three independent dates')
        # Fixed date rank allocation, at least one val/test in each stratum.
        roles = ['meta_train'] * len(dates)
        roles[len(dates) // 3] = 'meta_val'
        roles[2 * len(dates) // 3] = 'meta_test'
        for r in local:
            r['role'] = roles[dates.index(r['date'])]
            r['reason'] = f'time_stratified_date_rank_{lower}_{upper}'
            r['test_distance_group'] = ''
    return rows


class SessionAccess:
    def __init__(self, root: Path, protocol: str = 'chronological') -> None:
        self.root = root
        self.protocol = protocol
        path = root / 'phaseC_session_split.csv'
        if protocol == 'time_stratified':
            path = root / 'phaseC_session_split_time_stratified.csv'
        self.rows = list(csv.DictReader(path.open()))
        self.roles = {r['session_id']: r['role'] for r in self.rows}
        self.log_path = root / protocol / 'session_access.jsonl'
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def sessions(self, role: str) -> list[str]:
        return [r['session_id'] for r in self.rows if r['role'] == role]

    def check(self, session: str, purpose: str, *, final_locked: bool = False) -> None:
        role = self.roles[session]
        allowed = {
            'reference': {'source'}, 'training': {'meta_train'},
            'basis': {'source', 'meta_train'}, 'selection': {'meta_val'},
            'development_baseline': {'source', 'meta_train', 'meta_val'},
            'final_evaluation': {'meta_test'}, 'posthoc_oracle': {'meta_test'},
        }
        if purpose not in allowed or role not in allowed[purpose]:
            raise PermissionError(f'{purpose} cannot access {session} ({role})')
        if role == 'meta_test' and not final_locked:
            raise PermissionError('Meta-test requires the immutable final model lock')
        with self.log_path.open('a') as handle:
            handle.write(json.dumps(dict(session_id=session, role=role, purpose=purpose,
                                         final_locked=final_locked)) + '\n')


@dataclass(frozen=True)
class NeuralContext:
    """Raw neural counts only; chunks retain their true temporal boundaries."""
    chunks: tuple[torch.Tensor, ...]
    intervals: np.ndarray  # half-open raw observation support, in train grid indices
    duration_seconds: float

    def to(self, device: torch.device) -> 'NeuralContext':
        return NeuralContext(tuple(x.to(device) for x in self.chunks),
                             self.intervals, self.duration_seconds)


def context_intervals(length: int, seconds: int, seed: int, style: str,
                      chunk_steps: int = 1000) -> np.ndarray:
    total = int(seconds * 250)
    if total > length - 256:
        raise ValueError('Insufficient neural context duration')
    if style == 'first':
        return np.asarray([(s, min(s + chunk_steps, total))
                           for s in range(0, total, chunk_steps)], dtype=np.int64)
    if style != 'random':
        raise ValueError(style)
    rng = np.random.default_rng(seed)
    # Non-overlapping cells with an explicit 32-ms raw-support gap.
    starts = np.arange(8, length - chunk_steps + 1, chunk_steps + 8)
    count = (total + chunk_steps - 1) // chunk_steps
    if len(starts) < count:
        raise ValueError('Insufficient disjoint random context chunks')
    chosen = rng.choice(starts, count, replace=False)
    intervals = []
    remaining = total
    for start in chosen:
        size = min(chunk_steps, remaining)
        intervals.append((int(start), int(start + size)))
        remaining -= size
    return np.asarray(sorted(intervals), dtype=np.int64)


def make_context(raw_spikes: np.ndarray, intervals: np.ndarray, seconds: int) -> NeuralContext:
    chunks = []
    for start, stop in intervals:
        # Exclude count bins whose 28-ms lookback precedes the observed chunk.
        x = raw_spikes[int(start) + 7:int(stop)]
        if len(x) < 100:
            raise ValueError('Context chunk shorter than one causal query history')
        chunks.append(torch.from_numpy(x.copy()).float())
    assert sum(int(b - a) for a, b in intervals) == int(seconds * 250)
    return NeuralContext(tuple(chunks), intervals.copy(), float(seconds))


def query_origins(length: int, context: np.ndarray | None = None, *, step: int = 1,
                  history: int = 100, future: int = 96,
                  enforce_raw_boundary: bool = True) -> np.ndarray:
    guard = 7 if enforce_raw_boundary else 0
    candidates = np.arange(history - 1 + guard, length - future - (15 if guard else 0), step)
    if context is not None:
        # Query envelope includes encoder/count history and aligned behavior support.
        left = candidates - history + 1 - 7
        right = candidates + future + 15  # ceil(50/4) + gradient/interpolation margin
        keep = np.ones(len(candidates), dtype=bool)
        for start, stop in context:
            keep &= (right < start) | (left >= stop)
        candidates = candidates[keep]
    if not len(candidates):
        raise ValueError('Context leaves no disjoint query windows')
    return candidates.astype(np.int64)


def assert_disjoint(origins: np.ndarray, intervals: np.ndarray,
                    history: int = 100, future: int = 96) -> None:
    for start, stop in intervals:
        overlap = (origins - history + 1 - 7 < stop) & (origins + future + 15 >= start)
        if overlap.any():
            raise AssertionError('Context and query raw temporal support overlap')


class SessionData:
    def __init__(self, config: dict, session: str, audit: dict) -> None:
        local = copy.deepcopy(config)
        local['data']['channel_registry'] = audit['channel_registry']
        # Reuse the original loader. Cache misses go only to the Phase C directory.
        sp = session_path_from_config(local, session).resolve()
        fp = preprocessing_fingerprint(local, sp)
        old = absolute_path(local['data']['cache_root']) / f'{session}_{fp[:16]}.npz'
        if not old.exists():
            local['data']['cache_root'] = str(absolute_path(config['outputs']['phaseC_root']) / 'raw_cache')
        self.raw, self.metadata = prepare_splits(local, session_override=session, use_cache=True)
        if self.metadata['channel_names'] != audit['channel_registry']:
            raise ValueError('M1 electrode order changed')
        self.stats = NormalizationStats(**{k: np.asarray(v) for k, v in audit['normalization'].items()})
        self.aligned, _ = align_and_normalize(self.raw, lag_ms=audit['source_lag_ms'],
                                            stride_ms=4., stats=self.stats)
        self.session = session

    def context(self, seconds: int, seed: int, style: str = 'random') -> NeuralContext:
        indices = context_intervals(len(self.aligned['train'].spikes), seconds, seed, style)
        return make_context(self.raw['train'].spikes, indices, seconds)

    def query(self, split: str, origins: np.ndarray, device: torch.device,
              future: int = 96) -> tuple[torch.Tensor, torch.Tensor]:
        positions = origins[:, None] + np.arange(-99, future + 1)[None, :]
        raw_x = self.raw[split].spikes[positions]
        y = self.aligned[split].velocity[origins[:, None] + np.arange(future + 1)]
        return torch.as_tensor(raw_x, device=device), torch.as_tensor(y, device=device)


def save_episode(path: Path, context: NeuralContext, origins: np.ndarray,
                 query_split: str, session: str) -> None:
    if query_split == 'train':
        assert_disjoint(origins, context.intervals)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if (not np.array_equal(saved['context_intervals'], context.intervals)
                    or not np.array_equal(saved['query_origins'], origins)
                    or str(saved['query_split']) != query_split
                    or str(saved['session_id']) != session
                    or float(saved['context_seconds']) != context.duration_seconds):
                raise ValueError(f'Resumed episode indices changed: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, context_intervals=context.intervals, query_origins=origins,
                            context_split=np.asarray('train'), query_split=np.asarray(query_split),
                            session_id=np.asarray(session), context_seconds=context.duration_seconds,
                            count_lookback_steps=7, history_steps=100, max_future_steps=96,
                            label_support_extra_steps=15)
    temporary.replace(path)
