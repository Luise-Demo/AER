"""Bounded neural reads and a separate physical-unit behavior scorer."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np
import torch

from src.body.data.odoherty_reaching import (_matlab_string, load_session,
                                            select_channel_indices, bin_spike_counts)
from .contracts import (AccessLedger, NeuralContext, TimeContract, assert_contained,
                        digest, timestamp, write_json)


def bounded_events(dataset: h5py.Dataset, start: float, stop: float) -> np.ndarray:
    """Binary-search sorted timestamp metadata, then materialize only this interval.

    Index probes inspect timestamps, not spike counts or neural statistics. Full
    sortedness/finite validation belongs to the independent QC process.
    """
    if dataset.attrs.get('MATLAB_empty', 0):
        return np.empty(0)
    if dataset.ndim != 2 or min(dataset.shape) != 1:
        raise ValueError(f'Expected a MATLAB timestamp vector: {dataset.shape}')
    n = max(dataset.shape)
    def at(i: int) -> float:
        return float(dataset[0, i] if dataset.shape[0] == 1 else dataset[i, 0])
    def locate(value: float, right: bool) -> int:
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if at(mid) < value or (right and at(mid) == value):
                lo = mid + 1
            else:
                hi = mid
        return lo
    a, b = locate(start, False), locate(stop, True)
    values = dataset[0, a:b] if dataset.shape[0] == 1 else dataset[a:b, 0]
    return np.asarray(values, dtype=np.float64)


def count_events(events: tuple[np.ndarray, ...], ends: np.ndarray, contract: TimeContract) -> np.ndarray:
    if contract.count_interval == 'closed':
        return bin_spike_counts(events, ends, window_s=contract.count_ms / 1000).astype(np.float32)
    # Stable integer-grid construction is done by callers; exact boundary events
    # belong to (left,right], never both neighboring bins.
    right_ns = np.rint(ends * 1_000_000_000).astype(np.int64)
    left_ns = right_ns - contract.count_ms * 1_000_000
    return np.column_stack([np.searchsorted(np.rint(x*1_000_000_000).astype(np.int64), right_ns, 'right')
                            - np.searchsorted(np.rint(x*1_000_000_000).astype(np.int64), left_ns, 'right')
                            for x in events]).astype(np.float32)


class NeuralReader:
    """No behavior values or behavior labels are loaded by this class."""
    def __init__(self, path: Path, contract: TimeContract, ledger: AccessLedger):
        self.path, self.session, self.contract, self.ledger = Path(path), Path(path).stem, contract, ledger
        with h5py.File(self.path, 'r') as f:
            self.start = float(f['t'][0, 0])
            self.stop = float(f['t'][0, -1])
            names = tuple(_matlab_string(f, ref) for ref in np.asarray(f['chan_names']).ravel())
            self.channels = select_channel_indices(names, neural_region='M1',
                channel_registry=[f'M1 {i:03d}' for i in range(1, 97)])

    def counts(self, ends: np.ndarray, *, allowed: tuple[float, float], purpose: str) -> np.ndarray:
        ends = np.asarray(ends, dtype=float)
        if ends.ndim != 1 or not len(ends) or not np.all(np.diff(ends) > 0):
            raise ValueError('Ordered nonempty endpoints required')
        a, b = float(ends[0] - self.contract.count_ms/1000), float(ends[-1])
        self.ledger.record(self.session, 'neural', (a, b), allowed=allowed, purpose=purpose)
        streams = []
        with h5py.File(self.path, 'r') as f:
            refs = np.asarray(f['spikes'])
            for c in self.channels:
                pieces = [bounded_events(f[refs[u, c]], a, b) for u in range(refs.shape[0])]
                streams.append(np.unique(np.concatenate(pieces)))
        return count_events(tuple(streams), ends, self.contract)

    def context(self, seconds: int, *, start: float | None = None, chunk_seconds: int = 4) -> NeuralContext:
        begin = self.start if start is None else float(start)
        if seconds <= 0 or seconds > 60:
            raise PermissionError('Only registered 30/60s budgets (or source reference <=60s) permitted')
        assert_contained(np.asarray([[begin, begin + seconds]]), (self.start, self.stop))
        c = self.contract
        chunks, times, intervals = [], [], []
        for offset in range(0, seconds, chunk_seconds):
            a, b = begin + offset, begin + min(seconds, offset + chunk_seconds)
            # Matches C.2: [chunk_start + lookback, chunk_end), warmup H-1.
            ticks = np.arange(c.count_ms, round((b-a)*1000), c.stride_ms)
            t = a + ticks / 1000
            if len(t) < c.history_bins:
                raise ValueError('Final context chunk cannot support a complete encoder history')
            chunks.append(torch.from_numpy(self.counts(t, allowed=(a, b), purpose='context')))
            times.append(t)
            intervals.append((a, b))
        return NeuralContext(tuple(chunks), np.asarray(intervals), tuple(times), float(seconds), c.sha256)

    def windows(self, ends: np.ndarray, *, allowed: tuple[float, float], purpose: str = 'query') -> np.ndarray:
        ends = np.asarray(ends, dtype=float)
        c = self.contract
        assert_contained(c.neural_support(ends), allowed)
        # Unique times preserve arbitrary query order; every window resets state.
        ticks = np.rint((ends - self.start) * 1000 / c.stride_ms).astype(np.int64)
        if not np.allclose(self.start + ticks*c.stride_ms/1000, ends, atol=1e-8, rtol=0):
            raise ValueError('Query endpoints are off the registered neural grid')
        index = ticks[:, None] + np.arange(-c.history_bins + 1, 1)[None]
        unique, inverse = np.unique(index, return_inverse=True)
        values = self.counts(self.start + unique*c.stride_ms/1000, allowed=allowed, purpose=purpose)
        return values[inverse].reshape(len(ends), c.history_bins, 96)


def behavior_at(path: Path, ends: np.ndarray, contract: TimeContract, ledger: AccessLedger,
                *, allowed: tuple[float, float], purpose: str) -> tuple[np.ndarray, np.ndarray]:
    """Fixed 4ms grid central difference, then interpolate velocity at t+50ms.

    Returns exact raw positional support per prediction as well as mm/s labels.
    Index metadata can be inspected before granting value access.
    """
    with h5py.File(path, 'r') as f:
        raw_t = np.asarray(f['t'], dtype=float).ravel()
        g = contract.behavior_grid_ms / 1000
        target = np.asarray(ends, dtype=float) + contract.behavior_lag_ms / 1000
        k = np.floor((target-raw_t[0])/g + 1e-10).astype(int)
        grid = raw_t[0] + k*g
        alpha = (target-grid)/g
        pos_t = grid[:, None] + np.asarray([-1, 0, 1, 2])[None]*g
        if pos_t.min() < raw_t[0] or pos_t.max() > raw_t[-1]:
            raise PermissionError('No behavioral extrapolation')
        upper = np.searchsorted(raw_t, pos_t, side='left').clip(1, len(raw_t)-1)
        lower = upper - 1
        support = np.column_stack((raw_t[lower[:, 0]], raw_t[upper[:, -1]]))
        assert_contained(support, allowed)
        ledger.record(Path(path).stem, 'behavior', (float(support[:, 0].min()), float(support[:, 1].max())),
                      allowed=allowed, purpose=purpose)
        ids, inv = np.unique(np.concatenate((lower.ravel(), upper.ravel())), return_inverse=True)
        raw_p = -10 * np.asarray(f['finger_pos'][1:3, ids], dtype=float).T
        n = lower.size
        lp, up = raw_p[inv[:n]].reshape(*lower.shape, 2), raw_p[inv[n:]].reshape(*upper.shape, 2)
        weights = (pos_t-raw_t[lower])/(raw_t[upper]-raw_t[lower])
        position = lp + weights[..., None]*(up-lp)
        v0, v1 = (position[:, 2]-position[:, 0])/(2*g), (position[:, 3]-position[:, 1])/(2*g)
        y = v0 + alpha[:, None]*(v1-v0)
        if not np.isfinite(y).all():
            raise ValueError('Behavior unscorable: nonfinite velocity')
        return y, support


def inventory(project: Path, root: Path) -> list[dict]:
    """QC is independent of model selection and cannot export target normalization."""
    raw = project/'data/raw/odoherty_sabes_reaching'
    official = json.loads((raw/'zenodo_record_3854034.json').read_text())
    files = {r['key']: r for r in official['files']}
    # Search only bounded documentation/config/manifest locations, never all outputs.
    evidence = list((project/'reports/local').rglob('*.md')) + list((project/'configs/reaching').rglob('*.yaml'))
    evidence += [p for phase in ('phaseC', 'phaseC1_encoder_adapter', 'phaseC2_aer', 'phaseC3_encoder_F_audit')
                 for pattern in ('*manifest*.csv', '*folds*.csv', '*sessions*.csv', '*access*.jsonl')
                 for p in (project/'outputs/reaching'/phase).glob(pattern)
                 if p.stat().st_size < 25_000_000]
    hits: dict[str, list[str]] = {}
    for p in evidence:
        for session in set(re.findall(r'(?:indy|loco)_\d{8}_\d{2}', p.read_text(errors='replace'))):
            hits.setdefault(session, []).append(str(p.relative_to(project)))
    records = []
    for path in sorted(raw.glob('*.mat')):
        animal, date, _ = path.stem.split('_')
        row = dict(session=path.stem, animal=animal, date=date, path=str(path.resolve()),
                   bytes=path.stat().st_size, at_utc=timestamp(), historical_references=hits.get(path.stem, []),
                   exposure='previously_exposed_or_not_proven_unexposed', eligible=False)
        sha, md5 = hashlib.sha256(), hashlib.md5()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                sha.update(block); md5.update(block)
        row.update(sha256=sha.hexdigest(), md5=md5.hexdigest())
        expected = files.get(path.name, {})
        row['file_integrity'] = bool(expected.get('size') == row['bytes'] and
                                     expected.get('checksum') == 'md5:'+row['md5'])
        try:
            data = load_session(path, neural_region='M1',
                                channel_registry=[f'M1 {i:03d}' for i in range(1, 97)])
            row['metadata'] = asdict(data.summary)
            row['silent_channels'] = [i for i, x in enumerate(data.spike_times_s) if len(x) == 0]
            row['neural_quality'] = bool(all(np.isfinite(x).all() for x in data.spike_times_s))
            # Sortedness is checked on the unmerged raw vectors used by the bounded reader.
            unsorted = []
            with h5py.File(path, 'r') as f:
                refs = np.asarray(f['spikes'])
                names = tuple(_matlab_string(f, r) for r in np.asarray(f['chan_names']).ravel())
                selected = select_channel_indices(names, neural_region='M1')
                for c in selected:
                    for u in range(refs.shape[0]):
                        ds = f[refs[u, c]]
                        if ds.attrs.get('MATLAB_empty', 0):
                            continue
                        ev = np.asarray(ds).ravel()
                        if not np.isfinite(ev).all() or np.any(np.diff(ev) < 0):
                            unsorted.append([int(c), int(u)])
            row['unsorted_raw_streams'] = unsorted
            row['neural_quality'] &= not bool(unsorted)
            gaps = np.flatnonzero(np.diff(data.timestamps_s) > .00800001)
            row['time_gaps_over_8ms'] = int(len(gaps))
            # Cannot join missing time into trajectories. Gap sessions need explicit
            # segment support; until then they are incompatible, not low-performing.
            row['behavior_scorable_qc'] = bool(np.isfinite(data.finger_position_mm).all())
            row['eligible'] = bool(row['file_integrity'] and row['neural_quality'] and
                row['behavior_scorable_qc'] and len(gaps) == 0 and data.summary.recording_duration_s >= 181)
            row['reason'] = 'passed' if row['eligible'] else 'file_neural_time_or_duration_contract'
            del data
        except (ValueError, OSError, KeyError) as e:
            row.update(reason=str(e), neural_quality=False, behavior_scorable_qc=False)
        records.append(row)
        write_json(root/'manifests/qc'/f'{path.stem}.json', row, exclusive=True)
        print(json.dumps(dict(session=path.stem, eligible=row['eligible'], reason=row['reason'])), flush=True)
    write_json(root/'manifests/data_qc.json', records, exclusive=True)
    write_json(root/'manifests/history_search.json', dict(files=[str(p) for p in evidence],
               claim='Local bounded search; absence of a mention does not establish no prior exposure.'))
    return records
