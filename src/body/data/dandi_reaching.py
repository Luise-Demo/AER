"""NWB adapters for the existing causal reaching benchmark contracts.

Neural context has no behavior values. Behavior is materialized separately with
an AccessLedger; test labels require a sealed final model.
"""
from __future__ import annotations

from pathlib import Path
import h5py
import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import (
    AccessLedger, NeuralContext, TimeContract, assert_contained,
)
from src.body.data.reaching_aer_benchmark.io import count_events


def bounded_unit(ds, begin: int, end: int, left: float, right: float):
    def locate(value, side):
        lo, hi = begin, end
        while lo < hi:
            mid = (lo + hi) // 2
            x = float(ds[mid])
            if x < value or (side == 'right' and x == value):
                lo = mid + 1
            else:
                hi = mid
        return lo
    a, b = locate(left, 'left'), locate(right, 'right')
    values = np.asarray(ds[a:b], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(np.diff(values) < 0):
        raise ValueError('Nonfinite/unsorted unit timestamps')
    return values


class NWBNeuralReader:
    def __init__(self, path: Path, ledger: AccessLedger, region='M1'):
        self.path, self.session, self.ledger = Path(path), Path(path).stem, ledger
        self.contract = TimeContract(behavior_grid_ms=10)
        self.region = region
        with h5py.File(path, 'r') as f:
            ts = f['processing/behavior/Velocity/cursor_vel/timestamps'][:]
            if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
                raise ValueError('Behavior time axis must increase')
            self.start, self.stop = float(ts[0]), float(ts[-1])
            self.subject = f['general/subject/subject_id'][()].decode()
            e = f['general/extracellular_ephys/electrodes']
            groups, labels = e['group_name'].asstr()[:], e['label'].asstr()[:]
            banks, pins = e['bank'].asstr()[:], e['pin'][:]
            self.electrodes = sorted(np.flatnonzero(groups == 'electrode_group_' + region),
                                     key=lambda i: (banks[i], int(pins[i])))
            self.channel_labels = [str(labels[i]) for i in self.electrodes]
            if len(self.channel_labels) != 96 or len(set(self.channel_labels)) != 96:
                raise ValueError(f'{self.session}: require 96 uniquely identified {region} electrodes')
            ui = f['units/electrodes'][:]
            ue = f['units/electrodes_index'][:]
            if not np.all(np.diff(np.r_[0, ue]) == 1):
                raise ValueError('Ambiguous multi-electrode unit mapping')
            self.units = [np.flatnonzero(ui == i).tolist() for i in self.electrodes]
            self.spike_ends = f['units/spike_times_index'][:]
            self.spike_starts = np.r_[0, self.spike_ends[:-1]]
            tr = f['intervals/trials']
            self.trial_starts, self.trial_stops = tr['start_time'][:], tr['stop_time'][:]
            self.go_cues = tr['go_cue_time'][:]
            if np.any(np.diff(self.trial_starts) < 0) or np.any(self.trial_stops < self.trial_starts):
                raise ValueError('Invalid trial time identity')

    def counts(self, ends, *, allowed, purpose):
        ends = np.asarray(ends, dtype=np.float64)
        if ends.ndim != 1 or not len(ends) or np.any(np.diff(ends) <= 0):
            raise ValueError('Ordered nonempty endpoints required')
        a, b = float(ends[0] - .028), float(ends[-1])
        self.ledger.record(self.session, 'neural', (a, b), allowed=allowed, purpose=purpose)
        streams = []
        with h5py.File(self.path, 'r') as f:
            ds = f['units/spike_times']
            for units in self.units:
                values = [bounded_unit(ds, int(self.spike_starts[u]), int(self.spike_ends[u]), a, b)
                          for u in units]
                streams.append(np.unique(np.concatenate(values)) if values else np.empty(0))
        return count_events(tuple(streams), ends, self.contract)

    def context(self, seconds=60, chunk_seconds=4):
        if seconds not in (30, 32, 60):
            raise PermissionError('Unregistered context budget')
        chunks, times, intervals = [], [], []
        for offset in range(0, seconds, chunk_seconds):
            a, b = self.start + offset, self.start + min(seconds, offset + chunk_seconds)
            times.append(a + np.arange(28, round((b-a)*1000), 4)/1000)
            intervals.append((a, b))
        t = np.concatenate(times)
        counts = self.counts(t, allowed=(self.start, self.start + seconds), purpose='context')
        cursor = 0
        for x in times:
            chunks.append(torch.from_numpy(counts[cursor:cursor+len(x)]))
            cursor += len(x)
        return NeuralContext(tuple(chunks), np.asarray(intervals), tuple(times),
                             float(seconds), self.contract.sha256)

    def query_endpoints(self, begin_seconds=60., stop_seconds=None, step_ms=20):
        a = self.start + begin_seconds
        b = self.stop if stop_seconds is None else min(self.stop, self.start + stop_seconds)
        # Discard entire trials crossing the context/train/tail role boundaries.
        crossing = (self.trial_starts < a) & (self.trial_stops > a)
        if crossing.any():
            a = max(a, float(self.trial_stops[crossing].max()))
        if b < self.stop:
            crossing = (self.trial_starts < b) & (self.trial_stops > b)
            if crossing.any():
                b = min(b, float(self.trial_starts[crossing].min()))
        times = self.contract.query_endpoints(self.start, b, a-self.start, step_ms)
        if not len(times):
            raise ValueError('No disjoint query interval')
        assert_contained(self.contract.neural_support(times), (a, b))
        return times, (a, b)

    def movement_mask(self, ends):
        # Scoring-only metadata mask, evaluated at the label time t+50ms.
        t = np.asarray(ends) + .05
        ix = np.searchsorted(self.trial_starts, t, side='right') - 1
        good = ix >= 0
        ix = np.clip(ix, 0, len(self.trial_starts)-1)
        return good & np.isfinite(self.go_cues[ix]) & (t >= self.go_cues[ix]) & (t <= self.trial_stops[ix])


def nwb_behavior_at(reader, ends, *, allowed, purpose):
    t = np.asarray(ends) + reader.contract.behavior_lag_ms / 1000
    with h5py.File(reader.path, 'r') as f:
        g = f['processing/behavior/Velocity/cursor_vel']
        rt = g['timestamps'][:]
        if t.min() < rt[0] or t.max() > rt[-1]:
            raise PermissionError('No velocity extrapolation')
        hi = np.searchsorted(rt, t, side='left').clip(1, len(rt)-1)
        lo = hi - 1
        support = np.column_stack((rt[lo], rt[hi]))
        assert_contained(support, allowed)
        reader.ledger.record(reader.session, 'behavior', (float(support[:, 0].min()), float(support[:, 1].max())),
                             allowed=allowed, purpose=purpose)
        ids, inverse = np.unique(np.r_[lo, hi], return_inverse=True)
        raw = np.asarray(g['data'][ids], dtype=np.float64)
        unit = g['data'].attrs.get('unit')
        if isinstance(unit, bytes):
            unit = unit.decode()
        factor = {'cm/s': 10., 'mm/s': 1., 'm/s': 1000.}.get(unit)
        if factor is None:
            raise ValueError(f'Unknown velocity unit {unit}')
        weight = (t - rt[lo]) / (rt[hi] - rt[lo])
        y = (raw[inverse[:len(t)]] * (1-weight[:, None]) + raw[inverse[len(t):]] * weight[:, None]) * factor
        if y.shape != (len(t), 2) or not np.isfinite(y).all():
            raise ValueError('Invalid 2D velocity')
    return y.astype(np.float32), support


class NeuralQuery:
    """GPU-resident raw counts; no behavioral data and no fitted normalization."""
    def __init__(self, reader, ends, allowed, device):
        self.reader, self.ends, self.allowed = reader, np.asarray(ends), allowed
        ticks = np.rint((self.ends-reader.start)/.004).astype(np.int64)
        first, last = int(ticks.min()-99), int(ticks.max())
        times = reader.start + np.arange(first, last+1)*.004
        values = reader.counts(times, allowed=allowed, purpose='query')
        self.counts = torch.as_tensor(values, device=device)
        self.indices = torch.as_tensor(ticks-first, device=device)
        self.offsets = torch.arange(-99, 1, device=device)

    def batch(self, ids):
        ix = self.indices[torch.as_tensor(ids, device=self.indices.device)]
        return self.counts[ix[:, None]+self.offsets[None]]


class SourceSession(NeuralQuery):
    def __init__(self, reader, device):
        ends, allowed = reader.query_endpoints(60, 300)
        super().__init__(reader, ends, allowed, device)
        self.sid, self.animal = reader.session, reader.subject
        y, self.support = nwb_behavior_at(reader, ends, allowed=(reader.start, reader.start+300),
                                          purpose='source_fit_or_selection')
        self.y = torch.as_tensor(y, device=device)
        # Statistics use all permitted first-300s neural counts, independently of query/trial exclusions.
        times = reader.start + np.arange(28, 300_000, 4)/1000
        self.stat_counts = torch.as_tensor(reader.counts(times, allowed=(reader.start, reader.start+300),
                                                       purpose='source_statistics'), device=device)
        self.contexts = {s: reader.context(s).to(device) for s in (30, 32, 60)}
