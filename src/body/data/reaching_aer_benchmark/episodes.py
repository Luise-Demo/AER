"""Materialized bounded neural intervals, with explicit reset-window gathering."""
from __future__ import annotations
import numpy as np
import torch

from .contracts import assert_contained


class WindowBank:
    def __init__(self, reader, endpoints, *, allowed, purpose):
        self.contract = reader.contract
        self.endpoints = np.asarray(endpoints, dtype=float)
        assert_contained(self.contract.neural_support(self.endpoints), allowed)
        ticks = np.rint((self.endpoints-reader.start)*1000/self.contract.stride_ms).astype(np.int64)
        if not np.allclose(reader.start+ticks*self.contract.stride_ms/1000, self.endpoints, atol=1e-8, rtol=0):
            raise ValueError('Endpoints must use the recording grid phase')
        first, last = ticks.min()-self.contract.history_bins+1, ticks.max()
        times = reader.start+np.arange(first, last+1)*self.contract.stride_ms/1000
        self.counts = torch.from_numpy(reader.counts(times, allowed=allowed, purpose=purpose))
        self.indices = torch.from_numpy(ticks-first)

    def __len__(self):
        return len(self.endpoints)

    def batch(self, ids):
        positions = self.indices[ids, None]+torch.arange(-self.contract.history_bins+1, 1)[None]
        return self.counts[positions]
