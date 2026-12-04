"""Shared physical labels and role-isolated blocks for external comparisons."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from src.body.data.reaching_aer_benchmark.contracts import NeuralContext, TimeContract
from src.body.data.reaching_aer_benchmark.io import NeuralReader, behavior_at
from src.body.data.reaching_aer_benchmark.episodes import WindowBank


def representation(version, method):
    if version=='unified':
        return TimeContract(20,20,400,count_interval='left_open_right_closed'), False
    if version!='native_time':
        raise ValueError(version)
    if method in ('snn','mpa'):
        return TimeContract(4,4,200,count_interval='left_open_right_closed'), True
    if method in ('lfads','nomad'):
        return TimeContract(20,20,600,count_interval='left_open_right_closed'), False
    return TimeContract(), False


def binary_context(context):
    return NeuralContext(tuple((x>0).float() for x in context.chunks), context.intervals_s,
                         context.endpoint_times_s, context.duration_seconds, context.contract_sha256)


def common_query(start, stop, context_seconds=60):
    # All variants share the largest complete chain: native NoMAD 600ms.
    return TimeContract(20,20,600,count_interval='left_open_right_closed').query_endpoints(
        start, stop, context_seconds, 20)


class ExternalBlock:
    def __init__(self, row, ledger, contract, *, begin=0., end=300., binary=False):
        self.sid = row['session']
        self.reader = NeuralReader(Path(row['path']), contract, ledger)
        self.start = self.reader.start+begin
        self.stop = min(self.reader.start+end, self.reader.stop)
        self.binary = binary
        self.query = common_query(self.start, self.stop)
        self.bank = WindowBank(self.reader, self.query, allowed=(self.start,self.stop), purpose='external_source_fit')
        if binary:
            self.bank.counts = (self.bank.counts>0).float()
        self.y, self.y_support = behavior_at(self.reader.path, self.query, contract, ledger,
                                            allowed=(self.start,self.stop), purpose='external_source_fit_or_selection')
        self.y = torch.tensor(self.y, dtype=torch.float32)
        self.contexts = {s:self.reader.context(s, start=self.start) for s in (30,32,60)}
        if binary:
            self.contexts = {k:binary_context(c) for k,c in self.contexts.items()}

    def batch(self, ids):
        return self.bank.batch(ids), self.y[ids]

    def lfads_sequences(self, *, maximum=1200):
        # Disjoint finite windows avoid counting overlapping samples as new trials.
        stride = self.reader.contract.history_ms//20
        # Earliest within-window label is on the same permissible label list
        # used by endpoint-supervised AER/SNN; LFADS gets no extra earlier labels.
        ids = np.arange(stride-1,len(self.query),stride)
        if len(ids)>maximum:
            ids = ids[np.linspace(0,len(ids)-1,maximum).astype(int)]
        x = self.bank.batch(ids).numpy()
        times = self.query[ids,None]+np.arange(-x.shape[1]+1,1)[None]*.02
        labels, support = behavior_at(self.reader.path, times.ravel(), self.reader.contract,
            self.reader.ledger, allowed=(self.start,self.stop), purpose='external_sequence_current_supervision')
        return x, labels.reshape(len(x),x.shape[1],2).astype('float32'), times, support


def normalization(blocks):
    x = torch.cat([b.bank.counts for b in blocks])
    y = torch.cat([b.y for b in blocks])
    def pair(v):
        m, s = v.mean(0), v.std(0,unbiased=False)
        return m.tolist(), torch.where(s<1e-8,torch.ones_like(s),s).tolist()
    nm, ns = pair(x); ym, ys = pair(y)
    return dict(neural_mean=nm, neural_std=ns, velocity_mean=ym, velocity_std=ys,
                train_sessions=[b.sid for b in blocks])
