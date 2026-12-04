"""Isolated Indy diagnostic controls; legacy implementations stay unchanged."""
from dataclasses import replace

import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import NeuralContext
from src.body.models.dandi_aer import MomentOnlyAdapter, batch_context_encoders
from src.body.models.reaching_aer_benchmark import BenchmarkAER


class DiagnosticAdapter(BenchmarkAER):
    def __init__(self, base, stats, kind):
        if kind not in ('static_gate', 'static_residual', 'context_residual', 'context_full'):
            raise ValueError(kind)
        super().__init__(base, stats, mode='static_moments' if kind.startswith('static') else 'aer')
        self.fixed_one = kind.endswith('residual')
        if self.fixed_one and hasattr(self, 'static_gate'):
            self.static_gate.requires_grad_(False)

    def infer(self, reference, target):
        p = super().infer(reference, target)
        return replace(p, alpha_o=p.alpha_o.new_ones(())) if self.fixed_one else p


def make_adapter(base, stats, kind):
    import copy
    model = (MomentOnlyAdapter(copy.deepcopy(base), stats, 'gate_only') if kind == 'gate_only'
             else DiagnosticAdapter(copy.deepcopy(base), stats, kind))
    return batch_context_encoders(model)


def without_operator(p, name):
    op = {k: v.clone() for k, v in p.operators.items()}
    keys = {'channel': ['diagonal', 'bias', 'mixing', 'mixing_weights'],
            'projection': ['projection'], 'gru_input': ['weight_ih_l0']}[name]
    for key in keys:
        op[key] = torch.zeros_like(op[key])
    if name == 'channel':
        op['M'] = torch.eye(96, device=op['M'].device, dtype=op['M'].dtype)
    return replace(p, operators=op)


def shuffle_context(context, seed):
    rng = np.random.default_rng(seed)
    chunks = tuple(x[torch.as_tensor(rng.permutation(len(x)), device=x.device)] for x in context.chunks)
    return NeuralContext(chunks, context.intervals_s.copy(), context.endpoint_times_s,
                         context.duration_seconds, context.contract_sha256)
