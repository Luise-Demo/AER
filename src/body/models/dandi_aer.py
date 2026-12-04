"""Pure fixed/context gates around the unchanged source reaching model."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.reaching_aer_benchmark.contracts import NeuralContext
from src.body.models.reaching_aer_benchmark import BenchmarkAER
from src.body.models.reaching_context_adaptation import (
    ObservationCalibration, TemporalContextEncoder, freeze, moments, relative,
)


@dataclass
class MomentParameters:
    mean: torch.Tensor
    std: torch.Tensor
    alpha_o: torch.Tensor


class BatchedTemporalContextEncoder(TemporalContextEncoder):
    """Same independent padded convolutions, batched by equal chunk length."""
    def forward(self, chunks):
        values = [None] * len(chunks)
        for length in sorted({len(c) for c in chunks}):
            ids = [i for i, c in enumerate(chunks) if len(c) == length]
            x = F.silu(self.projection(torch.stack([chunks[i] for i in ids])))
            sums = self.tcn(x.transpose(1, 2)).sum(-1)
            for j, i in enumerate(ids):
                values[i] = sums[j]
        return torch.stack(values).sum(0) / sum(len(c) for c in chunks)


def batch_context_encoders(model):
    # Preserve every existing tensor and RNG state; only change forward dispatch.
    for name in ('qx', 'qz'):
        if hasattr(model, name):
            getattr(model, name).__class__ = BatchedTemporalContextEncoder
    return model


class MomentOnlyAdapter(nn.Module):
    def __init__(self, base, stats, mode):
        super().__init__()
        if mode not in ('fixed_gate', 'gate_only', 'moments'):
            raise ValueError(mode)
        self.base = freeze(base)
        self.mode, self.history_bins = mode, 100
        self.calibration = ObservationCalibration(stats['neural_mean'], stats['neural_std'])
        self._context_latents = {}
        if mode == 'fixed_gate':
            self.logit = nn.Parameter(torch.tensor(2.))
        elif mode == 'gate_only':
            self.qx, self.qz = TemporalContextEncoder(96, 32), TemporalContextEncoder(16, 32)
            self.head = nn.Sequential(nn.Linear(322, 32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.constant_(self.head[-1].bias, 2.)

    def normalize_source(self, x):
        return (x-self.calibration.source_mean)/self.calibration.source_std

    initial_latents = BenchmarkAER.initial_latents

    def load_state_dict(self, *args, **kwargs):
        self._context_latents.clear()
        return super().load_state_dict(*args, **kwargs)

    def _apply(self, fn, recurse=True):
        if hasattr(self, '_context_latents'):
            self._context_latents.clear()
        return super()._apply(fn, recurse=recurse)

    def infer(self, reference, target):
        if type(target) is not NeuralContext:
            raise TypeError('Neural-only target context required')
        tm, ts = moments(target)
        if self.mode == 'moments':
            alpha = tm.new_ones(())
        elif self.mode == 'fixed_gate':
            alpha = self.logit.sigmoid()
        else:
            if type(reference) is not NeuralContext:
                raise TypeError('Neural-only source reference required')
            rm, rs = moments(reference)
            cx = relative(self.qx([self.normalize_source(x) for x in target.chunks]),
                          self.qx([self.normalize_source(x) for x in reference.chunks]))
            cz = relative(self.qz(self.initial_latents(target)), self.qz(self.initial_latents(reference)))
            alpha = self.head(torch.cat((cx, cz, self.calibration.explicit_stats(tm, ts, rm, rs))))[0].sigmoid()
        return MomentParameters(tm, ts, alpha)

    def predict(self, raw, p):
        x = self.calibration(raw, p.mean, p.std, p.alpha_o)
        return self.base.velocity_decoder(self.base.encoder(x)[:, -1])

    def parameter_penalty(self, p):
        c = self.calibration
        mean = (1-p.alpha_o)*c.source_mean + p.alpha_o*p.mean
        std = ((1-p.alpha_o)*c.source_std.log()+p.alpha_o*p.std.log()).exp().clamp_min(1e-8)
        return (((c.source_std/std)-1).square().sum()+((c.source_mean-mean)/std).square().sum())/96
