"""Small context-conditioned adapters around the unchanged reaching checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.reaching_phasec import NeuralContext


def freeze(module: nn.Module) -> nn.Module:
    module.requires_grad_(False)
    module.eval()
    return module


def trainable_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class TemporalContextEncoder(nn.Module):
    def __init__(self, input_dim: int, width: int = 32) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, width)
        self.tcn = nn.Sequential(nn.Conv1d(width, width, 5, padding=2, groups=width),
                                 nn.SiLU(), nn.Conv1d(width, width, 1), nn.SiLU())

    def forward(self, chunks: Sequence[torch.Tensor]) -> torch.Tensor:
        values = []
        for chunk in chunks:
            x = F.silu(self.projection(chunk)).T[None]
            values.append(self.tcn(x).squeeze(0).sum(-1))
        return torch.stack(values).sum(0) / sum(len(c) for c in chunks)


def relative(target: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    delta = target - reference
    return torch.cat((delta, delta.abs()), dim=-1)


def moments(context: NeuralContext) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.cat(context.chunks)
    mean = values.mean(0)
    std = values.std(0, unbiased=False)
    # Preserve the existing loader convention for a constant electrode.
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    return mean, std


class ObservationCalibration(nn.Module):
    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__()
        self.register_buffer('source_mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('source_std', torch.as_tensor(std, dtype=torch.float32))

    def forward(self, raw: torch.Tensor, target_mean: torch.Tensor,
                target_std: torch.Tensor, alpha: torch.Tensor | float) -> torch.Tensor:
        mean = (1 - alpha) * self.source_mean + alpha * target_mean
        log_std = (1 - alpha) * self.source_std.log() + alpha * target_std.log()
        return (raw - mean) / log_std.exp().clamp_min(1e-8)

    def explicit_stats(self, tm: torch.Tensor, ts: torch.Tensor,
                       rm: torch.Tensor, rs: torch.Tensor) -> torch.Tensor:
        # Fixed source scales; no validation/test-fitted feature transform.
        dm = (tm - rm) / self.source_std
        ds = ts.log() - rs.log()
        return torch.cat((dm, ds, dm.mean()[None], ds.mean()[None]))


@dataclass
class OEParameters:
    mean: torch.Tensor
    std: torch.Tensor
    alpha_o: torch.Tensor
    alpha_e: torch.Tensor
    a_e: torch.Tensor
    cx: torch.Tensor
    cz: torch.Tensor


class ContextOE(nn.Module):
    def __init__(self, base: nn.Module, stats: dict, rank: int = 4,
                 width: int = 32, hidden: int = 32, *, use_o: bool = True,
                 use_e: bool = True, gates: bool = True) -> None:
        super().__init__()
        self.base = freeze(base)
        self.calibration = ObservationCalibration(stats['neural_mean'], stats['neural_std'])
        self.qx = TemporalContextEncoder(96, width)
        self.qz = TemporalContextEncoder(16, width)
        self.head = nn.Sequential(nn.Linear(4 * width + 194, hidden), nn.SiLU(),
                                  nn.Linear(hidden, rank + 2))
        self.u = nn.Parameter(torch.randn(16, rank) * .05)
        self.v = nn.Parameter(torch.randn(16, rank) * .05)
        self.rank, self.use_o, self.use_e, self.gates = rank, use_o, use_e, gates
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].bias[0] = 2.
            self.head[-1].bias[1] = -2.

    def normalize_source(self, x: torch.Tensor) -> torch.Tensor:
        c = self.calibration
        return (x - c.source_mean) / c.source_std

    def initial_latents(self, context: NeuralContext) -> list[torch.Tensor]:
        # Separate recurrent states across chunks; no invented transitions.
        with torch.no_grad():
            return [self.base.encoder(self.normalize_source(x)[None])[0, 99:]
                    for x in context.chunks]

    def infer(self, reference: NeuralContext, target: NeuralContext) -> OEParameters:
        rm, rs = moments(reference)
        tm, ts = moments(target)
        cx = relative(self.qx([self.normalize_source(x) for x in target.chunks]),
                      self.qx([self.normalize_source(x) for x in reference.chunks]))
        cz = relative(self.qz(self.initial_latents(target)),
                      self.qz(self.initial_latents(reference)))
        explicit = self.calibration.explicit_stats(tm, ts, rm, rs)
        outputs = self.head(torch.cat((cx, cz, explicit)))
        alpha_o = outputs[0].sigmoid() if self.gates else outputs.new_tensor(1.)
        alpha_e = outputs[1].sigmoid() if self.gates else outputs.new_tensor(1.)
        if not self.use_o:
            alpha_o = alpha_o * 0
        if not self.use_e:
            alpha_e = alpha_e * 0
        return OEParameters(tm, ts, alpha_o, alpha_e, outputs[2:], cx, cz)

    def adapt_latent(self, z: torch.Tensor, p: OEParameters) -> torch.Tensor:
        return z + p.alpha_e * ((z @ self.v) * p.a_e) @ self.u.T

    def encode(self, raw: torch.Tensor, p: OEParameters) -> torch.Tensor:
        x = self.calibration(raw, p.mean, p.std, p.alpha_o)
        return self.adapt_latent(self.base.encoder(x), p)

    def context_latents(self, c: NeuralContext, p: OEParameters) -> list[torch.Tensor]:
        return [self.encode(x[None], p)[0, 99:] for x in c.chunks]

    def minimal_loss(self, p: OEParameters) -> torch.Tensor:
        return p.alpha_o.abs() + p.alpha_e.abs() + p.a_e.square().mean()


class FunctionBasis(nn.Module):
    """Callable affine functions in increment units, not parameter-space PCs."""
    def __init__(self, mean: torch.Tensor, basis: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer('mean', mean)       # [17,16], last row is bias
        self.register_buffer('basis', basis)     # [K,17,16]

    @property
    def rank(self) -> int:
        return len(self.basis)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        weight = self.mean + torch.einsum('k,kij->ij', a, self.basis)
        return z @ weight[:-1] + weight[-1]

    @classmethod
    def fit(cls, states: torch.Tensor, corrections: torch.Tensor,
            rank: int, ridge: float = 1e-6) -> tuple['FunctionBasis', torch.Tensor, dict]:
        # SVD is on evaluated function outputs [session,state*latent].
        n, points, dim = corrections.shape
        if rank >= n:
            raise ValueError('Function rank must be less than meta-train session count')
        values = corrections.double().reshape(n, -1)
        mean = values.mean(0)
        centered = values - mean
        u, singular, vt = torch.linalg.svd(centered, full_matrices=False)
        for k in range(rank):
            pivot = vt[k].abs().argmax()
            sign = vt[k, pivot].sign()
            vt[k] *= sign
            u[:, k] *= sign
        coefficient_scale = singular[:rank] / max(n - 1, 1) ** .5
        function_basis = vt[:rank] * coefficient_scale[:, None]
        coefficients = u[:, :rank] * max(n - 1, 1) ** .5
        design = torch.cat((states.double(), torch.ones(points, 1, device=states.device)), 1)
        target = torch.cat((mean[None], function_basis), 0).reshape(rank + 1, points, dim)
        gram = design.T @ design + ridge * torch.eye(dim + 1, device=states.device, dtype=torch.double)
        weights = torch.linalg.solve(gram, torch.einsum('ni,knj->kij', design, target))
        fitted = torch.einsum('ni,kij->knj', design, weights)
        info = dict(function_variance_retained=float(singular[:rank].square().sum() /
                                                     singular.square().sum().clamp_min(1e-30)),
                    callable_distillation_rmse=float((fitted - target).square().mean().sqrt()),
                    function_svd_only=True, basis_type='linear')
        return cls(weights[0].float(), weights[1:].float()), coefficients.float(), info


def predict_flow(flow: Callable, z: torch.Tensor,
                 horizons: Sequence[int]) -> torch.Tensor:
    states = {0: z}
    value = z
    for step in range(1, max(horizons) + 1):
        value = flow(value)
        if step in horizons:
            states[step] = value
    return torch.stack([states[h] for h in horizons], 1)


def flow_diagnostics(chunks: Sequence[torch.Tensor], flow: nn.Module,
                     decoder: nn.Module, stride: int = 16) -> torch.Tensor:
    features = []
    for horizon in (16, 32, 64):
        z = torch.cat([c[:-horizon:stride] for c in chunks if len(c) > horizon])
        future = torch.cat([c[horizon::stride] for c in chunks if len(c) > horizon])
        predicted = predict_flow(flow, z, [horizon])[:, 0]
        delta, truth = predicted - z, future - z
        rmse_f = (predicted - future).square().mean().sqrt()
        rmse_i = truth.square().mean().sqrt()
        gain = (rmse_i - rmse_f) / rmse_i.clamp_min(1e-8)
        ratio = delta.norm(dim=-1).mean() / truth.norm(dim=-1).mean().clamp_min(1e-8)
        cosine = F.cosine_similarity(delta, truth, dim=-1, eps=1e-8).mean()
        wd = decoder.weight
        sensitive = F.cosine_similarity(delta @ wd.T, truth @ wd.T, dim=-1, eps=1e-8).mean()
        features.extend((gain, ratio, cosine, sensitive, rmse_f, rmse_i))
    return torch.stack(features)


class ContextF(nn.Module):
    def __init__(self, basis: FunctionBasis, width: int = 32, hidden: int = 32,
                 features: str = 'full', gates: bool = True) -> None:
        super().__init__()
        self.basis = freeze(basis)
        self.features, self.gates = features, gates
        # Full diagnostics use four non-redundant relative metrics per horizon.
        indices = [] if features == 'none' else ([0, 6, 12] if features == 'gain'
                    else [i * 6 + j for i in range(3) for j in range(4)])
        self.register_buffer('feature_indices', torch.tensor(indices, dtype=torch.long))
        self.register_buffer('diagnostic_scale', torch.ones(len(indices)))
        self.head = nn.Sequential(nn.Linear(4 * width + 2 * len(indices), hidden), nn.SiLU(),
                                  nn.Linear(hidden, basis.rank + 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].bias[0] = -2.

    def infer(self, cx: torch.Tensor, cz: torch.Tensor,
              target_diag: torch.Tensor, reference_diag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        delta = (target_diag[self.feature_indices] - reference_diag[self.feature_indices])
        delta = delta / self.diagnostic_scale.clamp_min(1e-6)
        # Fixed source-relative units; scale is fit using meta-train only.
        output = self.head(torch.cat((cx, cz, delta, delta.abs())))
        gate = output[0].sigmoid() if self.gates else output.new_tensor(1.)
        return gate, output[1:]

    def flow(self, base: nn.Module, gate: torch.Tensor, a: torch.Tensor) -> Callable:
        return lambda z: base(z) + gate * self.basis(z, a)


class ConstantContextF(nn.Module):
    """Shared F coefficients isolate gains that do not require target-specific F inference."""
    def __init__(self, basis: FunctionBasis) -> None:
        super().__init__()
        self.basis = freeze(basis)
        self.coefficients = nn.Parameter(torch.zeros(basis.rank + 1))
        with torch.no_grad():
            self.coefficients[0] = -2.

    def infer(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.coefficients[0].sigmoid(), self.coefficients[1:]

    def flow(self, base: nn.Module, gate: torch.Tensor, a: torch.Tensor) -> Callable:
        return lambda z: base(z) + gate * self.basis(z, a)


class ContextGRU(nn.Module):
    """Input-projection modulation; no explicit latent transition or z context."""
    def __init__(self, base: nn.Module, stats: dict, dof: int,
                 width: int = 32, hidden: int = 32) -> None:
        super().__init__()
        self.base = freeze(base)
        self.calibration = ObservationCalibration(stats['neural_mean'], stats['neural_std'])
        self.qx = TemporalContextEncoder(96, width)
        self.qx_second = TemporalContextEncoder(96, width)
        self.head = nn.Sequential(nn.Linear(4 * width + 194, hidden), nn.SiLU(),
                                  nn.Linear(hidden, dof))
        self.rank = dof - 2
        self.u = nn.Parameter(torch.randn(64, self.rank) * .05)
        self.v = nn.Parameter(torch.randn(64, self.rank) * .05)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].bias[0] = 2.
            self.head[-1].bias[1] = -2.

    def infer(self, reference: NeuralContext, target: NeuralContext) -> OEParameters:
        cal = self.calibration
        ref = [(x - cal.source_mean) / cal.source_std for x in reference.chunks]
        tar = [(x - cal.source_mean) / cal.source_std for x in target.chunks]
        cx = relative(self.qx(tar), self.qx(ref))
        cz = relative(self.qx_second(tar), self.qx_second(ref))
        rm, rs = moments(reference)
        tm, ts = moments(target)
        value = self.head(torch.cat((cx, cz, cal.explicit_stats(tm, ts, rm, rs))))
        return OEParameters(tm, ts, value[0].sigmoid(), value[1].sigmoid(), value[2:], cx, cz)

    def forward(self, raw: torch.Tensor, p: OEParameters) -> torch.Tensor:
        x = self.calibration(raw, p.mean, p.std, p.alpha_o)
        enc = self.base.encoder
        projected = enc.projection[0](x)
        projected = projected + p.alpha_e * ((projected @ self.v) * p.a_e) @ self.u.T
        hidden, _ = enc.gru(F.silu(projected))
        state = enc.output_projection(hidden[:, 99])
        return self.base.decoder(state).reshape(len(x), self.base.future_steps + 1, 2)


def match_gru_budget(base: nn.Module, stats: dict, dof: int, shared_budget: int,
                     width: int = 32) -> tuple[ContextGRU, dict]:
    # Architecture-only match, independent of performance and held-out data.
    probe = ContextGRU(base, stats, dof, width, 1)
    n1 = trainable_count(probe)
    n2 = trainable_count(ContextGRU(base, stats, dof, width, 2))
    hidden = max(1, int(round((shared_budget - n1) / (n2 - n1) + 1)))
    result = ContextGRU(base, stats, dof, width, hidden)
    actual = trainable_count(result)
    if abs(actual / shared_budget - 1.) > .05:
        raise ValueError('Context-GRU shared parameter budget differs by more than 5%')
    return result, dict(shared_trainable_parameters=actual, proposed_shared_parameters=shared_budget,
                        target_specific_dof=dof, hidden_width=hidden,
                        empirical_neural_moment_values=192, parameter_ratio=actual / shared_budget)
