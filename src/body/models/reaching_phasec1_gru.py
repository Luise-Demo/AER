"""Phase C.1 controls for the actual two Context-GRU adaptation paths."""
from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_context_adaptation import (
    ContextGRU, OEParameters, moments, relative,
)


def knockout(p: OEParameters, path: str) -> OEParameters:
    """Disable paths after one shared context inference; do not recompute the head."""
    if path not in ('full', 'minus_observation', 'minus_projection', 'both_off'):
        raise ValueError(path)
    return replace(p,
        alpha_o=p.alpha_o * 0 if path in ('minus_observation', 'both_off') else p.alpha_o,
        alpha_e=p.alpha_e * 0 if path in ('minus_projection', 'both_off') else p.alpha_e)


class RestrictedContextGRU(ContextGRU):
    """Full is tensor-compatible with Phase C; restrictions have no dead outputs."""
    def __init__(self, base: nn.Module, stats: dict, dof: int = 11,
                 path: str = 'full', width: int = 32, hidden: int = 38) -> None:
        if path not in ('full', 'projection_only', 'observation_only'):
            raise ValueError(path)
        super().__init__(base, stats, dof, width, hidden)
        self.path, self.nominal_dof = path, dof
        projection_dim = base.encoder.projection[0].out_features
        rank = dof - 2 if path == 'full' else dof - 1
        if path == 'observation_only':
            rank = 0
        if rank != self.rank or projection_dim != 64:
            self.u = nn.Parameter(torch.randn(projection_dim, rank) * .05)
            self.v = nn.Parameter(torch.randn(projection_dim, rank) * .05)
        self.rank = rank
        if path == 'observation_only':
            self.u.requires_grad_(False); self.v.requires_grad_(False)
            self.head[-1] = nn.Linear(hidden, 1)
            nn.init.zeros_(self.head[-1].weight)
            nn.init.constant_(self.head[-1].bias, 2.)
            self.nominal_dof = 1
        elif path == 'projection_only':
            with torch.no_grad():
                self.head[-1].bias.zero_(); self.head[-1].bias[0] = -2.

    def infer(self, reference: NeuralContext, target: NeuralContext) -> OEParameters:
        if self.path == 'full':
            return super().infer(reference, target)
        cal = self.calibration
        ref = [(x - cal.source_mean) / cal.source_std for x in reference.chunks]
        tar = [(x - cal.source_mean) / cal.source_std for x in target.chunks]
        cx = relative(self.qx(tar), self.qx(ref))
        cz = relative(self.qx_second(tar), self.qx_second(ref))
        rm, rs = moments(reference); tm, ts = moments(target)
        values = self.head(torch.cat((cx, cz, cal.explicit_stats(tm, ts, rm, rs))))
        zero = values.new_zeros(())
        if self.path == 'observation_only':
            return OEParameters(tm, ts, values[0].sigmoid(), zero, values.new_zeros(0), cx, cz)
        return OEParameters(tm, ts, zero, values[0].sigmoid(), values[1:], cx, cz)

    def representation(self, raw: torch.Tensor, p: OEParameters,
                       *, layer: str = 'hidden') -> torch.Tensor:
        x = self.calibration(raw, p.mean, p.std, p.alpha_o)
        enc = self.base.encoder
        projected = enc.projection[0](x)
        if self.path != 'observation_only':
            projected = projected + p.alpha_e * ((projected @ self.v) * p.a_e) @ self.u.T
        hidden, _ = enc.gru(F.silu(projected))
        if layer == 'hidden':
            return hidden
        if layer == 'state':
            return enc.output_projection(hidden)
        raise ValueError(layer)

    def forward(self, raw: torch.Tensor, p: OEParameters) -> torch.Tensor:
        state = self.base.encoder.output_projection(self.representation(raw, p, layer='hidden')[:, 99])
        return self.base.decoder(state).reshape(len(raw), self.base.future_steps + 1, 2)


def objective_horizons(name: str) -> list[int]:
    return {'current': [0], 'h128': [32], 'h256': [64], 'h128_h256': [32, 64],
            'h64_h128_h256': [16, 32, 64], 'dense': list(range(97)),
            'phaseC_matched': [16, 32, 64], 'cross_horizon': [16, 32]}[name]


def objective_loss(prediction: torch.Tensor, truth: torch.Tensor, name: str) -> torch.Tensor:
    if name == 'phaseC_matched':
        return F.mse_loss(prediction[:, [32, 64]], truth[:, [32, 64]]) + .1 * F.mse_loss(
            prediction[:, 16], truth[:, 16])
    horizons = objective_horizons(name)
    return F.mse_loss(prediction[:, horizons], truth[:, horizons])
