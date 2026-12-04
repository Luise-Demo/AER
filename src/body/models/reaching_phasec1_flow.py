"""Frozen-E flow reintegration with explicit adaptation-horizon boundaries."""
from __future__ import annotations

from typing import Sequence
import torch
from torch import nn
from torch.nn import functional as F

from src.body.models.reaching_context_adaptation import (
    FunctionBasis, TemporalContextEncoder, freeze, predict_flow, relative,
)


def track_horizons(track: str) -> list[int]:
    if track not in ('main', 'cross'):
        raise ValueError(track)
    return [16, 32, 64] if track == 'main' else [16, 32]


def selection_horizons(track: str) -> list[int]:
    return [32, 64] if track == 'main' else track_horizons(track)


def behavior_loss(predicted: torch.Tensor, truth: torch.Tensor, track: str) -> torch.Tensor:
    if predicted.shape != truth.shape or predicted.shape[1] != len(track_horizons(track)):
        raise ValueError('Behavior arrays must contain only the declared ordered horizons')
    if track == 'main':
        return F.mse_loss(predicted[:, 1:], truth[:, 1:]) + .1 * F.mse_loss(predicted[:, :1], truth[:, :1])
    return F.mse_loss(predicted, truth)


def oracle_loss(flow: nn.Module, decoder: nn.Module, batch: dict,
                track: str, teacher_weight: float = .1) -> torch.Tensor:
    predicted = predict_flow(flow, batch['z'], track_horizons(track))
    return behavior_loss(decoder(predicted), batch['y'], track) + teacher_weight * F.mse_loss(predicted, batch['teacher'])


@torch.no_grad()
def neural_flow_features(chunks: Sequence[torch.Tensor], flow: nn.Module,
                         decoder: nn.Module, track: str, stride: int = 16) -> torch.Tensor:
    features = []
    for horizon in track_horizons(track):
        valid = [c for c in chunks if len(c) > horizon]
        if not valid:
            raise ValueError('Context has no valid within-chunk transitions')
        z = torch.cat([c[:-horizon:stride] for c in valid])
        teacher = torch.cat([c[horizon::stride] for c in valid])
        predicted = predict_flow(flow, z, [horizon])[:, 0]
        delta, truth = predicted - z, teacher - z
        persistence_rmse = truth.square().mean().sqrt().clamp_min(1e-8)
        gain = (persistence_rmse - (predicted - teacher).square().mean().sqrt()) / persistence_rmse
        ratio = delta.norm(dim=-1).mean() / truth.norm(dim=-1).mean().clamp_min(1e-8)
        cosine = F.cosine_similarity(delta, truth, dim=-1, eps=1e-8).mean()
        sensitive = F.cosine_similarity(delta @ decoder.weight.T, truth @ decoder.weight.T, dim=-1, eps=1e-8).mean()
        features.extend((gain, ratio, cosine, sensitive))
    return torch.stack(features)


class ContextFlowAdapter(nn.Module):
    def __init__(self, basis: FunctionBasis, track: str, kind: str = 'context',
                 width: int = 32, hidden: int = 32) -> None:
        super().__init__()
        if kind not in ('context', 'gate', 'shared'):
            raise ValueError(kind)
        self.basis, self.track, self.kind = freeze(basis), track, kind
        diagnostic_dim = 4 * len(track_horizons(track))
        self.register_buffer('diagnostic_scale', torch.ones(diagnostic_dim))
        if kind == 'shared':
            self.coefficients = nn.Parameter(torch.zeros(basis.rank))
        else:
            self.qz = TemporalContextEncoder(16, width)
            self.head = nn.Sequential(nn.Linear(4 * width + 2 * diagnostic_dim, hidden),
                                      nn.SiLU(), nn.Linear(hidden, basis.rank + int(kind == 'gate')))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def infer(self, case: dict, reference_chunks: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.kind == 'shared':
            return self.coefficients.new_ones(()), self.coefficients
        cz = relative(self.qz(case['chunks']), self.qz(reference_chunks))
        diagnostics = case['diagnostic_delta'] / self.diagnostic_scale.clamp_min(1e-6)
        output = self.head(torch.cat((case['cx'], cz, diagnostics, diagnostics.abs())))
        if self.kind == 'gate':
            return output[0].sigmoid(), output[1:]
        return output.new_ones(()), output

    def flow(self, base: nn.Module, gate: torch.Tensor, coefficients: torch.Tensor):
        return lambda z: base(z) + gate * self.basis(z, coefficients)


def normalized_function_loss(basis: FunctionBasis, gate: torch.Tensor, coefficients: torch.Tensor,
                             bank: torch.Tensor, target: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (gate * basis(bank, coefficients) - target).square().mean() / scale.square().clamp_min(1e-8)
