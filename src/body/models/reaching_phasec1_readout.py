"""Analysis-only readout controls; never part of primary E architecture selection."""
from __future__ import annotations

import copy

import torch
from torch import nn

from src.body.models.reaching_context_adaptation import freeze
from src.body.models.reaching_phasec1_encoder import SharedRightCorrection


class ContextReadoutCorrection(nn.Module):
    def __init__(self, decoder: nn.Linear) -> None:
        super().__init__()
        if decoder.in_features != 16 or decoder.out_features != 2:
            raise ValueError('Expected the unchanged 16-state velocity interface')
        self.decoder = freeze(copy.deepcopy(decoder))
        self.head = nn.Sequential(nn.Linear(322, 32), nn.SiLU(), nn.Linear(32, 4))
        self.correction = SharedRightCorrection(16, 2, 1, 2)
        self.bias_basis = nn.Parameter(torch.eye(2) * .1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def coefficients(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape != (322,):
            raise ValueError('Readout context features must be the frozen 322-vector')
        return self.head(features)

    def forward(self, state: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        if coefficients.shape != (4,):
            raise ValueError('The readout diagnostic has exactly four coefficients')
        return self.decoder(state) + self.correction(state, coefficients[:2]) + self.bias_basis @ coefficients[2:]


@torch.no_grad()
def fit_target_ridge(state: torch.Tensor, truth: torch.Tensor, regularization: float,
                     *, role: str) -> dict[str, torch.Tensor]:
    if role != 'target_train':
        raise PermissionError('Supervised D oracle fitting is restricted to target train')
    if state.ndim != 2 or truth.shape != (len(state), 2) or state.shape[1] != 16 or regularization <= 0:
        raise ValueError('Invalid target ridge data or regularization')
    x, y = state.double(), truth.double()
    mean, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-8)
    design = torch.cat(((x - mean) / scale, x.new_ones(len(x), 1)), 1)
    penalty = torch.eye(design.shape[1], device=x.device, dtype=x.dtype) * regularization
    penalty[-1, -1] = 0.
    weights = torch.linalg.solve(design.T @ design / len(x) + penalty, design.T @ y / len(x))
    return dict(mean=mean, scale=scale, weights=weights)


def predict_target_ridge(state: torch.Tensor, fit: dict[str, torch.Tensor]) -> torch.Tensor:
    x = (state.double() - fit['mean']) / fit['scale']
    return torch.cat((x, x.new_ones(len(x), 1)), 1) @ fit['weights']
