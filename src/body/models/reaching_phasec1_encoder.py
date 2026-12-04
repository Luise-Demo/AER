"""Budgeted E1–E6 corrections inside the frozen predictive-state encoder."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_context_adaptation import (
    ContextOE, OEParameters, ObservationCalibration, TemporalContextEncoder,
    freeze, moments, relative,
)


class SharedRightCorrection(nn.Module):
    """Independent coefficients with aggregate matrix rank bounded by rank."""
    def __init__(self, input_dim: int, output_dim: int, rank: int, count: int) -> None:
        super().__init__()
        if not 1 <= rank <= min(input_dim, output_dim) or not 1 <= count <= output_dim * rank:
            raise ValueError('Invalid matrix rank or coefficient count')
        self.rank, self.count = rank, count
        self.right = nn.Parameter(torch.empty(input_dim, rank))
        nn.init.orthogonal_(self.right)
        left = torch.randn(count, output_dim, rank)
        left = .1 * left / left.flatten(1).norm(dim=1)[:, None, None]
        self.left = nn.Parameter(left)

    def matrix(self, coefficients: torch.Tensor) -> torch.Tensor:
        return torch.einsum('k,kdr->dr', coefficients, self.left) @ self.right.T

    def forward(self, x: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        left = torch.einsum('k,kdr->dr', coefficients, self.left)
        return (x @ self.right) @ left.T

    def directions(self) -> torch.Tensor:
        return (self.left @ self.right.T).flatten(1)


def coefficient_partition(location: str, count: int) -> tuple[int, int, int]:
    """Return matrix, bias/translation and diagonal coefficient counts."""
    if location in ('E1', 'E3'):
        matrix = math.ceil(2 * count / 3)
        return matrix, count - matrix, 0
    if location == 'E6':
        vector = count // 3
        return count - 2 * vector, vector, vector
    if location in ('E2', 'E4', 'E5'):
        return count, 0, 0
    raise ValueError(f'Unknown encoder adapter location: {location}')


@dataclass
class EncoderParameters(OEParameters):
    center: torch.Tensor | None = None


class ContextEncoderAdapter(ContextOE):
    """Reuse old Cx+Cz semantics; leave E0, F0 and D0 tensors immutable."""
    def __init__(self, base: nn.Module, stats: dict, location: str, rank: int,
                 budget: int, use_o: bool = True, width: int = 32, hidden: int = 32) -> None:
        nn.Module.__init__(self)
        if budget not in (6, 11) or rank not in (2, 4, 8):
            raise ValueError('The declared E screen requires budgets 6/11 and ranks 2/4/8')
        self.base = freeze(base)
        enc = base.encoder
        if enc.input_dim != 96 or enc.output_dim != 16 or enc.gru.num_layers != 1 or enc.gru.bidirectional:
            raise ValueError('Expected the unchanged single-layer 96-input, 16-state source encoder')
        self.location, self.rank, self.nominal_dof = location, rank, budget
        self.use_o, self.use_e, self.gates = use_o, True, True
        self.calibration = ObservationCalibration(stats['neural_mean'], stats['neural_std'])
        self.qx, self.qz = TemporalContextEncoder(96, width), TemporalContextEncoder(16, width)
        self.head = nn.Sequential(nn.Linear(4 * width + 194, hidden), nn.SiLU(), nn.Linear(hidden, budget))
        self.count = budget - 1 - int(use_o)
        self.matrix_count, self.bias_count, self.diagonal_count = coefficient_partition(location, self.count)
        projection, hidden_dim = enc.gru.input_size, enc.gru.hidden_size
        dimensions = {'E1': (96, 96), 'E2': (96, projection), 'E3': (hidden_dim, hidden_dim),
                      'E4': (projection, 3 * hidden_dim), 'E5': (hidden_dim, 3 * hidden_dim), 'E6': (16, 16)}
        input_dim, output_dim = dimensions[location]
        self.correction = SharedRightCorrection(input_dim, output_dim, rank, self.matrix_count)
        self.bias_basis = self._vector_basis(output_dim, self.bias_count)
        self.diagonal_basis = self._vector_basis(output_dim, self.diagonal_count)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            if use_o:
                self.head[-1].bias[0] = 2.
            self.head[-1].bias[int(use_o)] = -2.

    @staticmethod
    def _vector_basis(dimension: int, count: int) -> nn.Parameter | None:
        if not count:
            return None
        value = torch.randn(dimension, count)
        return nn.Parameter(.1 * value / value.norm(dim=0, keepdim=True))

    def infer(self, reference: NeuralContext, target: NeuralContext) -> EncoderParameters:
        rm, rs = moments(reference)
        tm, ts = moments(target)
        cx = relative(self.qx([self.normalize_source(x) for x in target.chunks]),
                      self.qx([self.normalize_source(x) for x in reference.chunks]))
        cz = relative(self.qz(self.initial_latents(target)), self.qz(self.initial_latents(reference)))
        output = self.head(torch.cat((cx, cz, self.calibration.explicit_stats(tm, ts, rm, rs))))
        offset = int(self.use_o)
        p = EncoderParameters(tm, ts, output[0].sigmoid() if self.use_o else output.new_zeros(()),
                              output[offset].sigmoid(), output[offset + 1:], cx, cz)
        if self.location == 'E6':
            # The empirical center is not an additional learned output or gradient path.
            with torch.no_grad():
                states = [self.base.encoder(self.calibration(x[None], tm, ts, p.alpha_o))[0, 99:]
                          for x in target.chunks]
                p.center = torch.cat(states).mean(0).detach()
        return p

    def _parts(self, p: EncoderParameters) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a, b = self.matrix_count, self.matrix_count + self.bias_count
        if p.a_e.shape != (self.count,):
            raise ValueError('Context coefficient shape changed')
        return p.a_e[:a], p.a_e[a:b], p.a_e[b:]

    def _affine(self, x: torch.Tensor, p: EncoderParameters) -> torch.Tensor:
        matrix, bias, diagonal = self._parts(p)
        centered = x
        if self.location == 'E6':
            if p.center is None or p.center.shape != (16,):
                raise ValueError('E6 requires a neural-only context center')
            centered = x - p.center
        delta = self.correction(centered, matrix)
        if self.bias_basis is not None:
            delta = delta + self.bias_basis @ bias
        if self.diagonal_basis is not None:
            delta = delta + centered * (self.diagonal_basis @ diagonal)
        return x + p.alpha_e * delta

    def representation(self, raw: torch.Tensor, p: EncoderParameters,
                       *, layer: str = 'state') -> torch.Tensor:
        if raw.ndim != 3 or raw.shape[-1] != 96:
            raise ValueError('Expected raw neural sequence [batch,time,96]')
        enc = self.base.encoder
        x = self.calibration(raw, p.mean, p.std, p.alpha_o)
        matrix, _, _ = self._parts(p)
        if self.location == 'E1':
            x = self._affine(x, p)
        projected = enc.projection[0](x)
        if self.location == 'E2':
            projected = projected + p.alpha_e * self.correction(x, matrix)
        projected = enc.projection[1](projected)
        if self.location in ('E4', 'E5'):
            name = 'weight_ih_l0' if self.location == 'E4' else 'weight_hh_l0'
            weight = getattr(enc.gru, name) + p.alpha_e * self.correction.matrix(matrix)
            hidden, _ = functional_call(enc.gru, {name: weight}, (projected,))
            # Rebind internal cached tensors after functional_call restores source parameters.
            # This also prevents retaining a previous context's autograd graph.
            enc.gru._update_flat_weights()
        else:
            hidden, _ = enc.gru(projected)
        if self.location == 'E3':
            hidden = self._affine(hidden, p)
        if layer == 'hidden':
            return hidden
        state = enc.output_projection(hidden)
        if self.location == 'E6':
            state = self._affine(state, p)
        if layer != 'state':
            raise ValueError(f'Unknown representation layer: {layer}')
        return state

    def encode(self, raw: torch.Tensor, p: EncoderParameters) -> torch.Tensor:
        return self.representation(raw, p)

    def adapt_latent(self, z: torch.Tensor, p: EncoderParameters) -> torch.Tensor:
        if self.location != 'E6':
            raise ValueError('Internal encoder corrections cannot be applied to an already constructed state')
        return self._affine(z, p)

    @torch.no_grad()
    def modulation_audit(self) -> dict:
        matrices = self.correction.directions()
        output, input_dim = self.correction.left.shape[1], self.correction.right.shape[0]
        directions = F.pad(matrices, (0, output))
        if self.bias_basis is not None:
            bias = F.pad(self.bias_basis.T, (output * input_dim, 0))
            directions = torch.cat((directions, bias))
        if self.diagonal_basis is not None:
            diagonal = torch.diag_embed(self.diagonal_basis.T).flatten(1)
            directions = torch.cat((directions, F.pad(diagonal, (0, output))))
        singular = torch.linalg.svdvals(directions.double())
        numerical_rank = int((singular > singular.max() * 1e-7).sum())
        return dict(location=self.location, matrix_rank_bound=self.rank,
            learned_output_count=self.nominal_dof, current_active_output_count=self.nominal_dof,
            effective_modulation_dimension_upper_bound=self.nominal_dof - 1,
            E_coefficient_count=self.count, independent_E_direction_count=numerical_rank,
            direction_singular_values=singular.cpu().tolist(), alpha_E_scale_redundancy=True,
            coefficient_partition=dict(matrix=self.matrix_count, bias=self.bias_count, diagonal=self.diagonal_count),
            empirical_neural_moment_values=192, empirical_latent_center_values=16 if self.location == 'E6' else 0,
            frozen_base_parameters=sum(p.numel() for p in self.base.parameters()),
            shared_adapter_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad))
