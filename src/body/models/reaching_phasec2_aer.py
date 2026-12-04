"""Small context codes reparameterize frozen encoder operators, without an E gate."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_context_adaptation import (
    ContextOE, OEParameters, ObservationCalibration, TemporalContextEncoder,
    freeze, moments, relative,
)


def vector_basis(dimension: int, count: int) -> nn.Parameter:
    value = torch.randn(dimension, count)
    return nn.Parameter(.1 * value / value.norm(dim=0, keepdim=True).clamp_min(1e-8))


class IndependentLowRankBasis(nn.Module):
    """Each direction has rank r; their context-weighted sum can have rank K*r."""
    def __init__(self, input_dim: int, output_dim: int, rank: int, count: int) -> None:
        super().__init__()
        self.rank, self.count = rank, count
        right = torch.randn(count, input_dim, rank)
        right = torch.linalg.qr(right, mode='reduced').Q
        left = torch.randn(count, output_dim, rank)
        left = .1 * left / left.flatten(1).norm(dim=1)[:, None, None]
        self.right, self.left = nn.Parameter(right), nn.Parameter(left)

    def directions(self) -> torch.Tensor:
        return self.left @ self.right.transpose(-1, -2)

    def matrix(self, code: torch.Tensor) -> torch.Tensor:
        if code.shape != (self.count,):
            raise ValueError('Incorrect independent-basis coefficient count')
        return torch.einsum('k,koi->oi', code, self.directions())


@dataclass
class AERParameters(OEParameters):
    operators: dict[str, torch.Tensor] | None = None


class AmortizedEncoderAdapter(ContextOE):
    """Initial registered AER-0/1/2/3/4 screen. Combination models are gated later."""
    def __init__(self, base: nn.Module, stats: dict, location: str, rank: int,
                 budget: int, width: int = 32, hidden: int = 32) -> None:
        nn.Module.__init__(self)
        if location not in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'):
            raise ValueError('Only the registered base locations are implemented')
        if budget not in (6, 12, 24) or (rank != 0 if location == 'AER0' else rank not in (2, 4, 8)):
            raise ValueError('Unregistered AER rank or output budget')
        self.base = freeze(base)
        enc = base.encoder
        if (enc.input_dim, enc.output_dim, enc.gru.input_size, enc.gru.hidden_size) != (96, 16, 64, 64):
            raise ValueError('AER requires the audited 96/64/64/16 source encoder')
        if enc.gru.num_layers != 1 or enc.gru.bidirectional:
            raise ValueError('Only the frozen single-layer unidirectional GRU is supported')
        self.location, self.rank, self.nominal_dof = location, rank, budget
        self.count, self.use_o, self.use_e, self.gates = budget - 1, True, True, True
        self.calibration = ObservationCalibration(stats['neural_mean'], stats['neural_std'])
        self.qx, self.qz = TemporalContextEncoder(96, width), TemporalContextEncoder(16, width)
        self.head = nn.Sequential(nn.Linear(4 * width + 194, hidden), nn.SiLU(), nn.Linear(hidden, budget))
        if location == 'AER0':
            self.gain_count = (self.count + 1) // 2
            self.bias_count = self.count - self.gain_count
            self.gain_basis = vector_basis(96, self.gain_count)
            self.bias_basis = vector_basis(96, self.bias_count)
        elif location == 'AER1':
            self.gain_count = (self.count + 2) // 3
            self.bias_count = self.count // 3
            self.mix_count = self.count - self.gain_count - self.bias_count
            self.gain_basis = vector_basis(96, self.gain_count)
            self.bias_basis = vector_basis(96, self.bias_count)
            self.mix_left = nn.Parameter(torch.linalg.qr(torch.randn(96, rank), mode='reduced').Q)
            self.mix_right = nn.Parameter(torch.linalg.qr(torch.randn(96, rank), mode='reduced').Q)
            self.mix_map = vector_basis(rank, self.mix_count)
        else:
            dimensions = {'AER2': (96, 64), 'AER3': (64, 192), 'AER4': (64, 192)}
            self.correction = IndependentLowRankBasis(*dimensions[location], rank, self.count)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].bias[0] = 2.

    def operators(self, code: torch.Tensor) -> dict[str, torch.Tensor]:
        if code.shape != (self.count,):
            raise ValueError('The context output budget changed')
        eye = torch.eye(96, device=code.device, dtype=code.dtype)
        diagonal, mixing, bias = code.new_zeros(96), code.new_zeros(96, 96), code.new_zeros(96)
        extra = {}
        if self.location in ('AER0', 'AER1'):
            diagonal = self.gain_basis @ code[:self.gain_count]
            bias = self.bias_basis @ code[-self.bias_count:]
            if self.location == 'AER1':
                mix_code = code[self.gain_count:self.gain_count+self.mix_count]
                weights = self.mix_map @ mix_code
                mixing = (self.mix_left * weights[None]) @ self.mix_right.T
                extra['mixing_weights'] = weights
        else:
            key = {'AER2': 'projection', 'AER3': 'weight_ih_l0', 'AER4': 'weight_hh_l0'}[self.location]
            extra[key] = self.correction.matrix(code)
        return dict(M=eye + torch.diag(diagonal) + mixing, diagonal=diagonal,
                    mixing=mixing, bias=bias, **extra)

    def infer(self, reference: NeuralContext, target: NeuralContext) -> AERParameters:
        rm, rs = moments(reference)
        tm, ts = moments(target)
        cx = relative(self.qx([self.normalize_source(x) for x in target.chunks]),
                      self.qx([self.normalize_source(x) for x in reference.chunks]))
        cz = relative(self.qz(self.initial_latents(target)), self.qz(self.initial_latents(reference)))
        output = self.head(torch.cat((cx, cz, self.calibration.explicit_stats(tm, ts, rm, rs))))
        return AERParameters(tm, ts, output[0].sigmoid(), output.new_ones(()), output[1:],
                             cx, cz, self.operators(output[1:]))

    def representation(self, raw: torch.Tensor, p: AERParameters, *, layer: str = 'state') -> torch.Tensor:
        if raw.ndim != 3 or raw.shape[-1] != 96 or p.operators is None:
            raise ValueError('Expected raw [batch,time,96] windows and inferred AER operators')
        enc, op = self.base.encoder, p.operators
        x = self.calibration(raw, p.mean, p.std, p.alpha_o)
        if self.location == 'AER0':
            x = x * (1 + op['diagonal']) + op['bias']
        elif self.location == 'AER1':
            x = x * (1 + op['diagonal']) + ((x @ self.mix_right) * op['mixing_weights']) @ self.mix_left.T + op['bias']
        weight = enc.projection[0].weight
        if 'projection' in op:
            weight = weight + op['projection']
        projected = enc.projection[1](F.linear(x, weight, enc.projection[0].bias))
        parameters = {name: getattr(enc.gru, name) + op[name]
                      for name in ('weight_ih_l0', 'weight_hh_l0') if name in op}
        if parameters:
            try:
                hidden, _ = functional_call(enc.gru, parameters, (projected,))
            finally:
                # Clear cuDNN's cached context-specific weights/autograd graph.
                enc.gru._update_flat_weights()
        else:
            hidden, _ = enc.gru(projected)
        if layer == 'hidden':
            return hidden
        if layer != 'state':
            raise ValueError(layer)
        return enc.output_projection(hidden)

    def encode(self, raw: torch.Tensor, p: AERParameters) -> torch.Tensor:
        return self.representation(raw, p)

    def effective_channel(self, p: AERParameters) -> tuple[torch.Tensor, torch.Tensor]:
        c, op = self.calibration, p.operators
        mean = (1-p.alpha_o) * c.source_mean + p.alpha_o * p.mean
        std = ((1-p.alpha_o) * c.source_std.log() + p.alpha_o * p.std.log()).exp().clamp_min(1e-8)
        scale, shift = c.source_std / std, (c.source_mean-mean) / std
        return op['M'] * scale[None], op['bias'] + op['M'] @ shift

    def parameter_penalty(self, p: AERParameters) -> torch.Tensor:
        matrix, bias = self.effective_channel(p)
        result = ((matrix - torch.eye(96, device=matrix.device)).square().sum() + bias.square().sum()) / (96 + 1e-8)
        enc = self.base.encoder
        for name, original in [('projection', enc.projection[0].weight),
                               ('weight_ih_l0', enc.gru.weight_ih_l0),
                               ('weight_hh_l0', enc.gru.weight_hh_l0)]:
            if name in p.operators:
                result = result + p.operators[name].square().sum() / (original.square().sum() + 1e-8)
        return result

    def channel_penalties(self, p: AERParameters) -> tuple[torch.Tensor, torch.Tensor]:
        return p.operators['diagonal'].square().sum(), p.operators['mixing'].square().sum()

    def coefficient_groups(self, p: AERParameters) -> dict[str, torch.Tensor]:
        if self.location == 'AER0':
            return dict(channel=p.a_e, channel_gain=p.a_e[:self.gain_count],
                        channel_bias=p.a_e[self.gain_count:])
        if self.location == 'AER1':
            return dict(channel=p.a_e, channel_gain=p.a_e[:self.gain_count],
                        channel_mixing=p.a_e[self.gain_count:self.gain_count+self.mix_count],
                        channel_bias=p.a_e[-self.bias_count:])
        return {{'AER2': 'projection', 'AER3': 'W_ih', 'AER4': 'W_hh'}[self.location]: p.a_e}

    @torch.no_grad()
    def modulation_audit(self) -> dict:
        zero = next(self.head.parameters()).new_zeros(self.count)
        directions = []
        for code in torch.eye(self.count, device=zero.device):
            op = self.operators(code)
            pieces = [(op['M'] - torch.eye(96, device=zero.device)).flatten(), op['bias']]
            pieces.extend(op[k].flatten() for k in ('projection', 'weight_ih_l0', 'weight_hh_l0') if k in op)
            directions.append(torch.cat(pieces))
        singular = torch.linalg.svdvals(torch.stack(directions).double())
        numerical_rank = int((singular > singular.max() * 1e-7).sum())
        partition = {k: v.numel() for k, v in self.coefficient_groups(AERParameters(
            zero, zero, zero.new_zeros(()), zero.new_ones(()), zero, zero, zero)).items()}
        return dict(location=self.location, learned_output_count=self.nominal_dof,
            current_active_output_count=self.nominal_dof, future_active_output_count=0,
            alpha_E_scale_redundancy=False, O_gate_count=1, E_coefficient_count=self.count,
            independent_E_direction_count=numerical_rank,
            effective_modulation_dimension_upper_bound=1+numerical_rank,
            direction_singular_values=singular.cpu().tolist(), coefficient_groups=partition,
            per_basis_rank=self.rank, low_rank_mixing_rank_bound=self.rank if self.location == 'AER1' else 0,
            aggregate_matrix_rank_upper_bound=(96 if self.location in ('AER0', 'AER1')
                else min(64, self.count*self.rank)),
            empirical_neural_moment_values=192,
            frozen_base_parameters=sum(p.numel() for p in self.base.parameters()),
            shared_adapter_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad))
