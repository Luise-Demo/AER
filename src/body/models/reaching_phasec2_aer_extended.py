"""Post-gate rank8 combinations and the registered full-encoder capacity control."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from src.body.models.reaching_context_adaptation import (
    ObservationCalibration, TemporalContextEncoder, freeze,
)
from src.body.models.reaching_phasec2_aer import (
    AmortizedEncoderAdapter, AERParameters, IndependentLowRankBasis, vector_basis,
)


def initialize_common(model: nn.Module, base: nn.Module, stats: dict, location: str,
                      rank: int, budget: int, width: int, hidden: int) -> None:
    nn.Module.__init__(model)
    model.base = freeze(base)
    enc = base.encoder
    if (enc.input_dim, enc.output_dim, enc.gru.input_size, enc.gru.hidden_size) != (96, 16, 64, 64):
        raise ValueError('Require the audited96/64/64/16 encoder')
    if enc.gru.num_layers != 1 or enc.gru.bidirectional:
        raise ValueError('Require one causal GRU layer')
    model.location, model.rank, model.nominal_dof = location, rank, budget
    model.count, model.use_o, model.use_e, model.gates = budget-1, True, True, True
    model.calibration = ObservationCalibration(stats['neural_mean'], stats['neural_std'])
    model.qx, model.qz = TemporalContextEncoder(96, width), TemporalContextEncoder(16, width)
    model.head = nn.Sequential(nn.Linear(4*width+194, hidden), nn.SiLU(), nn.Linear(hidden, budget))
    nn.init.zeros_(model.head[-1].weight)
    nn.init.zeros_(model.head[-1].bias)
    with torch.no_grad():
        model.head[-1].bias[0] = 2.


class CombinedEncoderAdapter(AmortizedEncoderAdapter):
    def __init__(self, base: nn.Module, stats: dict, arm: dict, width: int, hidden: int) -> None:
        location, rank, budget = (arm[k] for k in ('location', 'rank', 'dof'))
        if location not in ('AER5', 'AER6') or rank != 8 or budget not in (6, 12, 24):
            raise ValueError('Only the actual gate-selected rank8 combinations are registered')
        initialize_common(self, base, stats, location, rank, budget, width, hidden)
        self.code_mode = arm['code_mode']
        if (location == 'AER5' and self.code_mode != 'layer') or self.code_mode not in ('shared', 'layer'):
            raise ValueError('Unregistered combination code mode')
        if location == 'AER6' and arm['channel_kind'] != 'mixing':
            raise ValueError('The actual base gate selected mixing for AER6')
        names = ['projection', 'W_ih'] if location == 'AER5' else ['channel', 'projection', 'W_ih']
        self.slices = {}
        if self.code_mode == 'shared':
            self.slices = {name: slice(0, self.count) for name in names}
        else:
            sizes = [self.count//len(names)+(i < self.count % len(names)) for i in range(len(names))]
            start = 0
            for name, size in zip(names, sizes):
                self.slices[name] = slice(start, start+size)
                start += size
            assert start == self.count
        counts = {name: item.stop-item.start for name, item in self.slices.items()}
        self.projection_basis = IndependentLowRankBasis(96, 64, rank, counts['projection'])
        self.ih_basis = IndependentLowRankBasis(64, 192, rank, counts['W_ih'])
        if location == 'AER6':
            self.gain_basis, self.bias_basis = vector_basis(96, counts['channel']), vector_basis(96, counts['channel'])
            self.mix_left = nn.Parameter(torch.linalg.qr(torch.randn(96, rank), mode='reduced').Q)
            self.mix_right = nn.Parameter(torch.linalg.qr(torch.randn(96, rank), mode='reduced').Q)
            self.mix_map = vector_basis(rank, counts['channel'])

    def operators(self, code: torch.Tensor) -> dict[str, torch.Tensor]:
        if code.shape != (self.count,):
            raise ValueError('Incorrect registered combination output budget')
        diagonal, bias, mixing = code.new_zeros(96), code.new_zeros(96), code.new_zeros(96, 96)
        extra = {}
        if self.location == 'AER6':
            channel = code[self.slices['channel']]
            diagonal, bias = self.gain_basis@channel, self.bias_basis@channel
            weights = self.mix_map@channel
            mixing = (self.mix_left*weights[None])@self.mix_right.T
            extra['mixing_weights'] = weights
        return dict(M=torch.eye(96, device=code.device, dtype=code.dtype)+torch.diag(diagonal)+mixing,
            diagonal=diagonal, bias=bias, mixing=mixing,
            projection=self.projection_basis.matrix(code[self.slices['projection']]),
            weight_ih_l0=self.ih_basis.matrix(code[self.slices['W_ih']]), **extra)

    def representation(self, raw: torch.Tensor, p: AERParameters, *, layer: str = 'state') -> torch.Tensor:
        if raw.ndim != 3 or raw.shape[-1] != 96 or p.operators is None:
            raise ValueError('Require causal raw neural windows and inferred operators')
        enc, op = self.base.encoder, p.operators
        x = self.calibration(raw, p.mean, p.std, p.alpha_o)
        if self.location == 'AER6':
            x = x*(1+op['diagonal'])+((x@self.mix_right)*op['mixing_weights'])@self.mix_left.T+op['bias']
        projected = enc.projection[1](F.linear(x, enc.projection[0].weight+op['projection'], enc.projection[0].bias))
        try:
            hidden, _ = functional_call(enc.gru, dict(weight_ih_l0=enc.gru.weight_ih_l0+op['weight_ih_l0']), (projected,))
        finally:
            enc.gru._update_flat_weights()
        if layer == 'hidden':
            return hidden
        if layer != 'state':
            raise ValueError(layer)
        return enc.output_projection(hidden)

    def coefficient_groups(self, p: AERParameters) -> dict[str, torch.Tensor]:
        # Shared mode intentionally repeats one code at three different operators.
        return {name: p.a_e[section] for name, section in self.slices.items()}

    @torch.no_grad()
    def modulation_audit(self) -> dict:
        result = super().modulation_audit()
        counts = {name: section.stop-section.start for name, section in self.slices.items()}
        result.update(code_mode=self.code_mode, channel_kind='mixing' if self.location == 'AER6' else 'none',
            low_rank_mixing_rank_bound=self.rank if self.location == 'AER6' else 0,
            aggregate_matrix_rank_upper_bound=96 if self.location == 'AER6' else min(64, counts['projection']*self.rank),
            operator_rank_upper_bounds=dict(channel_delta=96 if self.location == 'AER6' else 0,
                projection=min(64, counts['projection']*self.rank), W_ih=min(64, counts['W_ih']*self.rank)),
            independent_output_coefficients=self.count, operator_code_counts=counts,
            overlapping_code_groups=self.code_mode == 'shared')
        return result


class FullHyperEncoder(AmortizedEncoderAdapter):
    def __init__(self, base: nn.Module, stats: dict, width: int, hidden: int) -> None:
        count = sum(p.numel() for p in base.encoder.parameters())
        if count != 32208 or hidden != 128:
            raise ValueError('FullHyper requires the registered32208-parameter encoder and128-wide head')
        initialize_common(self, base, stats, 'FullHyper', 0, count+1, width, hidden)
        self.parameter_shapes = [(name, tuple(value.shape), value.numel()) for name, value in base.encoder.named_parameters()]

    def operators(self, code: torch.Tensor) -> dict[str, torch.Tensor]:
        if code.shape != (self.count,):
            raise ValueError('FullHyper must emit every encoder delta and a separate O gate')
        result = dict(M=torch.eye(96, device=code.device, dtype=code.dtype), diagonal=code.new_zeros(96),
                      mixing=code.new_zeros(96, 96), bias=code.new_zeros(96))
        start = 0
        for name, shape, size in self.parameter_shapes:
            result[name] = code[start:start+size].reshape(shape)
            start += size
        assert start == self.count
        return result

    def representation(self, raw: torch.Tensor, p: AERParameters, *, layer: str = 'state') -> torch.Tensor:
        if raw.ndim != 3 or raw.shape[-1] != 96 or p.operators is None:
            raise ValueError('Require causal raw neural windows and inferred full encoder deltas')
        enc, op = self.base.encoder, p.operators
        x = self.calibration(raw, p.mean, p.std, p.alpha_o)
        projected = enc.projection[1](F.linear(x, enc.projection[0].weight+op['projection.0.weight'],
                                                enc.projection[0].bias+op['projection.0.bias']))
        params = {name: original+op['gru.'+name] for name, original in enc.gru.named_parameters()}
        try:
            hidden, _ = functional_call(enc.gru, params, (projected,))
        finally:
            enc.gru._update_flat_weights()
        if layer == 'hidden':
            return hidden
        if layer != 'state':
            raise ValueError(layer)
        return F.linear(hidden, enc.output_projection.weight+op['output_projection.weight'],
                        enc.output_projection.bias+op['output_projection.bias'])

    def parameter_penalty(self, p: AERParameters) -> torch.Tensor:
        # The parent adds only effective O for this naming scheme.
        result = super().parameter_penalty(p)
        original = dict(self.base.encoder.named_parameters())
        for weight, bias in [('projection.0.weight', 'projection.0.bias'),
                             ('gru.weight_ih_l0', 'gru.bias_ih_l0'),
                             ('gru.weight_hh_l0', 'gru.bias_hh_l0'),
                             ('output_projection.weight', 'output_projection.bias')]:
            result = result+(p.operators[weight].square().sum()+p.operators[bias].square().sum()) / \
                            (original[weight].square().sum()+1e-8)
        return result

    def coefficient_groups(self, p: AERParameters) -> dict[str, torch.Tensor]:
        return dict(full_encoder_delta=p.a_e)

    @torch.no_grad()
    def modulation_audit(self) -> dict:
        singular = torch.linalg.svdvals(self.head[-1].weight[1:].double())
        rank = int((singular > singular.max()*1e-7).sum()) if float(singular.max()) > 0 else 0
        return dict(location='FullHyper', learned_output_count=self.nominal_dof,
            current_active_output_count=self.nominal_dof, future_active_output_count=0,
            alpha_E_scale_redundancy=False, O_gate_count=1, E_coefficient_count=self.count,
            independent_E_direction_count=rank, effective_modulation_dimension_upper_bound=min(128, rank+1),
            generator_hidden_width=128, encoder_delta_affine_span_upper_bound=128,
            encoder_delta_affine_span_numerical_rank=rank, direction_singular_values=singular.cpu().tolist(),
            full_encoder_parameter_deltas=self.count, includes_encoder_biases=True,
            nominal_outputs_are_not_independent_target_degrees_of_freedom=True,
            empirical_neural_moment_values=192, frozen_base_parameters=sum(p.numel() for p in self.base.parameters()),
            shared_adapter_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad))


def build_extended_aer(base: nn.Module, stats: dict, arm: dict, width: int, hidden: int,
                       fullhyper_width: int) -> AmortizedEncoderAdapter:
    if arm['location'] in ('AER5', 'AER6'):
        return CombinedEncoderAdapter(base, stats, arm, width, hidden)
    if arm['location'] == 'FullHyper':
        if arm['dof'] != 32209:
            raise ValueError('Unregistered FullHyper emitted output count')
        return FullHyperEncoder(base, stats, width, fullhyper_width)
    raise ValueError('Unexpected extended AER location')
