"""Causal direct future heads and a common neural-only future-code controller."""
from __future__ import annotations

import copy
from typing import Sequence
import torch
from torch import nn
from torch.nn import functional as F

from src.body.models.reaching_context_adaptation import TemporalContextEncoder, freeze, relative


class LatentDirectFutureSource(nn.Module):
    """Source encoder/D0 copied from a reconstructed INITIAL M6, never a trained one."""
    def __init__(self, initial_m6: nn.Module, future_steps: int = 96) -> None:
        super().__init__()
        if initial_m6.encoder.output_dim != 16 or future_steps != 96:
            raise ValueError('Require the registered16D bottleneck and dense96 future grid')
        self.encoder = copy.deepcopy(initial_m6.encoder)
        self.velocity_decoder = copy.deepcopy(initial_m6.velocity_decoder)
        self.future_steps = future_steps
        self.future_heads = nn.Linear(16, 2*future_steps)
        self.dynamics = None

    def forward(self, spikes: torch.Tensor, *, current_index: int = -1) -> dict[str, torch.Tensor]:
        index = current_index if current_index >= 0 else spikes.shape[1]+current_index
        if not 0 <= index < spikes.shape[1]:
            raise ValueError('Current index outside the causal neural window')
        state = self.encoder(spikes[:, :index+1])[:, -1]
        return dict(current_latent=state, current_velocity=self.velocity_decoder(state),
                    future_velocity=self.future_heads(state).reshape(len(state), self.future_steps, 2))

    def heads(self, horizons: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        if not horizons or min(horizons) < 1 or max(horizons) > self.future_steps:
            raise ValueError('Future-head indices must be positive steps within the source grid')
        indices = torch.as_tensor(horizons, device=self.future_heads.weight.device)-1
        return (self.future_heads.weight.reshape(self.future_steps, 2, 16)[indices],
                self.future_heads.bias.reshape(self.future_steps, 2)[indices])

    def future(self, state: torch.Tensor, horizons: Sequence[int],
               head_correction: torch.Tensor | None = None) -> torch.Tensor:
        if not horizons or min(horizons) < 0 or max(horizons) > self.future_steps:
            raise ValueError('Invalid direct-head horizon')
        positive = [h for h in horizons if h > 0]
        predictions = {0: self.velocity_decoder(state)}
        if positive:
            weight, bias = self.heads(positive)
            if head_correction is not None:
                if head_correction.shape != (17, 16):
                    raise ValueError('Head correction uses16×16 weights plus one16D bias row')
                original = weight
                weight = original@(torch.eye(16, device=state.device, dtype=state.dtype)+head_correction[:-1].T)
                bias = bias+torch.einsum('hoi,i->ho', original, head_correction[-1])
            future = torch.einsum('bi,hoi->bho', state, weight)+bias
            predictions.update({h: future[:, i] for i, h in enumerate(positive)})
        return torch.stack([predictions[h] for h in horizons], 1)

    def velocity_correction(self, state: torch.Tensor, horizons: Sequence[int],
                            head_correction: torch.Tensor) -> torch.Tensor:
        weight, _ = self.heads(horizons)
        delta_weight = weight@head_correction[:-1].T
        delta_bias = torch.einsum('hoi,i->ho', weight, head_correction[-1])
        return torch.einsum('bi,hoi->bho', state, delta_weight)+delta_bias


class AffineHeadOracle(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.correction = nn.Parameter(torch.zeros(17, 16))

    def forward(self, source: LatentDirectFutureSource, state: torch.Tensor,
                horizons: Sequence[int]) -> torch.Tensor:
        return source.future(state, horizons, self.correction)


class AffineHeadBasis(nn.Module):
    def __init__(self, mean: torch.Tensor, basis: torch.Tensor) -> None:
        super().__init__()
        if mean.shape != (17, 16) or basis.ndim != 3 or basis.shape[1:] != (17, 16):
            raise ValueError('Require callable affine effective-head tensors')
        self.register_buffer('mean', mean)
        self.register_buffer('basis', basis)

    @property
    def rank(self) -> int:
        return len(self.basis)

    def tensor(self, coefficients: torch.Tensor) -> torch.Tensor:
        if coefficients.shape != (self.rank,):
            raise ValueError('Wrong head-basis coefficient count')
        return self.mean+torch.einsum('k,kij->ij', coefficients, self.basis)

    def velocity(self, source: LatentDirectFutureSource, state: torch.Tensor,
                 horizons: Sequence[int], coefficients: torch.Tensor) -> torch.Tensor:
        return source.velocity_correction(state, horizons, self.tensor(coefficients))

    @classmethod
    @torch.no_grad()
    def fit(cls, source: LatentDirectFutureSource, states: torch.Tensor, oracle_tensors: torch.Tensor,
            horizons: Sequence[int], rank: int) -> tuple['AffineHeadBasis', torch.Tensor, dict]:
        if oracle_tensors.ndim != 3 or oracle_tensors.shape[1:] != (17, 16) or rank >= len(oracle_tensors):
            raise ValueError('Rank must be below the number of train-session head oracles')
        functions = torch.stack([source.velocity_correction(states, horizons, tensor) for tensor in oracle_tensors])
        values = functions.double().flatten(1)
        centered = values-values.mean(0)
        u, singular, vt = torch.linalg.svd(centered, full_matrices=False)
        for k in range(rank):
            sign = vt[k, vt[k].abs().argmax()].sign()
            u[:, k] *= sign
            vt[k] *= sign
        mean = oracle_tensors.double().mean(0)
        centered_tensors = oracle_tensors.double()-mean
        scale = (len(oracle_tensors)-1)**.5
        basis = torch.einsum('nk,nij->kij', u[:, :rank], centered_tensors)/scale
        model = cls(mean.to(states.dtype), basis.to(states.dtype))
        coefficients = (u[:, :rank]*scale).to(states.dtype)
        target = vt[:rank]*singular[:rank, None]/scale
        actual = torch.stack([source.velocity_correction(states, horizons, tensor) for tensor in model.basis]).double().flatten(1)
        info = dict(function_svd_only=True, basis_type='affine_effective_direct_heads',
            function_variance_retained=float(singular[:rank].square().sum()/singular.square().sum().clamp_min(1e-30)),
            callable_distillation_rmse=float((actual-target).square().mean().sqrt()),
            output_function_dimension=len(horizons)*2, oracle_tensor_values=17*16,
            no_rectangular_square_ridge_reuse=True, no_latent_rollout=True,
            singular_values=singular.cpu().tolist())
        return model, coefficients, info


class NeuralFutureController(nn.Module):
    """Matched Cx+Cz controller; no flow-derived context diagnostics."""
    def __init__(self, basis: nn.Module, kind: str = 'context', width: int = 32, hidden: int = 32) -> None:
        super().__init__()
        if kind not in ('shared', 'context', 'gate'):
            raise ValueError(kind)
        self.basis, self.kind, self.width = freeze(basis), kind, width
        if kind == 'shared':
            self.coefficients = nn.Parameter(torch.zeros(basis.rank))
        else:
            self.qz = TemporalContextEncoder(16, width)
            self.head = nn.Sequential(nn.Linear(4*width, hidden), nn.SiLU(),
                                      nn.Linear(hidden, basis.rank+int(kind == 'gate')))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def infer(self, case: dict, reference_chunks: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.kind == 'shared':
            return self.coefficients.new_ones(()), self.coefficients
        if case['cx'].shape != (2*self.width,):
            raise ValueError('Cx must be the frozen AER relative neural context feature')
        cz = relative(self.qz(case['chunks']), self.qz(reference_chunks))
        output = self.head(torch.cat((case['cx'], cz)))
        return (output[0].sigmoid(), output[1:]) if self.kind == 'gate' else (output.new_ones(()), output)
