"""Current-only wrappers around C.2 operators; no historical Experiment reuse."""
from __future__ import annotations

from dataclasses import replace
import torch
from torch import nn

from src.body.data.reaching_aer_benchmark.contracts import NeuralContext
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.models.reaching_context_adaptation import moments
from src.body.models.reaching_phasec2_aer_extended import CombinedEncoderAdapter
from src.body.models.reaching_phasec2_aer import AERParameters
from src.body.models.reaching_phasec1_encoder import ContextEncoderAdapter


def current_model() -> LatentVelocityModel:
    return LatentVelocityModel(96, 64, 64, 16, dynamics=None)


class AnimalInputProjection(nn.Module):
    """Animal-specific input projection with a shared recurrent body/readout."""
    def __init__(self):
        super().__init__()
        self.inputs = nn.ModuleDict({a: nn.Linear(96, 64) for a in ('indy', 'loco')})
        self.animal = 'indy'

    @property
    def weight(self):
        return self.inputs[self.animal].weight

    @property
    def bias(self):
        return self.inputs[self.animal].bias

    def forward(self, x):
        return self.inputs[self.animal](x)


def select_animal(model: nn.Module, animal: str) -> None:
    base = model.base if hasattr(model, 'base') else model
    projection = base.encoder.projection[0]
    if isinstance(projection, AnimalInputProjection):
        if animal not in projection.inputs:
            raise ValueError('Unregistered animal input module')
        projection.animal = animal


class BenchmarkAER(CombinedEncoderAdapter):
    def __init__(self, base: nn.Module, stats: dict, *, history_bins: int = 100,
                 mode: str = 'aer') -> None:
        if mode not in ('aer', 'static_moments', 'static_no_context'):
            raise ValueError(mode)
        super().__init__(base, stats, dict(location='AER6', rank=8, dof=12,
                         code_mode='shared', channel_kind='mixing'), 32, 32)
        self.history_bins, self.mode = history_bins, mode
        self._context_latents: dict[int, tuple] = {}
        if mode != 'aer':
            # Remove unused context networks, rather than count dead parameters.
            del self.qx, self.qz, self.head
            self.static_code = nn.Parameter(torch.zeros(11))
            if mode == 'static_moments':
                self.static_gate = nn.Parameter(torch.tensor(2.))

    def initial_latents(self, context: NeuralContext) -> list[torch.Tensor]:
        if type(context) is not NeuralContext:
            raise TypeError('Neural-only context capability required')
        key = id(context)
        cached = self._context_latents.get(key)
        if cached is not None and cached[0] is context:
            return cached[1]
        # C.2 continuous chunk latents; no C.3 full-train frozen timeline.
        with torch.no_grad():
            values = [None] * len(context.chunks)
            # Equal-length chunks form a batch, each with an independent zero state.
            for length in sorted({len(x) for x in context.chunks}):
                indices = [i for i, x in enumerate(context.chunks) if len(x)==length]
                batch = torch.stack([self.normalize_source(context.chunks[i]) for i in indices])
                states = self.base.encoder(batch)[:, self.history_bins-1:]
                for j, i in enumerate(indices):
                    values[i] = states[j]
        self._context_latents[key] = (context, values)
        return values

    def clear_context_cache(self) -> None:
        self._context_latents.clear()

    def load_state_dict(self, *args, **kwargs):
        self.clear_context_cache()
        return super().load_state_dict(*args, **kwargs)

    def _apply(self, fn, recurse=True):
        if hasattr(self, '_context_latents'):
            self.clear_context_cache()
        return super()._apply(fn, recurse=recurse)

    def infer(self, reference: NeuralContext | None, target: NeuralContext | None) -> AERParameters:
        if self.mode == 'aer':
            if type(reference) is not NeuralContext or type(target) is not NeuralContext:
                raise TypeError('Only NeuralContext accepted, never labeled episodes')
            return super().infer(reference, target)
        code = self.static_code
        if self.mode == 'static_moments':
            if type(target) is not NeuralContext:
                raise TypeError('Neural context required for empirical moments')
            mean, std = moments(target)
            gate = self.static_gate.sigmoid()
        else:
            # No dependence on target, even indirectly through a generated gate.
            mean, std = self.calibration.source_mean, self.calibration.source_std
            gate = code.new_zeros(())
        return AERParameters(mean, std, gate, code.new_ones(()), code,
                             code.new_empty(0), code.new_empty(0), self.operators(code))

    def intervene(self, p: AERParameters, *, code: torch.Tensor | None = None,
                  gate: float | None = None, disable_moments: bool = False) -> AERParameters:
        code = p.a_e if code is None else code
        if code.shape != (11,):
            raise ValueError('Codes cannot be mixed across coordinate systems')
        return replace(p, a_e=code, operators=self.operators(code),
                       alpha_o=p.alpha_o if gate is None else p.alpha_o.new_tensor(gate),
                       mean=self.calibration.source_mean if disable_moments else p.mean,
                       std=self.calibration.source_std if disable_moments else p.std)

    def predict(self, raw: torch.Tensor, p: AERParameters) -> torch.Tensor:
        if raw.shape[1] != self.history_bins:
            raise ValueError('Query must contain exactly the registered finite history')
        return self.base.velocity_decoder(self.encode(raw, p)[:, -1])


class BenchmarkE1(ContextEncoderAdapter):
    def __init__(self, base: nn.Module, stats: dict, history_bins: int = 100):
        super().__init__(base, stats, 'E1', 8, 6, True, 32, 32)
        self.history_bins = history_bins

    def initial_latents(self, context: NeuralContext) -> list[torch.Tensor]:
        if type(context) is not NeuralContext:
            raise TypeError('Neural-only context required')
        with torch.no_grad():
            return [self.base.encoder(self.normalize_source(x)[None])[0, self.history_bins-1:]
                    for x in context.chunks]

    def predict(self, raw: torch.Tensor, p) -> torch.Tensor:
        if raw.shape[1] != self.history_bins:
            raise ValueError('Wrong query history')
        return self.base.velocity_decoder(self.encode(raw, p)[:, -1])


def equal_session_code(model: BenchmarkAER, reference: NeuralContext,
                       contexts: dict[str, NeuralContext]) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Call on this model's allowed training sessions only; never mix checkpoints."""
    if not contexts:
        raise ValueError('Empty training code bank')
    names = sorted(contexts)
    with torch.no_grad():
        codes = torch.stack([model.infer(reference, contexts[s]).a_e for s in names])
    return codes.mean(0), codes[0], names[0]
