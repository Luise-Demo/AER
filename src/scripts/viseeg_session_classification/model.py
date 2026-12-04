"""31-channel classification migration; no changes to the Indy implementations."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
from src.body.models.reaching_decoders import ReachingGRUEncoder
from src.body.models.reaching_phasec2_aer import vector_basis, IndependentLowRankBasis
from src.body.models.dandi_aer import BatchedTemporalContextEncoder

GEN = ('qx.', 'qz.', 'head.')

class Classifier(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.encoder = ReachingGRUEncoder(31, 64, 64, 16)
        self.classifier = nn.Linear(16, classes)

    def forward(self, x):
        assert x.shape[1:] == (150, 31)
        return self.classifier(self.encoder(x)[:, -1])

@dataclass(frozen=True)
class Context:
    mean: torch.Tensor
    std: torch.Tensor
    x: tuple
    z: tuple

class G5Classifier(nn.Module):
    def __init__(self, base, mean, std):
        super().__init__()
        self.base = base
        self.register_buffer('source_mean', torch.as_tensor(mean).clone())
        self.register_buffer('source_std', torch.as_tensor(std).clone())
        self.query_length, self.context_burnin = 150, 0
        self.qx = BatchedTemporalContextEncoder(31, 32)
        self.qz = BatchedTemporalContextEncoder(16, 32)
        # relative x and z each have 64 entries; 2*C+2 explicit stats are masked.
        self.head = nn.Sequential(nn.Linear(192, 32), nn.SiLU(), nn.Linear(32, 11))
        self.gain_basis = vector_basis(31, 11)
        self.bias_basis = vector_basis(31, 11)
        self.mix_left = nn.Parameter(torch.linalg.qr(torch.randn(31, 8), mode='reduced').Q)
        self.mix_right = nn.Parameter(torch.linalg.qr(torch.randn(31, 8), mode='reduced').Q)
        self.mix_map = vector_basis(8, 11)
        self.projection_basis = IndependentLowRankBasis(31, 64, 8, 11)
        self.ih_basis = IndependentLowRankBasis(64, 192, 8, 11)

    @torch.no_grad()
    def features(self, raw, mean, std):
        x = (raw - mean) / std
        z = self.base.encoder(x)
        assert x.shape[1] == z.shape[1] == 150
        return Context(mean, std, tuple(x.unbind()), tuple(z.unbind()))

    def code(self, reference, current):
        # Never cache these trainable embeddings across optimizer updates.
        rx, rz = self.qx(reference.x), self.qz(reference.z)
        tx, tz = (rx, rz) if reference is current else (self.qx(current.x), self.qz(current.z))
        dx, dz = tx - rx, tz - rz
        return self.head(torch.cat((dx, dx.abs(), dz, dz.abs(), dx.new_zeros(64))))

    def operators(self, code):
        assert code.shape == (11,)
        diagonal = self.gain_basis @ code; bias = self.bias_basis @ code
        mix = (self.mix_left * (self.mix_map @ code)[None]) @ self.mix_right.T
        matrix = torch.eye(31, device=code.device) + torch.diag(diagonal) + mix
        return matrix, bias, self.projection_basis.matrix(code), self.ih_basis.matrix(code), diagonal, mix

    def forward(self, raw, context, code):
        matrix, bias, dp, di, _, _ = self.operators(code)
        x = ((raw - context.mean) / context.std) @ matrix.T + bias
        e = self.base.encoder
        projected = F.silu(F.linear(x, e.projection[0].weight + dp, e.projection[0].bias))
        try:
            hidden, _ = functional_call(e.gru, {'weight_ih_l0': e.gru.weight_ih_l0 + di}, (projected,))
        finally:
            e.gru._update_flat_weights()
        return self.base.classifier(e.output_projection(hidden[:, -1]))

    def parameter_penalty(self, context, code):
        matrix, bias, dp, di, diagonal, mix = self.operators(code)
        scale = self.source_std / context.std
        shift = (self.source_mean - context.mean) / context.std
        effective = matrix * scale[None]
        offset = bias + matrix @ shift
        penalty = ((effective - torch.eye(31, device=code.device)).square().sum() + offset.square().sum()) / (31 + 1e-8)
        penalty = penalty + dp.square().sum() / (self.base.encoder.projection[0].weight.square().sum() + 1e-8)
        penalty = penalty + di.square().sum() / (self.base.encoder.gru.weight_ih_l0.square().sum() + 1e-8)
        return penalty, diagonal.square().sum(), mix.square().sum()

    def regularizer(self, reference, current, code, reference_code):
        p, d, m = self.parameter_penalty(current, code)
        r, _, _ = self.parameter_penalty(reference, reference_code)
        return p + r + d + m

def trainable(model, mode):
    for name, p in model.named_parameters():
        flag = mode == 'base' or (mode == 'adapter' and not name.startswith('base.')) or (mode == 'generator' and name.startswith(GEN))
        p.requires_grad_(flag); p.grad = None
    model.eval()
    # cuDNN backward through frozen GRU requires training reserves; no dropout/BN.
    for m in model.modules():
        if isinstance(m, nn.GRU): m.train()
    return model

def frozen_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {n: p for n, p in model.state_dict().items() if n not in names}

def basis_state(model):
    return {n: p for n, p in model.state_dict().items() if not n.startswith(('base.', *GEN))}
