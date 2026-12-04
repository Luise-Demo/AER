from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.body.dynamics.networks import build_mlp


class ConstantDiagonalDiffusion(nn.Module):
    """
    常数对角扩散:
        sigma(z) = diag(sigma_1, ..., sigma_d)
    """

    def __init__(
        self,
        state_dim: int,
        sigma_init: float = 0.1,
        min_sigma: float = 1e-5,
    ):
        super().__init__()

        self.state_dim = int(state_dim)
        self.min_sigma = float(min_sigma)

        init = torch.full((state_dim,), float(sigma_init))
        self.raw_sigma = nn.Parameter(torch.log(torch.exp(init) - 1.0))

    def sigma_diag(self, z: torch.Tensor) -> torch.Tensor:
        sigma = F.softplus(self.raw_sigma) + self.min_sigma
        return sigma.unsqueeze(0).expand(z.shape[0], -1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        diag = self.sigma_diag(z)
        return torch.diag_embed(diag)


class StateDependentDiagonalDiffusion(nn.Module):
    """
    状态依赖对角扩散:
        sigma(z) = diag(softplus(g_phi(z)))
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dims: Sequence[int] = (64, 64),
        activation: str = "tanh",
        min_sigma: float = 1e-5,
        final_scale: float = 1e-2,
    ):
        super().__init__()

        self.state_dim = int(state_dim)
        self.min_sigma = float(min_sigma)

        self.net = build_mlp(
            input_dim=state_dim,
            output_dim=state_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            final_scale=final_scale,
        )

    def sigma_diag(self, z: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(z)) + self.min_sigma

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        diag = self.sigma_diag(z)
        return torch.diag_embed(diag)