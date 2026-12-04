from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from src.body.dynamics.residual_control.time_mlp import TimeConditionedMLP
from src.body.dynamics.residual_control.diagonal_noise import GlobalDiagonalDiffusion


class EOBaseDriftSDE(nn.Module):
    """
    Resting / EO baseline SDE:

        dz = f_rest(z,t) dt + diag(sigma_rest) dW

    f_rest is learned by a time-conditioned MLP.
    sigma_rest is a learnable global diagonal vector.
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
        sigma_init: float = 0.1,
        sigma_min: float = 1e-3,
        sigma_max: float = 2.0,
        final_scale: float = 1e-2,
        sigma0: float | None = None,
    ):
        super().__init__()

        self.state_dim = int(state_dim)

        if sigma0 is not None:
            sigma_init = float(sigma0)

        self.drift_net = TimeConditionedMLP(
            state_dim=state_dim,
            output_dim=state_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            final_scale=final_scale,
        )

        self.diffusion = GlobalDiagonalDiffusion(
            state_dim=state_dim,
            sigma_init=sigma_init,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
        )

    def drift(self, z: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        return self.drift_net(z, t)

    def sigma_diag(self) -> torch.Tensor:
        return self.diffusion.sigma_diag()

    def variance_diag(self) -> torch.Tensor:
        return self.diffusion.variance_diag()

    def diffusion_diag(self, z: torch.Tensor) -> torch.Tensor:
        return self.diffusion.expand_as(z)

    @property
    def sigma0(self) -> float:
        """
        Backward-compatible scalar summary.
        Do not use this for energy calculation when diagonal sigma is enabled.
        """
        return float(self.sigma_diag().detach().mean().cpu())

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad_(False)

    def unfreeze(self) -> None:
        for param in self.parameters():
            param.requires_grad_(True)