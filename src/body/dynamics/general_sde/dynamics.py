from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.body.core.outputs import DynamicsOutput
from src.body.dynamics.base import BaseDynamics
from src.body.dynamics.networks import build_mlp


def inverse_softplus(x: torch.Tensor) -> torch.Tensor:
    """
    近似 softplus 的反函数，用于初始化 raw_sigma。
    """
    return torch.log(torch.expm1(torch.clamp(x, min=1e-8)))


class DiagonalGaussianDiffusion(nn.Module):
    """
    对角高斯扩散项。

    支持两种形式：

    1. constant:
        sigma(z) = diag(sigma_1, ..., sigma_d)

    2. state_dependent:
        sigma(z) = diag(softplus(g_phi(z)))

    注意：
        这里 sigma 是标准差，不是方差。
        Euler-Maruyama 下：
            z_next = z + f(z) dt + sigma(z) sqrt(dt) eps
            eps ~ N(0, I)
    """

    def __init__(
        self,
        state_dim: int,
        mode: str = "constant",
        hidden_dims: Sequence[int] = (64, 64),
        activation: str = "tanh",
        sigma_init: float = 0.1,
        min_sigma: float = 1e-5,
        final_scale: float = 1e-2,
    ):
        super().__init__()

        self.state_dim = int(state_dim)
        self.mode = str(mode)
        self.min_sigma = float(min_sigma)

        if self.mode not in {"constant", "state_dependent"}:
            raise ValueError(
                "mode should be 'constant' or 'state_dependent', "
                f"got {self.mode}."
            )

        if self.mode == "constant":
            init = torch.full((self.state_dim,), float(sigma_init))
            self.raw_sigma = nn.Parameter(inverse_softplus(init))
            self.net = None

        else:
            self.raw_sigma = None
            self.net = build_mlp(
                input_dim=self.state_dim,
                output_dim=self.state_dim,
                hidden_dims=hidden_dims,
                activation=activation,
                final_scale=final_scale,
            )

    def sigma_diag(self, z: torch.Tensor) -> torch.Tensor:
        """
        输入:
            z: [B, d]

        输出:
            sigma_diag: [B, d]
        """
        if z.ndim != 2 or z.shape[1] != self.state_dim:
            raise ValueError(
                f"Expected z shape [B, {self.state_dim}], got {tuple(z.shape)}."
            )

        if self.mode == "constant":
            sigma = F.softplus(self.raw_sigma) + self.min_sigma
            return sigma.unsqueeze(0).expand(z.shape[0], -1)

        sigma = F.softplus(self.net(z)) + self.min_sigma
        return sigma

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        输出:
            sigma_matrix: [B, d, d]
        """
        diag = self.sigma_diag(z)
        return torch.diag_embed(diag)


class GeneralDiagonalSDEDynamics(BaseDynamics):
    """
    一般 SDE 动力学：

        dZ = f_theta(Z) dt + sigma_phi(Z) dB

    drift:
        f_theta(Z) 是普通 MLP，不带 Onsager 结构约束。

    diffusion:
        sigma_phi(Z) 是对角扩散矩阵。
    """

    def __init__(
        self,
        state_dim: int,
        drift_hidden_dims: Sequence[int] = (128, 128),
        drift_activation: str = "tanh",
        drift_final_scale: float = 1e-2,
        diffusion_mode: str = "constant",
        diffusion_hidden_dims: Sequence[int] = (64, 64),
        diffusion_activation: str = "tanh",
        sigma_init: float = 0.1,
        min_sigma: float = 1e-5,
    ):
        super().__init__()

        self._state_dim = int(state_dim)

        self.drift_net = build_mlp(
            input_dim=self._state_dim,
            output_dim=self._state_dim,
            hidden_dims=drift_hidden_dims,
            activation=drift_activation,
            final_scale=drift_final_scale,
        )

        self.diffusion = DiagonalGaussianDiffusion(
            state_dim=self._state_dim,
            mode=diffusion_mode,
            hidden_dims=diffusion_hidden_dims,
            activation=diffusion_activation,
            sigma_init=sigma_init,
            min_sigma=min_sigma,
        )

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def drift(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 2 or z.shape[1] != self.state_dim:
            raise ValueError(
                f"Expected z shape [B, {self.state_dim}], got {tuple(z.shape)}."
            )

        return self.drift_net(z)

    def forward(self, z: torch.Tensor) -> DynamicsOutput:
        drift = self.drift(z)
        sigma_matrix = self.diffusion(z)
        sigma_diag = self.diffusion.sigma_diag(z)

        return DynamicsOutput(
            drift=drift,
            diffusion=sigma_matrix,
            potential=None,
            grad_potential=None,
            aux={
                "sigma_diag": sigma_diag,
                "diffusion_mode": self.diffusion.mode,
            },
        )