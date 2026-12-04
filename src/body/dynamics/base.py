from abc import ABC, abstractmethod
from typing import Union

import torch
import torch.nn as nn

from src.body.core.outputs import DynamicsOutput


class BaseDynamics(nn.Module, ABC):
    """
    所有低维动力学模型的统一接口。

    输入:
        z: [B, d]

    输出:
        DynamicsOutput
    """

    @property
    @abstractmethod
    def state_dim(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def forward(self, z: torch.Tensor) -> DynamicsOutput:
        raise NotImplementedError

    def deterministic_step(
        self,
        z: torch.Tensor,
        dt: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        """
        Euler 确定性一步预测:
            z_next = z + f(z) dt
        """
        out = self.forward(z)

        if not torch.is_tensor(dt):
            dt = torch.tensor(dt, device=z.device, dtype=z.dtype)

        return z + out.drift * dt

    def stochastic_step(
        self,
        z: torch.Tensor,
        dt: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        """
        Euler-Maruyama 随机一步采样:
            z_next = z + f(z) dt + sigma(z) sqrt(dt) eps
        """
        out = self.forward(z)
        sigma = out.diffusion  # [B, d, d]

        eps = torch.randn(
            z.shape[0],
            self.state_dim,
            device=z.device,
            dtype=z.dtype,
        )

        noise = torch.einsum("bij,bj->bi", sigma, eps)

        if not torch.is_tensor(dt):
            dt = torch.tensor(dt, device=z.device, dtype=z.dtype)

        return z + out.drift * dt + noise * torch.sqrt(dt)