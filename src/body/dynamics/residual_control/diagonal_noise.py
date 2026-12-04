from __future__ import annotations

import math

import torch
import torch.nn as nn


def _inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    x = torch.clamp(x, eps, 1.0 - eps)
    return torch.log(x) - torch.log1p(-x)


class GlobalDiagonalDiffusion(nn.Module):
    """
    Learnable global diagonal diffusion:

        sigma = diag(sigma_1, ..., sigma_d)

    sigma does not depend on z or t.
    """

    def __init__(
        self,
        state_dim: int,
        sigma_init: float = 0.1,
        sigma_min: float = 1e-3,
        sigma_max: float = 2.0,
    ):
        super().__init__()

        self.state_dim = int(state_dim)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

        if self.sigma_min <= 0:
            raise ValueError("sigma_min must be positive.")

        if self.sigma_max <= self.sigma_min:
            raise ValueError("sigma_max must be larger than sigma_min.")

        sigma_init = float(sigma_init)
        sigma_init = max(self.sigma_min + 1e-6, min(self.sigma_max - 1e-6, sigma_init))

        ratio = (sigma_init - self.sigma_min) / (self.sigma_max - self.sigma_min)
        ratio_tensor = torch.full((self.state_dim,), float(ratio), dtype=torch.float32)

        raw_init = _inverse_sigmoid(ratio_tensor)
        self.raw_sigma = nn.Parameter(raw_init)

    def sigma_diag(self) -> torch.Tensor:
        """
        Return:
            [d]
        """
        ratio = torch.sigmoid(self.raw_sigma)
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * ratio
        return sigma

    def variance_diag(self) -> torch.Tensor:
        sigma = self.sigma_diag()
        return sigma.pow(2)

    def log_variance_diag(self) -> torch.Tensor:
        return torch.log(self.variance_diag().clamp_min(1e-12))

    def expand_as(self, z: torch.Tensor) -> torch.Tensor:
        """
        z:
            [..., d]

        return:
            [..., d]
        """
        if z.shape[-1] != self.state_dim:
            raise ValueError(
                f"Expected last dim {self.state_dim}, got {z.shape[-1]}"
            )

        sigma = self.sigma_diag()
        view_shape = [1] * (z.ndim - 1) + [self.state_dim]
        return sigma.view(*view_shape).expand_as(z)

    def extra_repr(self) -> str:
        return (
            f"state_dim={self.state_dim}, "
            f"sigma_min={self.sigma_min}, "
            f"sigma_max={self.sigma_max}"
        )