from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.body.dynamics.networks import build_mlp


class LowerBoundedPotential(nn.Module):
    """
    S-OnsagerNet 势能函数。

    数学形式:
        V(z) = 0.5 * || U(z) + Gamma z ||^2 + beta * ||z||^2
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dims: Sequence[int] = (128,),
        feature_dim: int = 50,
        activation: str = "requ",
        beta_init: float = 1e-3,
        trainable_beta: bool = True,
    ):
        super().__init__()

        self.state_dim = int(state_dim)
        self.feature_dim = int(feature_dim)

        self.u_net = build_mlp(
            input_dim=state_dim,
            output_dim=feature_dim,
            hidden_dims=hidden_dims,
            activation=activation,
        )

        self.gamma = nn.Parameter(torch.zeros(feature_dim, state_dim))

        raw_beta = torch.tensor(float(beta_init)).log()
        if trainable_beta:
            self.raw_beta = nn.Parameter(raw_beta)
        else:
            self.register_buffer("raw_beta", raw_beta)

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta) + 1e-8

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        z:
            [B, d]

        return:
            V: [B]
        """
        if z.ndim != 2 or z.shape[1] != self.state_dim:
            raise ValueError(
                f"Expected z shape [B, {self.state_dim}], got {tuple(z.shape)}."
            )

        u = self.u_net(z)
        linear = z @ self.gamma.T

        square_term = 0.5 * (u + linear).pow(2).sum(dim=-1)
        quadratic_term = self.beta * z.pow(2).sum(dim=-1)

        return square_term + quadratic_term