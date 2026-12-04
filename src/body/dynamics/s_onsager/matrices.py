from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.body.dynamics.networks import build_mlp


class OnsagerMatrixNet(nn.Module):
    """
    构造 S-OnsagerNet 中的 M(z), W(z)。

    网络先输出 A(z) ∈ R^{d*d}，reshape 成 [B, d, d]。

    然后:
        L1 = lower triangular part of A
        L2 = upper triangular part of A

        M(z) = L1 L1^T + alpha I
        W(z) = L2 - L2^T
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dims: Sequence[int] = (20, 20),
        activation: str = "tanh",
        alpha_init: float = 0.1,
        trainable_alpha: bool = False,
    ):
        super().__init__()

        self.state_dim = int(state_dim)

        self.net = build_mlp(
            input_dim=state_dim,
            output_dim=state_dim * state_dim,
            hidden_dims=hidden_dims,
            activation=activation,
        )

        raw_alpha = torch.tensor(float(alpha_init)).log()
        if trainable_alpha:
            self.raw_alpha = nn.Parameter(raw_alpha)
        else:
            self.register_buffer("raw_alpha", raw_alpha)

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha) + 1e-8

    def forward(self, z: torch.Tensor):
        """
        z:
            [B, d]

        return:
            M: [B, d, d]
            W: [B, d, d]
            aux: dict
        """
        if z.ndim != 2 or z.shape[1] != self.state_dim:
            raise ValueError(
                f"Expected z shape [B, {self.state_dim}], got {tuple(z.shape)}."
            )

        b, d = z.shape
        raw = self.net(z).reshape(b, d, d)

        lower = torch.tril(raw)
        upper = torch.triu(raw)

        eye = torch.eye(d, device=z.device, dtype=z.dtype).unsqueeze(0)

        M = lower @ lower.transpose(-1, -2) + self.alpha * eye
        W = upper - upper.transpose(-1, -2)

        return M, W, {
            "raw_matrix": raw,
            "lower": lower,
            "upper": upper,
            "alpha": self.alpha,
        }