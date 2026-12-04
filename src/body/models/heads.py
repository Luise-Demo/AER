from typing import Sequence

import torch
import torch.nn as nn

from src.body.dynamics.networks import build_mlp


class MLPClassifier(nn.Module):
    """
    潜在空间分类头。

    输入:
        z: [B, latent_dim]

    输出:
        logits: [B, num_classes]
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: Sequence[int] = (64,),
        activation: str = "tanh",
        dropout: float = 0.0,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)

        layers = []
        prev = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev, hidden_dim))
            layers.append(self._build_activation(activation))

            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            prev = hidden_dim

        layers.append(nn.Linear(prev, num_classes))

        self.net = nn.Sequential(*layers)

    def _build_activation(self, name: str) -> nn.Module:
        name = name.lower()

        if name == "tanh":
            return nn.Tanh()
        if name == "relu":
            return nn.ReLU()
        if name == "gelu":
            return nn.GELU()
        if name == "silu":
            return nn.SiLU()
        if name == "identity":
            return nn.Identity()

        raise ValueError("Unsupported activation: {}".format(name))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 2 or z.shape[1] != self.input_dim:
            raise ValueError(
                "Expected z shape [B, {}], got {}.".format(
                    self.input_dim, tuple(z.shape)
                )
            )

        return self.net(z)