from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReQU(nn.Module):
    """
    Rectified Quadratic Unit:
        ReQU(x) = ReLU(x)^2
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).pow(2)


def build_activation(name: str) -> nn.Module:
    name = name.lower()

    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "requ":
        return ReQU()
    if name == "identity":
        return nn.Identity()

    raise ValueError(f"Unsupported activation: {name}")


def build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dims: Sequence[int],
    activation: str = "tanh",
    final_scale: Optional[float] = None,
) -> nn.Sequential:
    layers = []
    prev = input_dim

    for h in hidden_dims:
        layer = nn.Linear(prev, h)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)

        layers.append(layer)
        layers.append(build_activation(activation))
        prev = h

    final = nn.Linear(prev, output_dim)
    nn.init.xavier_uniform_(final.weight)
    nn.init.zeros_(final.bias)

    if final_scale is not None:
        with torch.no_grad():
            final.weight.mul_(final_scale)
            final.bias.mul_(final_scale)

    layers.append(final)

    return nn.Sequential(*layers)