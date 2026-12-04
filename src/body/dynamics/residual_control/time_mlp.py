"""Time-conditioned MLP.

Concatenates low-dimensional state z_t with normalized time t ∈ [0,1],
then outputs drift or residual control. This is the base building block for
both the EO baseline drift network and the task residual control network.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from src.body.dynamics.networks import build_activation


class TimeConditionedMLP(nn.Module):
    """
    MLP for time-conditioned vector field.

    Input:
        z: [B, d]
        t: scalar, [B], or [B, 1]

    Output:
        y: [B, output_dim]
    """

    def __init__(
        self,
        state_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
        final_scale: float = 1e-2,
    ):
        super().__init__()

        self.state_dim = int(state_dim)
        self.output_dim = int(output_dim)

        dims = [self.state_dim + 1] + [int(h) for h in hidden_dims] + [self.output_dim]

        layers = []
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(build_activation(activation))

        final = nn.Linear(dims[-2], dims[-1])
        nn.init.xavier_uniform_(final.weight)
        nn.init.zeros_(final.bias)

        with torch.no_grad():
            final.weight.mul_(float(final_scale))
            final.bias.mul_(float(final_scale))

        layers.append(final)

        self.net = nn.Sequential(*layers)

    def _format_time(self, z: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        b = z.shape[0]

        if not torch.is_tensor(t):
            t = torch.tensor(t, device=z.device, dtype=z.dtype)

        t = t.to(device=z.device, dtype=z.dtype)

        if t.ndim == 0:
            t = t.reshape(1, 1).expand(b, 1)
        elif t.ndim == 1:
            if t.shape[0] == 1:
                t = t.reshape(1, 1).expand(b, 1)
            elif t.shape[0] == b:
                t = t.reshape(b, 1)
            else:
                raise ValueError(f"Cannot broadcast t shape {tuple(t.shape)} to batch {b}.")
        elif t.ndim == 2:
            if t.shape == (b, 1):
                pass
            else:
                raise ValueError(f"Expected t shape [B,1], got {tuple(t.shape)}.")
        else:
            raise ValueError(f"Unsupported t shape: {tuple(t.shape)}.")

        return t

    def forward(self, z: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        if z.ndim != 2:
            raise ValueError(f"Expected z [B,d], got {tuple(z.shape)}")

        if z.shape[1] != self.state_dim:
            raise ValueError(f"Expected state_dim={self.state_dim}, got {z.shape[1]}")

        t = self._format_time(z, t)
        x = torch.cat([z, t], dim=-1)

        return self.net(x)