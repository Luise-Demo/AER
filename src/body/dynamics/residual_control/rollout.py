from __future__ import annotations

from typing import Callable, Optional

import torch


def make_normalized_time_grid(
    num_steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")

    if num_steps == 1:
        return torch.zeros(1, device=device, dtype=dtype)

    return torch.linspace(0.0, 1.0, steps=num_steps, device=device, dtype=dtype)


def _expand_static_sigma(
    z: torch.Tensor,
    sigma0: float | torch.Tensor,
) -> torch.Tensor:
    if torch.is_tensor(sigma0):
        sigma = sigma0.to(device=z.device, dtype=z.dtype)

        if sigma.ndim == 0:
            return torch.full_like(z, fill_value=float(sigma.item()))

        if sigma.ndim == 1:
            if sigma.shape[0] != z.shape[-1]:
                raise ValueError(
                    f"sigma dim mismatch: {sigma.shape[0]} vs {z.shape[-1]}"
                )
            return sigma.view(1, -1).expand_as(z)

        raise ValueError(f"Unsupported sigma tensor shape: {tuple(sigma.shape)}")

    return torch.full_like(z, fill_value=float(sigma0))


def rollout_euler_maruyama(
    drift_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z0: torch.Tensor,
    num_steps: int,
    dt: float,
    sigma0: float | torch.Tensor = 0.1,
    stochastic: bool = True,
    diffusion_diag_fn: Optional[
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = None,
) -> torch.Tensor:
    """
    Rollout SDE with Euler-Maruyama.

    Args:
        drift_fn:
            drift_fn(z, t_norm) -> [B,d]

        z0:
            [B,d]

        diffusion_diag_fn:
            optional function diffusion_diag_fn(z, t_norm) -> [B,d].
            If provided, it overrides sigma0.
    """
    if z0.ndim != 2:
        raise ValueError(f"Expected z0 [B,d], got {tuple(z0.shape)}")

    if num_steps < 2:
        raise ValueError("num_steps must be >= 2.")

    z = z0
    states = [z]

    time_grid = make_normalized_time_grid(
        num_steps=num_steps - 1,
        device=z0.device,
        dtype=z0.dtype,
    )

    sqrt_dt = float(dt) ** 0.5

    for k in range(num_steps - 1):
        t = time_grid[k]
        drift = drift_fn(z, t)

        z_next = z + drift * float(dt)

        if stochastic:
            if diffusion_diag_fn is not None:
                sigma_diag = diffusion_diag_fn(z, t)
            else:
                sigma_diag = _expand_static_sigma(z, sigma0)

            noise = torch.randn_like(z) * sigma_diag * sqrt_dt
            z_next = z_next + noise

        states.append(z_next)
        z = z_next

    return torch.stack(states, dim=1)