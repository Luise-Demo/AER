"""Autonomous residual-control dynamics.

The drift and residual controls are functions of state only:

    dz = f_rest(z) dt + diag(sigma_rest) dW
    dz = [f_rest(z) + c_tau(z)] dt + diag(sigma_tau) dW

The public drift/control methods accept an optional ``t`` argument only to
remain compatible with the existing loss and rollout interfaces. Time is
never passed to the underlying vector-field networks.
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn

from src.body.dynamics.networks import build_activation
from src.body.dynamics.residual_control.diagonal_noise import (
    GlobalDiagonalDiffusion,
)


class StateOnlyMLP(nn.Module):
    """MLP vector field whose output depends only on state ``z``."""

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

        dims = [self.state_dim] + [int(h) for h in hidden_dims] + [self.output_dim]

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

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 2:
            raise ValueError(f"Expected z [B,d], got {tuple(z.shape)}")

        if z.shape[1] != self.state_dim:
            raise ValueError(f"Expected state_dim={self.state_dim}, got {z.shape[1]}")

        return self.net(z)


class AutonomousEOBaseDriftSDE(nn.Module):
    """Resting/EO autonomous baseline SDE with global diagonal diffusion."""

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

        self.drift_net = StateOnlyMLP(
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

    def drift(
        self,
        z: torch.Tensor,
        t: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        del t
        return self.drift_net(z)

    def sigma_diag(self) -> torch.Tensor:
        return self.diffusion.sigma_diag()

    def variance_diag(self) -> torch.Tensor:
        return self.diffusion.variance_diag()

    def diffusion_diag(self, z: torch.Tensor) -> torch.Tensor:
        return self.diffusion.expand_as(z)

    @property
    def sigma0(self) -> float:
        return float(self.sigma_diag().detach().mean().cpu())

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad_(False)

    def unfreeze(self) -> None:
        for param in self.parameters():
            param.requires_grad_(True)


class AutonomousTaskResidualControlBank(nn.Module):
    """Bank of task-specific autonomous controls ``c_tau(z)``."""

    def __init__(
        self,
        task_mapping: Dict[str, int],
        state_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
        final_scale: float = 1e-2,
        sigma_init: float = 0.1,
        sigma_min: float = 1e-3,
        sigma_max: float = 2.0,
    ):
        super().__init__()

        if len(task_mapping) == 0:
            raise ValueError("task_mapping must not be empty.")

        self.task_mapping = {str(k): int(v) for k, v in task_mapping.items()}
        self.id_to_task = {v: k for k, v in self.task_mapping.items()}
        self.state_dim = int(state_dim)

        self.controls = nn.ModuleDict({
            str(task_id): StateOnlyMLP(
                state_dim=state_dim,
                output_dim=state_dim,
                hidden_dims=hidden_dims,
                activation=activation,
                final_scale=final_scale,
            )
            for task_id in self.task_mapping.values()
        })
        self.diffusions = nn.ModuleDict({
            str(task_id): GlobalDiagonalDiffusion(
                state_dim=state_dim,
                sigma_init=sigma_init,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
            )
            for task_id in self.task_mapping.values()
        })

    def has_task_id(self, task_id: int) -> bool:
        return str(int(task_id)) in self.controls

    def get_control_net(self, task_id: int) -> StateOnlyMLP:
        key = str(int(task_id))
        if key not in self.controls:
            known = sorted(int(k) for k in self.controls.keys())
            raise KeyError(f"Unknown task_id={task_id}. Known task ids={known}")
        return self.controls[key]

    def get_diffusion(self, task_id: int) -> GlobalDiagonalDiffusion:
        key = str(int(task_id))
        if key not in self.diffusions:
            known = sorted(int(k) for k in self.diffusions.keys())
            raise KeyError(f"Unknown task_id={task_id}. Known task ids={known}")
        return self.diffusions[key]

    def control(
        self,
        z: torch.Tensor,
        t: torch.Tensor | float | None,
        task_id: int,
    ) -> torch.Tensor:
        del t
        return self.get_control_net(task_id)(z)

    def sigma_diag(self, task_id: int) -> torch.Tensor:
        return self.get_diffusion(task_id).sigma_diag()

    def variance_diag(self, task_id: int) -> torch.Tensor:
        return self.get_diffusion(task_id).variance_diag()

    def diffusion_diag(self, z: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.get_diffusion(task_id).expand_as(z)

    def describe(self) -> None:
        print("\n========== AutonomousTaskResidualControlBank ==========")
        print("state_dim:", self.state_dim)
        for task_name, task_id in self.task_mapping.items():
            sigma = self.sigma_diag(task_id).detach().cpu()
            print(
                f"  task={task_name:24s} "
                f"task_id={task_id:3d} "
                f"sigma_mean={float(sigma.mean()):.4f}"
            )


class AutonomousEOResidualControlledSDE(nn.Module):
    """Combined autonomous task dynamics ``f_rest(z) + c_tau(z)``."""

    def __init__(
        self,
        baseline: AutonomousEOBaseDriftSDE,
        residual_bank: AutonomousTaskResidualControlBank,
    ):
        super().__init__()
        self.baseline = baseline
        self.residual_bank = residual_bank

    @property
    def state_dim(self) -> int:
        return self.baseline.state_dim

    def drift(
        self,
        z: torch.Tensor,
        t: torch.Tensor | float | None,
        task_id: int,
    ) -> torch.Tensor:
        del t
        return self.baseline.drift(z) + self.residual_bank.control(z, None, task_id)

    def control(
        self,
        z: torch.Tensor,
        t: torch.Tensor | float | None,
        task_id: int,
    ) -> torch.Tensor:
        return self.residual_bank.control(z, t, task_id)

    def sigma_diag(self, task_id: int) -> torch.Tensor:
        return self.residual_bank.sigma_diag(task_id)

    def diffusion_diag(self, z: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.residual_bank.diffusion_diag(z, task_id)
