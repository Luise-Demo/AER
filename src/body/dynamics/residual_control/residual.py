from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn

from src.body.dynamics.residual_control.baseline import EOBaseDriftSDE
from src.body.dynamics.residual_control.time_mlp import TimeConditionedMLP
from src.body.dynamics.residual_control.diagonal_noise import GlobalDiagonalDiffusion


class TaskResidualControlBank(nn.Module):
    """
    A bank of task-specific residual controls and task-specific diagonal diffusions:

        c_tau(z,t)
        sigma_tau

    Each task owns:
        1. a residual control MLP;
        2. a global diagonal diffusion vector.
    """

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

        control_modules = {}
        diffusion_modules = {}

        for task_name, task_id in self.task_mapping.items():
            key = str(int(task_id))

            control_modules[key] = TimeConditionedMLP(
                state_dim=state_dim,
                output_dim=state_dim,
                hidden_dims=hidden_dims,
                activation=activation,
                final_scale=final_scale,
            )

            diffusion_modules[key] = GlobalDiagonalDiffusion(
                state_dim=state_dim,
                sigma_init=sigma_init,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
            )

        self.controls = nn.ModuleDict(control_modules)
        self.diffusions = nn.ModuleDict(diffusion_modules)

    def has_task_id(self, task_id: int) -> bool:
        return str(int(task_id)) in self.controls

    def get_control_net(self, task_id: int) -> TimeConditionedMLP:
        key = str(int(task_id))

        if key not in self.controls:
            known = sorted([int(k) for k in self.controls.keys()])
            raise KeyError(f"Unknown task_id={task_id}. Known task ids={known}")

        return self.controls[key]

    def get_diffusion(self, task_id: int) -> GlobalDiagonalDiffusion:
        key = str(int(task_id))

        if key not in self.diffusions:
            known = sorted([int(k) for k in self.diffusions.keys()])
            raise KeyError(f"Unknown task_id={task_id}. Known task ids={known}")

        return self.diffusions[key]

    def control(
        self,
        z: torch.Tensor,
        t: torch.Tensor | float,
        task_id: int,
    ) -> torch.Tensor:
        return self.get_control_net(task_id)(z, t)

    def sigma_diag(self, task_id: int) -> torch.Tensor:
        return self.get_diffusion(task_id).sigma_diag()

    def variance_diag(self, task_id: int) -> torch.Tensor:
        return self.get_diffusion(task_id).variance_diag()

    def diffusion_diag(self, z: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.get_diffusion(task_id).expand_as(z)

    def describe(self) -> None:
        print("\n========== TaskResidualControlBank ==========")
        print("state_dim:", self.state_dim)
        for task_name, task_id in self.task_mapping.items():
            sigma = self.sigma_diag(task_id).detach().cpu()
            print(
                f"  task={task_name:24s} "
                f"task_id={task_id:3d} "
                f"sigma_mean={float(sigma.mean()):.4f}"
            )


class EOResidualControlledSDE(nn.Module):
    """
    Combined task dynamics:

        f_tau(z,t) = f_rest(z,t) + c_tau(z,t)

    Task tau has its own diagonal diffusion sigma_tau.
    """

    def __init__(
        self,
        baseline: EOBaseDriftSDE,
        residual_bank: TaskResidualControlBank,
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
        t: torch.Tensor | float,
        task_id: int,
    ) -> torch.Tensor:
        base = self.baseline.drift(z, t)
        residual = self.residual_bank.control(z, t, task_id)
        return base + residual

    def control(
        self,
        z: torch.Tensor,
        t: torch.Tensor | float,
        task_id: int,
    ) -> torch.Tensor:
        return self.residual_bank.control(z, t, task_id)

    def sigma_diag(self, task_id: int) -> torch.Tensor:
        return self.residual_bank.sigma_diag(task_id)

    def diffusion_diag(self, z: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.residual_bank.diffusion_diag(z, task_id)