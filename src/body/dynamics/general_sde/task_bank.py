from __future__ import annotations

from typing import Dict, Sequence

import torch.nn as nn

from src.body.dynamics.general_sde.dynamics import GeneralDiagonalSDEDynamics


class TaskGeneralSDEBank(nn.Module):
    """
    一个 task_group 对应一个一般 SDE dynamics。

    与 TaskDynamicsBank 的区别：
        TaskDynamicsBank 使用 S-Onsager dynamics；
        TaskGeneralSDEBank 使用普通 MLP drift + diagonal Gaussian diffusion。
    """

    def __init__(
        self,
        task_mapping: Dict[str, int],
        state_dim: int,
        drift_hidden_dims: Sequence[int] = (128, 128),
        drift_activation: str = "tanh",
        drift_final_scale: float = 1e-2,
        diffusion_mode: str = "constant",
        diffusion_hidden_dims: Sequence[int] = (64, 64),
        diffusion_activation: str = "tanh",
        sigma_init: float = 0.1,
        min_sigma: float = 1e-5,
    ):
        super().__init__()

        if len(task_mapping) == 0:
            raise ValueError("task_mapping must not be empty.")

        self.task_mapping = {str(k): int(v) for k, v in task_mapping.items()}
        self.id_to_key = {v: k for k, v in self.task_mapping.items()}
        self.state_dim = int(state_dim)

        modules = {}

        for task_key, task_group_id in self.task_mapping.items():
            module_key = str(int(task_group_id))

            modules[module_key] = GeneralDiagonalSDEDynamics(
                state_dim=self.state_dim,
                drift_hidden_dims=drift_hidden_dims,
                drift_activation=drift_activation,
                drift_final_scale=drift_final_scale,
                diffusion_mode=diffusion_mode,
                diffusion_hidden_dims=diffusion_hidden_dims,
                diffusion_activation=diffusion_activation,
                sigma_init=sigma_init,
                min_sigma=min_sigma,
            )

        self.dynamics_by_task = nn.ModuleDict(modules)

    @property
    def num_tasks(self) -> int:
        return len(self.dynamics_by_task)

    def has_task_id(self, task_group_id: int) -> bool:
        return str(int(task_group_id)) in self.dynamics_by_task

    def get_by_task_id(self, task_group_id: int) -> GeneralDiagonalSDEDynamics:
        key = str(int(task_group_id))

        if key not in self.dynamics_by_task:
            known = sorted([int(k) for k in self.dynamics_by_task.keys()])
            raise KeyError(
                f"Unknown task_group_id={task_group_id}. "
                f"Known task_group_ids={known}."
            )

        return self.dynamics_by_task[key]

    def get_by_task_key(self, task_group: str) -> GeneralDiagonalSDEDynamics:
        task_group = str(task_group)

        if task_group not in self.task_mapping:
            known = sorted(self.task_mapping.keys())
            raise KeyError(
                f"Unknown task_group='{task_group}'. "
                f"Known task_groups={known}."
            )

        return self.get_by_task_id(self.task_mapping[task_group])

    def describe(self) -> None:
        print("\n========== TaskGeneralSDEBank ==========")
        print("state_dim:", self.state_dim)
        print("num_tasks:", self.num_tasks)

        for task_key, task_group_id in self.task_mapping.items():
            print(f"  task_group={task_key:24s} task_group_id={task_group_id}")