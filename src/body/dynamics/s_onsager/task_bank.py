from __future__ import annotations

from typing import Dict, Iterable, Optional

import torch.nn as nn

from src.body.dynamics.s_onsager.dynamics import StochasticOnsagerDynamics
from src.body.dynamics.s_onsager.potential import LowerBoundedPotential
from src.body.dynamics.s_onsager.matrices import OnsagerMatrixNet
from src.body.dynamics.common.diffusion import ConstantDiagonalDiffusion


def build_task_mapping_from_table(
    table,
    task_group_to_id: Dict[str, int],
    include_task_groups: Optional[Iterable[str]] = None,
) -> Dict[str, int]:
    """
    从 M3CVKaggleIndexTable 中构造当前训练实际用到的 task mapping。

    table:
        M3CVKaggleIndexTable，内部有 table.df。
    task_group_to_id:
        通常传入 kaggle_eeg_dataset.py 中的 TASK_GROUP_TO_ID。
    include_task_groups:
        可选。如果不为 None，则只保留指定 task group。

    返回:
        {
            "resting": 0,
            "transient_sensory": 1,
            ...
        }
    """
    if not hasattr(table, "df"):
        raise ValueError("table must have attribute 'df'.")

    if "task_group" not in table.df.columns:
        raise ValueError("table.df must contain column 'task_group'.")

    active_groups = sorted(table.df["task_group"].astype(str).unique().tolist())

    if include_task_groups is not None:
        include_task_groups = set(str(x) for x in include_task_groups)
        active_groups = [g for g in active_groups if g in include_task_groups]

    mapping = {}

    for group in active_groups:
        if group not in task_group_to_id:
            raise KeyError(f"Unknown task group: {group}")

        mapping[group] = int(task_group_to_id[group])

    if len(mapping) == 0:
        raise RuntimeError("No active task groups found for TaskDynamicsBank.")

    return mapping


class TaskSOnsagerDynamicsBank(nn.Module):
    """
    一个 task_group 对应一个 S-Onsager dynamics。

    当前适配 M3CV Kaggle 数据集：
        batch["task_group_id"] 用于选择 dynamics。

    例如：
        resting                 -> dynamics_0
        transient_sensory       -> dynamics_1
        steady_state_sensory    -> dynamics_2
        motor                   -> dynamics_4
    """

    def __init__(
        self,
        task_mapping: Dict[str, int],
        state_dim: int,
        potential_hidden_dims=(128,),
        potential_feature_dim: int = 50,
        matrix_hidden_dims=(20, 20),
        sigma_init: float = 0.1,
        trainable_alpha: bool = False,
        alpha_init: float = 0.1,
        beta_init: float = 1e-3,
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

            modules[module_key] = StochasticOnsagerDynamics(
                state_dim=self.state_dim,
                potential=LowerBoundedPotential(
                    state_dim=self.state_dim,
                    hidden_dims=potential_hidden_dims,
                    feature_dim=potential_feature_dim,
                    activation="requ",
                    beta_init=beta_init,
                ),
                matrix_net=OnsagerMatrixNet(
                    state_dim=self.state_dim,
                    hidden_dims=matrix_hidden_dims,
                    activation="tanh",
                    alpha_init=alpha_init,
                    trainable_alpha=trainable_alpha,
                ),
                diffusion=ConstantDiagonalDiffusion(
                    state_dim=self.state_dim,
                    sigma_init=sigma_init,
                ),
            )

        self.dynamics_by_task = nn.ModuleDict(modules)

    @property
    def num_tasks(self) -> int:
        return len(self.dynamics_by_task)

    def has_task_id(self, task_group_id: int) -> bool:
        return str(int(task_group_id)) in self.dynamics_by_task

    def get_by_task_id(self, task_group_id: int) -> StochasticOnsagerDynamics:
        key = str(int(task_group_id))

        if key not in self.dynamics_by_task:
            known = sorted([int(k) for k in self.dynamics_by_task.keys()])
            raise KeyError(
                f"Unknown task_group_id={task_group_id}. "
                f"Known task_group_ids={known}."
            )

        return self.dynamics_by_task[key]

    def get_by_task_key(self, task_group: str) -> StochasticOnsagerDynamics:
        task_group = str(task_group)

        if task_group not in self.task_mapping:
            known = sorted(self.task_mapping.keys())
            raise KeyError(
                f"Unknown task_group='{task_group}'. "
                f"Known task_groups={known}."
            )

        return self.get_by_task_id(self.task_mapping[task_group])

    def describe(self) -> None:
        print("\n========== TaskDynamicsBank ==========")
        print("state_dim:", self.state_dim)
        print("num_tasks:", self.num_tasks)
        for task_key, task_group_id in self.task_mapping.items():
            print(f"  task_group={task_key:24s} task_group_id={task_group_id}")