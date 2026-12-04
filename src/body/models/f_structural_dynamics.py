"""Low-capacity transition candidates for Pre-Phase-C structural tests."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from src.body.dynamics.networks import build_mlp


class FirstOrderResidualMLP(nn.Module):
    def __init__(self, latent_dim: int = 16, hidden_dim: int = 32, *, dt_s: float = 0.004):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.dt_s = float(dt_s)
        self.field = build_mlp(
            self.latent_dim,
            self.latent_dim,
            [int(hidden_dim)],
            activation="silu",
            final_scale=1e-2,
        )

    def step(self, history: torch.Tensor) -> torch.Tensor:
        current = history[:, -1]
        return current + self.dt_s * self.field(current)


class ConditionalTimescaleMLP(nn.Module):
    """A small shared field conditioned on a learned discrete Δt embedding."""

    def __init__(
        self,
        latent_dim: int = 16,
        hidden_dim: int = 32,
        embedding_dim: int = 4,
        allowed_steps: Sequence[int] = (1, 4, 8, 16, 32),
        base_dt_s: float = 0.004,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.allowed_steps = tuple(int(value) for value in allowed_steps)
        self.base_dt_s = float(base_dt_s)
        self.embedding = nn.Embedding(len(self.allowed_steps), int(embedding_dim))
        self.field = build_mlp(
            self.latent_dim + int(embedding_dim),
            self.latent_dim,
            [int(hidden_dim)],
            activation="silu",
            final_scale=1e-2,
        )

    def direct(self, current: torch.Tensor, step: int) -> torch.Tensor:
        step = int(step)
        if step not in self.allowed_steps:
            raise ValueError(f"Unsupported conditional step: {step}")
        index = self.allowed_steps.index(step)
        embedding = self.embedding.weight[index].expand(len(current), -1)
        return current + (self.base_dt_s * step) * self.field(
            torch.cat((current, embedding), dim=-1)
        )


class SecondOrderResidualMLP(nn.Module):
    def __init__(self, latent_dim: int = 16, hidden_dim: int = 24, *, dt_s: float = 0.004):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.dt_s = float(dt_s)
        self.field = build_mlp(
            2 * self.latent_dim,
            self.latent_dim,
            [int(hidden_dim)],
            activation="silu",
            final_scale=1e-2,
        )

    def step(self, history: torch.Tensor) -> torch.Tensor:
        current = history[:, -1]
        delta = current - history[:, -2]
        return current + self.dt_s * self.field(torch.cat((current, delta), dim=-1))


class ShortHistoryResidualMLP(nn.Module):
    def __init__(
        self, latent_dim: int = 16, history_steps: int = 4, hidden_dim: int = 14, *, dt_s: float = 0.004
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.history_steps = int(history_steps)
        self.dt_s = float(dt_s)
        self.field = build_mlp(
            self.history_steps * self.latent_dim,
            self.latent_dim,
            [int(hidden_dim)],
            activation="silu",
            final_scale=1e-2,
        )

    def step(self, history: torch.Tensor) -> torch.Tensor:
        selected = history[:, -self.history_steps :]
        current = selected[:, -1]
        return current + self.dt_s * self.field(selected.reshape(len(selected), -1))


class GlobalLinearDynamics(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.transition = nn.Linear(self.latent_dim, self.latent_dim)
        with torch.no_grad():
            self.transition.weight.copy_(torch.eye(self.latent_dim))
            self.transition.bias.zero_()

    def step(self, history: torch.Tensor) -> torch.Tensor:
        return self.transition(history[:, -1])


class LowRankResidualLinearDynamics(nn.Module):
    def __init__(self, latent_dim: int = 16, rank: int = 4):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.rank = int(rank)
        self.u = nn.Parameter(torch.zeros(self.latent_dim, self.rank))
        self.v = nn.Parameter(torch.zeros(self.latent_dim, self.rank))
        self.bias = nn.Parameter(torch.zeros(self.latent_dim))
        nn.init.normal_(self.u, std=1e-3)
        nn.init.normal_(self.v, std=1e-3)

    def step(self, history: torch.Tensor) -> torch.Tensor:
        current = history[:, -1]
        return current + (current @ self.v) @ self.u.T + self.bias


class StableRotationDissipationDynamics(nn.Module):
    """A=exp(dt*(S-Sᵀ-LLᵀ)); stable rotation/contraction bias, not a physiology claim."""

    def __init__(self, latent_dim: int = 16, dissipation_rank: int = 4, *, dt_s: float = 0.004):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.dt_s = float(dt_s)
        self.skew_raw = nn.Parameter(torch.zeros(self.latent_dim, self.latent_dim))
        self.dissipation = nn.Parameter(torch.zeros(self.latent_dim, int(dissipation_rank)))
        self.bias = nn.Parameter(torch.zeros(self.latent_dim))
        nn.init.normal_(self.skew_raw, std=1e-3)
        nn.init.normal_(self.dissipation, std=1e-3)

    def generator(self) -> torch.Tensor:
        skew = self.skew_raw - self.skew_raw.T
        damping = self.dissipation @ self.dissipation.T
        return skew - damping

    def transition_matrix(self) -> torch.Tensor:
        return torch.matrix_exp(self.dt_s * self.generator())

    def step(self, history: torch.Tensor) -> torch.Tensor:
        return history[:, -1] @ self.transition_matrix().T + self.bias


class LinearCoreSmallResidualDynamics(nn.Module):
    def __init__(self, latent_dim: int = 16, residual_hidden_dim: int = 8, *, dt_s: float = 0.004):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.dt_s = float(dt_s)
        self.linear = nn.Linear(self.latent_dim, self.latent_dim)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(self.latent_dim))
            self.linear.bias.zero_()
        self.residual = build_mlp(
            self.latent_dim,
            self.latent_dim,
            [int(residual_hidden_dim)],
            activation="silu",
            final_scale=1e-2,
        )

    def step(self, history: torch.Tensor) -> torch.Tensor:
        current = history[:, -1]
        return self.linear(current) + self.dt_s * self.residual(current)


class GaussianTransition(nn.Module):
    """Discrete Gaussian transition with either global or state-dependent diagonal variance."""

    def __init__(
        self,
        latent_dim: int = 16,
        hidden_dim: int = 32,
        *,
        state_dependent: bool,
        dt_s: float = 0.004,
        sigma_hidden_dim: int = 8,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.state_dependent = bool(state_dependent)
        self.mean = FirstOrderResidualMLP(latent_dim, hidden_dim, dt_s=dt_s)
        if self.state_dependent:
            self.log_variance_head = build_mlp(
                self.latent_dim,
                self.latent_dim,
                [int(sigma_hidden_dim)],
                activation="silu",
                final_scale=1e-2,
            )
        else:
            self.log_variance = nn.Parameter(torch.full((self.latent_dim,), math.log(1e-3)))

    def distribution(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean.step(history)
        if self.state_dependent:
            log_variance = self.log_variance_head(history[:, -1]).clamp(-12.0, 5.0)
        else:
            log_variance = self.log_variance.expand_as(mean).clamp(-12.0, 5.0)
        return mean, log_variance

    def step(self, history: torch.Tensor) -> torch.Tensor:
        # Predictive-mean rollout does not need to evaluate the variance head.
        return self.mean.step(history)


def rollout_base_steps(model: nn.Module, history: torch.Tensor, steps: int) -> torch.Tensor:
    """Roll a one-base-step candidate while retaining the required short history."""

    values = []
    state_history = history
    stable_matrix = model.transition_matrix() if hasattr(model, "transition_matrix") else None
    for _ in range(int(steps)):
        if stable_matrix is None:
            state = model.step(state_history)
        else:
            state = state_history[:, -1] @ stable_matrix.T + model.bias
        values.append(state)
        state_history = torch.cat((state_history[:, 1:], state[:, None]), dim=1)
    return torch.stack(values, dim=1)


def rollout_coarse(model: FirstOrderResidualMLP, history: torch.Tensor, applications: int) -> torch.Tensor:
    values = []
    current_history = history
    for _ in range(int(applications)):
        state = model.step(current_history)
        values.append(state)
        current_history = torch.cat((current_history[:, 1:], state[:, None]), dim=1)
    return torch.stack(values, dim=1)


def conditional_predict_horizon(
    model: ConditionalTimescaleMLP, history: torch.Tensor, horizon_steps: int
) -> torch.Tensor:
    current = history[:, -1]
    remaining = int(horizon_steps)
    allowed = sorted(model.allowed_steps, reverse=True)
    while remaining:
        step = next(value for value in allowed if value <= remaining)
        current = model.direct(current, step)
        remaining -= step
    return current


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())
