"""Causal continuous-velocity decoders and compact latent dynamics."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from src.body.dynamics.networks import build_mlp


class ReachingGRUEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        projection_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.projection = nn.Sequential(
            nn.Linear(self.input_dim, int(projection_dim)), nn.SiLU()
        )
        self.gru = nn.GRU(
            int(projection_dim),
            int(hidden_dim),
            num_layers=int(num_layers),
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
            batch_first=True,
        )
        self.output_projection = nn.Linear(int(hidden_dim), self.output_dim)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        # spikes: [B, T, C] -> latent: [B, T, Z]
        if spikes.ndim != 3 or spikes.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected spikes [B,T,{self.input_dim}], got {tuple(spikes.shape)}"
            )
        hidden, _ = self.gru(self.projection(spikes))
        latent = self.output_projection(hidden)
        if latent.shape[:2] != spikes.shape[:2] or latent.shape[-1] != self.output_dim:
            raise AssertionError(f"Unexpected latent shape: {tuple(latent.shape)}")
        return latent


class DirectGRUDecoder(nn.Module):
    """GRU baseline with linear current or direct multi-horizon readout."""

    def __init__(
        self,
        input_dim: int,
        projection_dim: int = 64,
        hidden_dim: int = 64,
        *,
        num_layers: int = 1,
        dropout: float = 0.0,
        future_steps: int = 0,
    ) -> None:
        super().__init__()
        self.future_steps = int(future_steps)
        self.encoder = ReachingGRUEncoder(
            input_dim,
            projection_dim,
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.decoder = nn.Linear(int(hidden_dim), 2 * (self.future_steps + 1))

    def forward(self, spikes: torch.Tensor, current_index: int = -1) -> torch.Tensor:
        """Return normalized velocity as ``[B, K+1, 2]``."""

        hidden = self.encoder(spikes)
        state = hidden[:, int(current_index)]
        velocity = self.decoder(state).reshape(len(spikes), self.future_steps + 1, 2)
        if velocity.shape != (len(spikes), self.future_steps + 1, 2):
            raise AssertionError(f"Unexpected velocity shape: {tuple(velocity.shape)}")
        return velocity


class IdentityLatentDynamics(nn.Module):
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return state


class LinearLatentDynamics(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        *,
        mode: Literal["discrete", "residual"] = "discrete",
        dt: float = 0.004,
    ) -> None:
        super().__init__()
        self.mode = str(mode)
        self.dt = float(dt)
        if self.mode not in {"discrete", "residual"}:
            raise ValueError("Linear dynamics mode must be discrete or residual.")
        self.transition = nn.Linear(int(latent_dim), int(latent_dim))
        with torch.no_grad():
            if self.mode == "discrete":
                self.transition.weight.copy_(torch.eye(int(latent_dim)))
            else:
                self.transition.weight.zero_()
            self.transition.bias.zero_()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        update = self.transition(state)
        return update if self.mode == "discrete" else state + self.dt * update


class ResidualMLPLatentDynamics(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 32,
        *,
        activation: str = "silu",
        dt: float = 0.004,
    ) -> None:
        super().__init__()
        self.dt = float(dt)
        self.field = build_mlp(
            int(latent_dim),
            int(latent_dim),
            [int(hidden_dim)],
            activation=activation,
            final_scale=1e-2,
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return state + self.dt * self.field(state)


def rollout_dynamics(
    dynamics: nn.Module, initial_state: torch.Tensor, steps: int
) -> torch.Tensor:
    """Autoregressive rollout: ``[B,Z] -> [B,K,Z]``."""

    if initial_state.ndim != 2 or steps < 1:
        raise ValueError("rollout_dynamics expects [B,Z] and at least one step.")
    values = []
    state = initial_state
    for _ in range(int(steps)):
        state = dynamics(state)
        values.append(state)
    return torch.stack(values, dim=1)


class LatentVelocityModel(nn.Module):
    """GRU encoder, linear velocity decoder, and optional explicit dynamics."""

    def __init__(
        self,
        input_dim: int,
        projection_dim: int = 64,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        *,
        num_layers: int = 1,
        dropout: float = 0.0,
        dynamics: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.encoder = ReachingGRUEncoder(
            input_dim,
            projection_dim,
            hidden_dim,
            latent_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        # Intentionally linear so task decoding cannot hide temporal dynamics.
        self.velocity_decoder = nn.Linear(self.latent_dim, 2)
        self.dynamics = dynamics

    def forward(
        self,
        spikes: torch.Tensor,
        *,
        current_index: int,
        rollout_steps: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Encode full teacher sequence but roll out only from the causal current state."""

        latent = self.encoder(spikes)  # [B, T, Z]
        index = int(current_index)
        current_latent = latent[:, index]  # [B, Z]
        current_velocity = self.velocity_decoder(current_latent)  # [B, 2]
        output = {
            "latent_sequence": latent,
            "current_latent": current_latent,
            "current_velocity": current_velocity,
        }
        if rollout_steps:
            if self.dynamics is None:
                raise ValueError("A dynamics module is required for rollout.")
            stop = index + int(rollout_steps) + 1
            if stop > latent.shape[1]:
                raise ValueError(
                    f"Teacher sequence too short: stop={stop}, T={latent.shape[1]}"
                )
            future_latent = rollout_dynamics(self.dynamics, current_latent, int(rollout_steps))
            target_latent = latent[:, index + 1:stop]
            future_velocity = self.velocity_decoder(future_latent)
            expected_latent = (len(spikes), int(rollout_steps), self.latent_dim)
            expected_velocity = (len(spikes), int(rollout_steps), 2)
            if future_latent.shape != expected_latent or future_velocity.shape != expected_velocity:
                raise AssertionError(
                    f"Rollout shape mismatch latent={tuple(future_latent.shape)} "
                    f"velocity={tuple(future_velocity.shape)}"
                )
            output.update(
                {
                    "future_latent": future_latent,
                    "target_future_latent": target_latent,
                    "future_velocity": future_velocity,
                }
            )
        return output


def build_dynamics(config: dict, latent_dim: int) -> nn.Module | None:
    kind = str(config.get("kind", "none"))
    if kind == "none":
        return None
    if kind == "identity":
        return IdentityLatentDynamics()
    if kind == "linear":
        return LinearLatentDynamics(
            latent_dim,
            mode=str(config.get("linear_mode", "discrete")),
            dt=float(config.get("dt_s", 0.004)),
        )
    if kind == "residual_mlp":
        return ResidualMLPLatentDynamics(
            latent_dim,
            int(config.get("hidden_dim", 32)),
            activation=str(config.get("activation", "silu")),
            dt=float(config.get("dt_s", 0.004)),
        )
    raise ValueError(f"Unsupported reaching dynamics kind: {kind}")


def parameter_count(module: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in module.parameters()))
