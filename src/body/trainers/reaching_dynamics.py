"""Training and evaluation for reaching latent-dynamics ablations."""

from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.body.data.odoherty_reaching import (
    AlignedSplit,
    CausalWindowDataset,
    ContinuousSplit,
    NormalizationStats,
    write_json,
)
from src.body.evaluation.reaching_metrics import (
    denormalize_velocity,
    future_regression_metrics,
    merge_duplicate_predictions,
    regression_metrics,
)
from src.body.models.reaching_decoders import (
    DirectGRUDecoder,
    IdentityLatentDynamics,
    LatentVelocityModel,
    build_dynamics,
    parameter_count,
    rollout_dynamics,
)
from src.body.trainers.reaching import aligned_for_lag, set_seed


def _sequence_steps(config: Mapping[str, Any]) -> int:
    value = float(config["latent_model"]["sequence_length_ms"]) / float(
        config["preprocessing"]["stride_ms"]
    )
    steps = int(round(value))
    if not np.isclose(value, steps):
        raise ValueError("Latent sequence length must align with the neural grid.")
    return steps


def _arm_dynamics(config: Mapping[str, Any], arm: str, latent_dim: int) -> torch.nn.Module | None:
    spec = dict(config["dynamics_defaults"])
    spec.update(config["ablation_arms"][arm])
    return build_dynamics(spec, latent_dim)


def _loss(
    output: Mapping[str, torch.Tensor],
    velocity: torch.Tensor,
    *,
    lambda_latent: float,
    lambda_future_velocity: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    current = torch.nn.functional.mse_loss(output["current_velocity"], velocity[:, 0])
    zero = current.new_zeros(())
    latent = zero
    future = zero
    if "future_latent" in output:
        latent = torch.nn.functional.mse_loss(
            output["future_latent"], output["target_future_latent"].detach()
        )
        future = torch.nn.functional.mse_loss(
            output["future_velocity"], velocity[:, 1:]
        )
    total = current + float(lambda_latent) * latent + float(lambda_future_velocity) * future
    return total, {
        "total": total,
        "decode": current,
        "latent": latent,
        "future_velocity": future,
    }


@torch.no_grad()
def evaluate_current_only(
    model: LatentVelocityModel,
    split: AlignedSplit,
    stats: NormalizationStats,
    config: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    sequence_steps = _sequence_steps(config)
    dataset = CausalWindowDataset(split, sequence_steps=sequence_steps, sample_step=1)
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
    )
    truth_rows = []
    prediction_rows = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        output = model(x, current_index=sequence_steps - 1)
        truth_rows.append(batch["velocity"][:, 0].numpy())
        prediction_rows.append(output["current_velocity"].cpu().numpy())
    truth = denormalize_velocity(np.concatenate(truth_rows), stats)
    prediction = denormalize_velocity(np.concatenate(prediction_rows), stats)
    return regression_metrics(truth, prediction)


@torch.no_grad()
def evaluate_latent_model(
    model: LatentVelocityModel,
    split: AlignedSplit,
    stats: NormalizationStats,
    config: Mapping[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    sequence_steps = _sequence_steps(config)
    rollout_steps = int(config["evaluation"]["rollout_steps"])
    horizons = tuple(int(value) for value in config["evaluation"]["future_horizon_steps"])
    dataset = CausalWindowDataset(
        split,
        sequence_steps=sequence_steps,
        future_steps=rollout_steps,
        sample_step=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
    )
    index_rows = []
    truth_current_rows = []
    pred_current_rows = []
    truth_future_rows = []
    learned_future_rows = []
    identity_future_rows = []
    latent_rows = []
    learned_latent_squared_rows = []
    identity_latent_squared_rows = []
    identity = IdentityLatentDynamics().to(device)
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        truth_normalized = batch["velocity"].to(device, non_blocking=True)
        latent_sequence = model.encoder(x)
        current_latent = latent_sequence[:, sequence_steps - 1]
        target_latent = latent_sequence[
            :, sequence_steps:sequence_steps + rollout_steps
        ]
        current_velocity = model.velocity_decoder(current_latent)
        identity_latent = rollout_dynamics(identity, current_latent, rollout_steps)
        identity_velocity = model.velocity_decoder(identity_latent)
        if model.dynamics is None:
            learned_latent = identity_latent
            learned_velocity = identity_velocity
        else:
            learned_latent = rollout_dynamics(model.dynamics, current_latent, rollout_steps)
            learned_velocity = model.velocity_decoder(learned_latent)
        index_rows.append(batch["center_index"].numpy())
        truth_current_rows.append(truth_normalized[:, 0].cpu().numpy())
        pred_current_rows.append(current_velocity.cpu().numpy())
        truth_future_rows.append(truth_normalized[:, 1:].cpu().numpy())
        learned_future_rows.append(learned_velocity.cpu().numpy())
        identity_future_rows.append(identity_velocity.cpu().numpy())
        latent_rows.append(current_latent.cpu().numpy())
        learned_latent_squared_rows.append(
            (learned_latent - target_latent).square().mean(dim=-1).cpu().numpy()
        )
        identity_latent_squared_rows.append(
            (identity_latent - target_latent).square().mean(dim=-1).cpu().numpy()
        )
    indices = np.concatenate(index_rows)
    truth_current_normalized = np.concatenate(truth_current_rows)
    pred_current_normalized = np.concatenate(pred_current_rows)
    indices, truth_current_normalized, pred_current_normalized = merge_duplicate_predictions(
        indices, truth_current_normalized, pred_current_normalized
    )
    truth_current = denormalize_velocity(truth_current_normalized, stats)
    pred_current = denormalize_velocity(pred_current_normalized, stats)
    truth_future = denormalize_velocity(np.concatenate(truth_future_rows), stats)
    learned_future = denormalize_velocity(np.concatenate(learned_future_rows), stats)
    identity_future = denormalize_velocity(np.concatenate(identity_future_rows), stats)
    learned_squared = np.concatenate(learned_latent_squared_rows)
    identity_squared = np.concatenate(identity_latent_squared_rows)
    metrics = {
        "current": regression_metrics(truth_current, pred_current),
        "future_velocity": {
            "learned": {
                str(step): value
                for step, value in future_regression_metrics(
                    truth_future, learned_future, horizons
                ).items()
            },
            "identity": {
                str(step): value
                for step, value in future_regression_metrics(
                    truth_future, identity_future, horizons
                ).items()
            },
        },
        "latent_rmse": {
            "learned": {
                str(step): float(np.sqrt(np.mean(learned_squared[:, step - 1])))
                for step in horizons
            },
            "identity": {
                str(step): float(np.sqrt(np.mean(identity_squared[:, step - 1])))
                for step in horizons
            },
        },
    }
    diagnostics = {
        "indices": indices,
        "truth_current": truth_current,
        "prediction_current": pred_current,
        "latent": np.concatenate(latent_rows),
        "truth_future": truth_future,
        "learned_future": learned_future,
        "identity_future": identity_future,
    }
    return metrics, diagnostics


@torch.no_grad()
def extract_latent_timeline(
    model: LatentVelocityModel,
    split: AlignedSplit,
    config: Mapping[str, Any],
    device: torch.device,
    *,
    sample_step: int,
) -> dict[str, np.ndarray]:
    sequence_steps = _sequence_steps(config)
    dataset = CausalWindowDataset(
        split, sequence_steps=sequence_steps, sample_step=int(sample_step)
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
    )
    model.eval()
    latents = []
    indices = []
    velocities = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        z = model.encoder(x)[:, sequence_steps - 1]
        latents.append(z.cpu().numpy())
        indices.append(batch["center_index"].numpy())
        velocities.append(batch["velocity_mm_s"][:, 0].numpy())
    return {
        "latent": np.concatenate(latents),
        "indices": np.concatenate(indices),
        "velocity_mm_s": np.concatenate(velocities),
    }


def fit_latent_arm(
    splits: Mapping[str, ContinuousSplit],
    stats: NormalizationStats,
    config: Mapping[str, Any],
    *,
    arm: str,
    lag_ms: float,
    seed: int,
    device: torch.device,
    output_dir: Path,
) -> tuple[dict[str, Any], LatentVelocityModel, dict[str, np.ndarray]]:
    if arm not in config["ablation_arms"]:
        raise ValueError(f"Unknown latent ablation arm: {arm}")
    set_seed(seed, bool(config["training"].get("deterministic", True)))
    aligned = aligned_for_lag(
        splits,
        stats,
        lag_ms=float(lag_ms),
        stride_ms=float(config["preprocessing"]["stride_ms"]),
    )
    model_config = config["latent_model"]
    arm_config = config["ablation_arms"][arm]
    sequence_steps = _sequence_steps(config)
    train_rollout = int(arm_config["train_rollout_steps"])
    dataset = CausalWindowDataset(
        aligned["train"],
        sequence_steps=sequence_steps,
        future_steps=train_rollout,
        sample_step=int(model_config["training_sample_stride"]),
    )
    generator = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=int(model_config["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=int(model_config["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    latent_dim = int(model_config["latent_dim"])
    model = LatentVelocityModel(
        aligned["train"].spikes.shape[1],
        projection_dim=int(model_config["projection_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        latent_dim=latent_dim,
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        dynamics=_arm_dynamics(config, arm, latent_dim),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(model_config["learning_rate"]),
        weight_decay=float(model_config["weight_decay"]),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -math.inf
    best_epoch = -1
    patience = 0
    history = []
    print(
        "shapes: spikes=[B,T,C] latent=[B,T,Z] velocity=[B,K+1,2] "
        f"future_latent=[B,{train_rollout},Z] current_index={sequence_steps - 1}"
    )
    for epoch in range(int(model_config["epochs"])):
        model.train()
        components: dict[str, list[float]] = {
            "total": [], "decode": [], "latent": [], "future_velocity": []
        }
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            velocity = batch["velocity"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(
                x,
                current_index=sequence_steps - 1,
                rollout_steps=train_rollout,
            )
            loss, values = _loss(
                output,
                velocity,
                lambda_latent=float(arm_config["lambda_latent"]),
                lambda_future_velocity=float(arm_config["lambda_future_velocity"]),
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {arm}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(model_config["gradient_clip"]))
            optimizer.step()
            for name, value in values.items():
                components[name].append(float(value.detach().cpu()))
        validation_current = evaluate_current_only(
            model, aligned["validation"], stats, config, device
        )
        row = {
            "epoch": epoch + 1,
            "loss": {name: float(np.mean(values)) for name, values in components.items()},
            "validation_current": validation_current,
        }
        history.append(row)
        score = float(validation_current["mean_r2"])
        checkpoint = {
            "model_state": model.state_dict(),
            "arm": arm,
            "arm_config": dict(arm_config),
            "seed": int(seed),
            "epoch": epoch + 1,
            "behavior_lag_ms": float(lag_ms),
            "normalization": stats.to_json(),
        }
        torch.save(checkpoint, output_dir / "last_checkpoint.pt")
        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch + 1
            patience = 0
            torch.save(checkpoint, output_dir / "best_checkpoint.pt")
        else:
            patience += 1
        write_json(output_dir / "training_history.json", history)
        print(
            f"arm={arm} epoch={epoch + 1} total={row['loss']['total']:.6f} "
            f"decode={row['loss']['decode']:.6f} latent={row['loss']['latent']:.6f} "
            f"future={row['loss']['future_velocity']:.6f} "
            f"val_current_r2={score:.4f} patience={patience}"
        )
        if patience >= int(model_config["patience"]):
            break
    best = load_checkpoint(output_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    validation, _ = evaluate_latent_model(
        model, aligned["validation"], stats, config, device
    )
    test, diagnostics = evaluate_latent_model(
        model, aligned["test"], stats, config, device
    )
    # Current decoding does not need a future horizon; include every valid causal origin.
    validation["current"] = evaluate_current_only(
        model, aligned["validation"], stats, config, device
    )
    test["current"] = evaluate_current_only(
        model, aligned["test"], stats, config, device
    )
    metrics = {
        "model": "latent_velocity_dynamics",
        "arm": arm,
        "arm_config": dict(arm_config),
        "seed": int(seed),
        "selected_behavior_lag_ms": float(lag_ms),
        "best_epoch": int(best_epoch),
        "parameter_count": parameter_count(model),
        "sequence_length_ms": float(model_config["sequence_length_ms"]),
        "latent_dim": latent_dim,
        "validation": validation,
        "test": test,
        "normalization": stats.to_json(),
    }
    write_json(output_dir / "metrics.json", metrics)
    return metrics, model, diagnostics


@torch.no_grad()
def evaluate_direct_future_gru(
    model: DirectGRUDecoder,
    split: AlignedSplit,
    stats: NormalizationStats,
    config: Mapping[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    sequence_steps = _sequence_steps(config)
    rollout_steps = int(config["evaluation"]["rollout_steps"])
    horizons = tuple(int(value) for value in config["evaluation"]["future_horizon_steps"])
    dataset = CausalWindowDataset(
        split,
        sequence_steps=sequence_steps,
        future_steps=rollout_steps,
        sample_step=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
    )
    truth_rows = []
    prediction_rows = []
    index_rows = []
    for batch in loader:
        # Future neural samples exist only to carry labels and are never passed to the GRU.
        x = batch["x"][:, :sequence_steps].to(device, non_blocking=True)
        prediction = model(x, current_index=sequence_steps - 1)
        truth_rows.append(batch["velocity"].numpy())
        prediction_rows.append(prediction.cpu().numpy())
        index_rows.append(batch["center_index"].numpy())
    truth_normalized = np.concatenate(truth_rows)
    prediction_normalized = np.concatenate(prediction_rows)
    truth = denormalize_velocity(truth_normalized, stats)
    prediction = denormalize_velocity(prediction_normalized, stats)
    metrics = {
        "current": regression_metrics(truth[:, 0], prediction[:, 0]),
        "future_velocity": {
            str(step): value
            for step, value in future_regression_metrics(
                truth[:, 1:], prediction[:, 1:], horizons
            ).items()
        },
    }
    return metrics, {
        "indices": np.concatenate(index_rows),
        "truth": truth,
        "prediction": prediction,
    }


def fit_direct_future_gru(
    splits: Mapping[str, ContinuousSplit],
    stats: NormalizationStats,
    config: Mapping[str, Any],
    *,
    lag_ms: float,
    seed: int,
    device: torch.device,
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    set_seed(seed, bool(config["training"].get("deterministic", True)))
    aligned = aligned_for_lag(
        splits,
        stats,
        lag_ms=float(lag_ms),
        stride_ms=float(config["preprocessing"]["stride_ms"]),
    )
    model_config = config["latent_model"]
    sequence_steps = _sequence_steps(config)
    rollout_steps = int(config["evaluation"]["rollout_steps"])
    horizons = tuple(int(value) for value in config["evaluation"]["future_horizon_steps"])
    dataset = CausalWindowDataset(
        aligned["train"],
        sequence_steps=sequence_steps,
        future_steps=rollout_steps,
        sample_step=int(model_config["training_sample_stride"]),
    )
    generator = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=int(model_config["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=int(model_config["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    model = DirectGRUDecoder(
        aligned["train"].spikes.shape[1],
        projection_dim=int(model_config["projection_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        future_steps=rollout_steps,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(model_config["learning_rate"]),
        weight_decay=float(model_config["weight_decay"]),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_score = -math.inf
    best_epoch = -1
    patience = 0
    for epoch in range(int(model_config["epochs"])):
        model.train()
        losses = []
        for batch in loader:
            x = batch["x"][:, :sequence_steps].to(device, non_blocking=True)
            target = batch["velocity"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, current_index=sequence_steps - 1)
            loss = torch.nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite direct-future GRU loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(model_config["gradient_clip"]))
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation, _ = evaluate_direct_future_gru(
            model, aligned["validation"], stats, config, device
        )
        horizon_score = float(
            np.mean(
                [validation["future_velocity"][str(step)]["mean_r2"] for step in horizons]
            )
        )
        row = {
            "epoch": epoch + 1,
            "training_mse_normalized": float(np.mean(losses)),
            "validation": validation,
            "validation_mean_future_r2": horizon_score,
        }
        history.append(row)
        checkpoint = {
            "model_state": model.state_dict(),
            "seed": int(seed),
            "epoch": epoch + 1,
            "behavior_lag_ms": float(lag_ms),
            "future_steps": rollout_steps,
            "normalization": stats.to_json(),
        }
        torch.save(checkpoint, output_dir / "last_checkpoint.pt")
        if horizon_score > best_score + 1e-6:
            best_score = horizon_score
            best_epoch = epoch + 1
            patience = 0
            torch.save(checkpoint, output_dir / "best_checkpoint.pt")
        else:
            patience += 1
        write_json(output_dir / "training_history.json", history)
        print(
            f"arm=direct_future_gru epoch={epoch + 1} loss={row['training_mse_normalized']:.6f} "
            f"val_mean_future_r2={horizon_score:.4f} patience={patience}"
        )
        if patience >= int(model_config["patience"]):
            break
    best = load_checkpoint(output_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    validation, _ = evaluate_direct_future_gru(
        model, aligned["validation"], stats, config, device
    )
    test, predictions = evaluate_direct_future_gru(
        model, aligned["test"], stats, config, device
    )
    metrics = {
        "model": "direct_future_gru",
        "seed": int(seed),
        "selected_behavior_lag_ms": float(lag_ms),
        "best_epoch": int(best_epoch),
        "parameter_count": parameter_count(model),
        "sequence_length_ms": float(model_config["sequence_length_ms"]),
        "future_steps": rollout_steps,
        "validation": validation,
        "test": test,
        "normalization": stats.to_json(),
    }
    write_json(output_dir / "metrics.json", metrics)
    return metrics, predictions
