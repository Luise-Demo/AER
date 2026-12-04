"""Shared extraction, fitting, evaluation, and residual utilities for F structure tests."""

from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

from src.body.utils import artifact_json as json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import norm, spearmanr
import torch
from torch.utils.data import DataLoader, Dataset

from src.body.data.odoherty_reaching import AlignedSplit, CausalWindowDataset, NormalizationStats
from src.body.evaluation.f_timescale_metrics import transition_metric_rows
from src.body.evaluation.reaching_metrics import regression_metrics
from src.body.models.f_structural_dynamics import (
    ConditionalTimescaleMLP,
    FirstOrderResidualMLP,
    GaussianTransition,
    conditional_predict_horizon,
    parameter_count,
    rollout_base_steps,
)
from src.body.models.reaching_decoders import rollout_dynamics


TRAIN_HORIZONS = (1, 4, 8, 16, 32, 48, 64, 96)
EVAL_HORIZONS = (1, 16, 32, 64, 96)


class ArrayIndexDataset(Dataset[int]):
    def __init__(self, length: int):
        self.length = int(length)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> int:
        return int(index)


@torch.no_grad()
def extract_split_arrays(
    model: torch.nn.Module,
    split: AlignedSplit,
    config: Mapping[str, Any],
    device: torch.device,
    *,
    sample_step: int,
    horizons: Sequence[int],
) -> dict[str, np.ndarray]:
    sequence_steps = int(
        round(
            float(config["latent_model"]["sequence_length_ms"])
            / float(config["preprocessing"]["stride_ms"])
        )
    )
    maximum = max(int(value) for value in horizons)
    dataset = CausalWindowDataset(
        split,
        sequence_steps=sequence_steps,
        future_steps=maximum,
        sample_step=int(sample_step),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    selected_cpu = [int(value) - 1 for value in horizons]
    selected = torch.as_tensor(selected_cpu, dtype=torch.long, device=device)
    output: dict[str, list[np.ndarray]] = {
        "indices": [],
        "history": [],
        "teacher": [],
        "velocity": [],
        "velocity_mm_s": [],
        "current_speed_mm_s": [],
    }
    model.eval()
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        latent = model.encoder(x)
        history = latent[:, sequence_steps - 4 : sequence_steps]
        teacher = latent[:, sequence_steps : sequence_steps + maximum].index_select(1, selected)
        output["indices"].append(batch["center_index"].numpy())
        output["history"].append(history.cpu().numpy())
        output["teacher"].append(teacher.cpu().numpy())
        output["velocity"].append(batch["velocity"].numpy()[:, 1:][:, selected_cpu])
        output["velocity_mm_s"].append(
            batch["velocity_mm_s"].numpy()[:, 1:][:, selected_cpu]
        )
        output["current_speed_mm_s"].append(
            np.linalg.norm(batch["velocity_mm_s"].numpy()[:, 0], axis=1)
        )
    return {key: np.concatenate(value, axis=0) for key, value in output.items()}


def save_split_arrays(path: Path, arrays: Mapping[str, np.ndarray], horizons: Sequence[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {
        "horizons": np.asarray(horizons, dtype=np.int64),
        "indices": arrays["indices"].astype(np.int64),
        "history": arrays["history"].astype(np.float32),
        "teacher": arrays["teacher"].astype(np.float16),
        "velocity": arrays["velocity"].astype(np.float16),
        "velocity_mm_s": arrays["velocity_mm_s"].astype(np.float32),
        "current_speed_mm_s": arrays["current_speed_mm_s"].astype(np.float32),
    }
    np.savez_compressed(path, **values)


def load_split_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as value:
        return {
            key: value[key].astype(np.float32)
            if key not in {"indices", "horizons"}
            else value[key].astype(np.int64)
            for key in value.files
        }


def _selected(array: torch.Tensor, source_horizons: Sequence[int], selected: Sequence[int]) -> torch.Tensor:
    indices = torch.as_tensor(
        [list(source_horizons).index(int(value)) for value in selected],
        dtype=torch.long,
        device=array.device,
    )
    return array.index_select(1, indices)


def predict_candidate(
    model: torch.nn.Module,
    model_name: str,
    history: torch.Tensor,
    horizons: Sequence[int],
) -> tuple[torch.Tensor, list[int]]:
    name = str(model_name)
    if name.startswith("T1_direct"):
        coarse_ms = int(name.replace("T1_direct", ""))
        coarse_step = coarse_ms // 4
        available = [int(value) for value in horizons if int(value) % coarse_step == 0]
        rows = []
        for horizon in available:
            current_history = history
            for _ in range(horizon // coarse_step):
                state = model.step(current_history)
                current_history = torch.cat((current_history[:, 1:], state[:, None]), dim=1)
            rows.append(state)
        return torch.stack(rows, dim=1), available
    if name == "T2_shared_multiscale":
        return torch.stack(
            [conditional_predict_horizon(model, history, int(horizon)) for horizon in horizons],
            dim=1,
        ), [int(value) for value in horizons]
    dense = rollout_base_steps(model, history, max(int(value) for value in horizons))
    indices = torch.as_tensor(
        [int(value) - 1 for value in horizons], dtype=torch.long, device=history.device
    )
    return dense.index_select(1, indices), [int(value) for value in horizons]


def _candidate_loss(
    model: torch.nn.Module,
    model_name: str,
    history: torch.Tensor,
    teacher: torch.Tensor,
    velocity: torch.Tensor,
    horizons: Sequence[int],
    decoder: torch.nn.Module,
) -> tuple[torch.Tensor, dict[str, float]]:
    name = str(model_name)
    if name.startswith("T1_direct"):
        direct_step = int(name.replace("T1_direct", "")) // 4
        index = list(horizons).index(direct_step)
        prediction = model.step(history)
        latent = torch.nn.functional.mse_loss(prediction, teacher[:, index])
        behavior = torch.nn.functional.mse_loss(decoder(prediction), velocity[:, index])
        total = latent + behavior
        return total, {"latent": float(latent.detach()), "behavior": float(behavior.detach())}
    if name == "T2_shared_multiscale":
        selected = [1, 4, 8, 16, 32]
        predictions = torch.stack(
            [model.direct(history[:, -1], step) for step in selected], dim=1
        )
        targets = _selected(teacher, horizons, selected)
        targets_velocity = _selected(velocity, horizons, selected)
        latent = torch.nn.functional.mse_loss(predictions, targets)
        behavior = torch.nn.functional.mse_loss(decoder(predictions), targets_velocity)
        total = latent + behavior
        return total, {"latent": float(latent.detach()), "behavior": float(behavior.detach())}
    if name.startswith("S"):
        one_mean, log_variance = model.distribution(history)
        one_target = teacher[:, list(horizons).index(1)]
        nll = 0.5 * (
            log_variance + torch.square(one_target - one_mean) / torch.exp(log_variance)
        ).mean()
        behavior_horizons = [16, 32, 64, 96]
        prediction, _ = predict_candidate(model, name, history, behavior_horizons)
        target_velocity = _selected(velocity, horizons, behavior_horizons)
        behavior = torch.nn.functional.mse_loss(decoder(prediction), target_velocity)
        total = nll + behavior
        return total, {"latent_nll": float(nll.detach()), "behavior": float(behavior.detach())}
    predictions, available = predict_candidate(model, name, history, horizons)
    targets = _selected(teacher, horizons, available)
    targets_velocity = _selected(velocity, horizons, available)
    latent = torch.nn.functional.mse_loss(predictions, targets)
    behavior = torch.nn.functional.mse_loss(decoder(predictions), targets_velocity)
    total = latent + behavior
    return total, {"latent": float(latent.detach()), "behavior": float(behavior.detach())}


@torch.no_grad()
def validation_loss(
    model: torch.nn.Module,
    model_name: str,
    decoder: torch.nn.Module,
    arrays: Mapping[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int,
) -> float:
    model.eval()
    weighted = 0.0
    count = 0
    horizons = arrays["horizons"].tolist()
    for start in range(0, len(arrays["history"]), int(batch_size)):
        stop = min(len(arrays["history"]), start + int(batch_size))
        history = torch.from_numpy(arrays["history"][start:stop]).to(device)
        teacher = torch.from_numpy(arrays["teacher"][start:stop]).to(device)
        velocity = torch.from_numpy(arrays["velocity"][start:stop]).to(device)
        loss, _ = _candidate_loss(model, model_name, history, teacher, velocity, horizons, decoder)
        weighted += float(loss.cpu()) * (stop - start)
        count += stop - start
    return weighted / count


def fit_candidate(
    model: torch.nn.Module,
    model_name: str,
    decoder: torch.nn.Module,
    train: Mapping[str, np.ndarray],
    validation: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    device: torch.device,
    output_dir: Path,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    spec = config["f_structural"]
    decoder.eval()
    for parameter in decoder.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(spec["candidate_learning_rate"]),
        weight_decay=float(spec["candidate_weight_decay"]),
    )
    dataset = ArrayIndexDataset(len(train["history"]))
    generator = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=int(spec["candidate_batch_size"]),
        shuffle=True,
        generator=generator,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    best = math.inf
    patience = 0
    history_rows: list[dict[str, Any]] = []
    horizons = train["horizons"].tolist()
    for epoch in range(int(spec["candidate_epochs"])):
        model.train()
        total_sum = 0.0
        count = 0
        for indices in loader:
            selected = indices.numpy()
            state = torch.from_numpy(train["history"][selected]).to(device)
            teacher = torch.from_numpy(train["teacher"][selected]).to(device)
            velocity = torch.from_numpy(train["velocity"][selected]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = _candidate_loss(
                model, model_name, state, teacher, velocity, horizons, decoder
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite candidate loss: {model_name}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(spec["candidate_gradient_clip"])
            )
            optimizer.step()
            total_sum += float(loss.detach().cpu()) * len(selected)
            count += len(selected)
        val_loss = validation_loss(
            model,
            model_name,
            decoder,
            validation,
            device,
            batch_size=int(spec["candidate_batch_size"]),
        )
        row = {
            "epoch": epoch + 1,
            "training_objective": total_sum / count,
            "validation_objective": val_loss,
        }
        history_rows.append(row)
        checkpoint = {
            "model_state": model.state_dict(),
            "model_name": model_name,
            "seed": int(seed),
            "epoch": epoch + 1,
            "parameter_count": parameter_count(model),
            "selection_split": "validation",
        }
        torch.save(checkpoint, output_dir / "last_checkpoint.pt")
        if val_loss < best - 1e-7:
            best = val_loss
            patience = 0
            torch.save(checkpoint, output_dir / "best_checkpoint.pt")
        else:
            patience += 1
        (output_dir / "training_history.json").write_text(
            json.dumps(history_rows, indent=2), encoding="utf-8"
        )
        if patience >= int(spec["candidate_patience"]):
            break
    checkpoint = load_checkpoint(output_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return history_rows


@torch.no_grad()
def evaluate_candidate(
    model: torch.nn.Module,
    model_name: str,
    decoder: torch.nn.Module,
    arrays: Mapping[str, np.ndarray],
    latent_scale: np.ndarray,
    device: torch.device,
    *,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    prediction_rows: list[np.ndarray] = []
    available: list[int] | None = None
    requested = arrays["horizons"].tolist()
    for start in range(0, len(arrays["history"]), int(batch_size)):
        stop = min(len(arrays["history"]), start + int(batch_size))
        history = torch.from_numpy(arrays["history"][start:stop]).to(device)
        prediction, current_available = predict_candidate(model, model_name, history, requested)
        if available is None:
            available = current_available
        elif available != current_available:
            raise AssertionError("Candidate horizon availability changed by batch.")
        prediction_rows.append(prediction.cpu().numpy())
    assert available is not None
    prediction = np.concatenate(prediction_rows)
    indices = [requested.index(value) for value in available]
    teacher = arrays["teacher"][:, indices]
    velocity = arrays["velocity"][:, indices]
    current = arrays["history"][:, -1]
    decoder_weight = decoder.weight.detach().cpu().numpy()
    transition = transition_metric_rows(
        current,
        teacher,
        prediction,
        decoder_weight,
        available,
    )
    scale = np.asarray(latent_scale, dtype=np.float64).reshape(1, 1, -1)
    normalized_squared = np.square((prediction - teacher) / scale).mean(axis=-1)
    identity_squared = np.square((current[:, None] - teacher) / scale).mean(axis=-1)
    bias = decoder.bias.detach().cpu().numpy()
    decoded = prediction @ decoder_weight.T + bias
    output_rows = []
    for index, step in enumerate(available):
        f_nrmse = float(np.sqrt(normalized_squared[:, index].mean()))
        i_nrmse = float(np.sqrt(identity_squared[:, index].mean()))
        output_rows.append(
            {
                **transition[index],
                "horizon_ms": 4 * int(step),
                "latent_nrmse": f_nrmse,
                "identity_latent_nrmse": i_nrmse,
                "normalized_latent_f_gain": (i_nrmse - f_nrmse) / (i_nrmse + 1e-8),
                "behavior_mean_r2": float(
                    regression_metrics(velocity[:, index], decoded[:, index])["mean_r2"]
                ),
            }
        )
    return {"horizons": output_rows, "available_horizon_steps": available}


@torch.no_grad()
def evaluate_f0_dynamics(
    dynamics: torch.nn.Module,
    decoder: torch.nn.Module,
    arrays: Mapping[str, np.ndarray],
    latent_scale: np.ndarray,
    device: torch.device,
    *,
    batch_size: int,
) -> dict[str, Any]:
    predictions = []
    horizons = arrays["horizons"].tolist()
    maximum = max(horizons)
    selected = torch.as_tensor([value - 1 for value in horizons], dtype=torch.long, device=device)
    for start in range(0, len(arrays["history"]), int(batch_size)):
        stop = min(len(arrays["history"]), start + int(batch_size))
        current = torch.from_numpy(arrays["history"][start:stop, -1]).to(device)
        rollout = rollout_dynamics(dynamics, current, maximum)
        predictions.append(rollout.index_select(1, selected).cpu().numpy())
    prediction = np.concatenate(predictions)

    class FixedPrediction(torch.nn.Module):
        pass

    current = arrays["history"][:, -1]
    weight = decoder.weight.detach().cpu().numpy()
    bias = decoder.bias.detach().cpu().numpy()
    transition = transition_metric_rows(
        current, arrays["teacher"], prediction, weight, horizons
    )
    scale = np.asarray(latent_scale, dtype=np.float64).reshape(1, 1, -1)
    normalized_squared = np.square((prediction - arrays["teacher"]) / scale).mean(axis=-1)
    identity_squared = np.square(
        (current[:, None] - arrays["teacher"]) / scale
    ).mean(axis=-1)
    decoded = prediction @ weight.T + bias
    rows = []
    for index, step in enumerate(horizons):
        f_nrmse = float(np.sqrt(normalized_squared[:, index].mean()))
        i_nrmse = float(np.sqrt(identity_squared[:, index].mean()))
        rows.append(
            {
                **transition[index],
                "horizon_ms": 4 * int(step),
                "latent_nrmse": f_nrmse,
                "identity_latent_nrmse": i_nrmse,
                "normalized_latent_f_gain": (i_nrmse - f_nrmse) / (i_nrmse + 1e-8),
                "behavior_mean_r2": float(
                    regression_metrics(arrays["velocity"][:, index], decoded[:, index])["mean_r2"]
                ),
            }
        )
    return {"horizons": rows, "available_horizon_steps": horizons}


def residual_statistics(
    current: np.ndarray,
    predicted: np.ndarray,
    teacher: np.ndarray,
    train_current: np.ndarray,
    speed_mm_s: np.ndarray,
    acf_lags: Sequence[int],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    current = np.asarray(current, dtype=np.float64)
    residual = np.asarray(teacher, dtype=np.float64) - np.asarray(predicted, dtype=np.float64)
    covariance = np.cov(residual, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
    fraction = eigenvalues / max(eigenvalues.sum(), 1e-12)
    cumulative = np.cumsum(fraction)
    correlation = np.corrcoef(residual, rowvar=False)
    off_diagonal = correlation[~np.eye(correlation.shape[0], dtype=bool)]
    acf = []
    centered = residual - residual.mean(axis=0)
    for lag in acf_lags:
        numerator = np.sum(centered[:-lag] * centered[lag:], axis=0)
        denominator = np.sqrt(
            np.sum(np.square(centered[:-lag]), axis=0)
            * np.sum(np.square(centered[lag:]), axis=0)
        )
        acf.append(numerator / np.maximum(denominator, 1e-12))
    acf_array = np.asarray(acf)
    _, _, vh = np.linalg.svd(
        np.asarray(train_current, dtype=np.float64) - np.mean(train_current, axis=0),
        full_matrices=False,
    )
    pc1 = (current - np.mean(train_current, axis=0)) @ vh[0]
    residual_norm = np.linalg.norm(residual, axis=1)
    state_norm = np.linalg.norm(current, axis=1)
    correlations = {
        "residual_norm_vs_state_norm_spearman": float(spearmanr(residual_norm, state_norm).statistic),
        "residual_norm_vs_speed_spearman": float(spearmanr(residual_norm, speed_mm_s).statistic),
        "residual_norm_vs_train_pc1_spearman": float(spearmanr(residual_norm, pc1).statistic),
    }
    low, high = np.quantile(state_norm, [0.2, 0.8])
    low_variance = float(np.mean(np.var(residual[state_norm <= low], axis=0)))
    high_variance = float(np.mean(np.var(residual[state_norm >= high], axis=0)))
    mean_standardized = residual.mean(axis=0) / np.maximum(residual.std(axis=0), 1e-12)
    result = {
        "n_test_origins": int(len(current)),
        "residual_mean_norm": float(np.linalg.norm(residual.mean(axis=0))),
        "max_abs_standardized_dimension_mean": float(np.max(np.abs(mean_standardized))),
        "mean_dimension_variance": float(np.mean(np.var(residual, axis=0))),
        "covariance_effective_rank": float(
            np.square(eigenvalues.sum()) / max(np.square(eigenvalues).sum(), 1e-12)
        ),
        "covariance_pc1_fraction": float(cumulative[0]),
        "covariance_pc1_2_fraction": float(cumulative[min(1, len(cumulative) - 1)]),
        "covariance_pc1_4_fraction": float(cumulative[min(3, len(cumulative) - 1)]),
        "covariance_pc1_8_fraction": float(cumulative[min(7, len(cumulative) - 1)]),
        "covariance_components_80": int(np.searchsorted(cumulative, 0.8) + 1),
        "covariance_components_90": int(np.searchsorted(cumulative, 0.9) + 1),
        "covariance_components_95": int(np.searchsorted(cumulative, 0.95) + 1),
        "mean_abs_cross_dimension_correlation": float(np.mean(np.abs(off_diagonal))),
        "max_abs_cross_dimension_correlation": float(np.max(np.abs(off_diagonal))),
        "mean_abs_temporal_acf_nonzero_lags": float(np.mean(np.abs(acf_array))),
        "lag1_temporal_acf_mean": float(acf_array[0].mean()),
        "lag1_temporal_acf_mean_abs": float(np.abs(acf_array[0]).mean()),
        "state_norm_top_bottom_residual_variance_ratio": high_variance / max(low_variance, 1e-12),
        **correlations,
    }
    details = {
        "residual_mean_per_dimension": residual.mean(axis=0),
        "residual_variance_per_dimension": np.var(residual, axis=0),
        "covariance": covariance,
        "covariance_eigenvalues": eigenvalues,
        "covariance_cumulative_fraction": cumulative,
        "acf_lags": np.asarray(acf_lags, dtype=np.int64),
        "acf_per_dimension": acf_array,
    }
    return result, details


@torch.no_grad()
def stochastic_calibration(
    model: GaussianTransition,
    arrays: Mapping[str, np.ndarray],
    device: torch.device,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    requested = [1, 16, 32, 64]
    available = arrays["horizons"].tolist()
    count = min(5000, len(arrays["history"]))
    selected_rows = np.linspace(0, len(arrays["history"]) - 1, count).round().astype(int)
    history = torch.from_numpy(arrays["history"][selected_rows]).to(device)
    teacher = arrays["teacher"][selected_rows]
    one_mean_tensor, one_log_variance_tensor = model.distribution(history)
    one_mean = one_mean_tensor.cpu().numpy()
    one_variance = np.exp(one_log_variance_tensor.cpu().numpy())
    samples = int(config["f_structural"]["stochastic_samples"])
    generator = torch.Generator(device=device).manual_seed(20260904)
    state_history = history[:, None].expand(-1, samples, -1, -1).reshape(
        count * samples, history.shape[1], history.shape[2]
    )
    captured: dict[int, np.ndarray] = {}
    for step in range(1, max(requested) + 1):
        mean, log_variance = model.distribution(state_history)
        noise = torch.randn(mean.shape, generator=generator, device=device)
        state = mean + torch.exp(0.5 * log_variance) * noise
        state_history = torch.cat((state_history[:, 1:], state[:, None]), dim=1)
        if step in requested:
            captured[step] = state.reshape(count, samples, -1).cpu().numpy()
    rows = []
    levels = [float(value) for value in config["f_structural"]["coverage_levels"]]
    for step in requested:
        target = teacher[:, available.index(step)]
        draws = captured[step]
        mean = draws.mean(axis=1)
        variance = draws.var(axis=1, ddof=1) + 1e-8
        row: dict[str, Any] = {
            "horizon_steps": step,
            "horizon_ms": 4 * step,
            "calibration_origins": count,
            "trajectory_samples": samples,
            "predictive_mean_latent_rmse": float(np.sqrt(np.mean(np.square(mean - target)))),
            "mean_predictive_variance": float(variance.mean()),
            "moment_matched_gaussian_nll": float(
                np.mean(0.5 * (np.log(2 * np.pi * variance) + np.square(target - mean) / variance))
            ),
        }
        if step == 1:
            row["analytic_gaussian_nll"] = float(
                np.mean(
                    0.5
                    * (
                        np.log(2 * np.pi * one_variance)
                        + np.square(target - one_mean) / one_variance
                    )
                )
            )
        for level in levels:
            quantile = float(norm.ppf((1.0 + level) / 2.0))
            if step == 1:
                covered = np.abs(target - one_mean) <= quantile * np.sqrt(one_variance)
            else:
                covered = np.abs(target - mean) <= quantile * np.sqrt(variance)
            row[f"coverage_{int(level * 100)}"] = float(covered.mean())
        rows.append(row)
    return rows
