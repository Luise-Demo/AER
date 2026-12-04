"""Strict source-frozen Indy Phase-B evaluation with analysis-only oracles.

The formal path never fits target data.  Target-train/validation fitting is
isolated under explicitly labelled oracle/control fields and artifacts.
"""

from __future__ import annotations



import argparse
import copy
import csv
import hashlib

import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import Ridge
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils.local_artifacts import load_checkpoint
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import (  # noqa: E402
    AlignedSplit,
    CausalWindowDataset,
    NormalizationStats,
    absolute_path,
    align_and_normalize,
    fit_normalization,
    load_config,
    prepare_splits,
    write_json,
)
from src.body.evaluation.evaluate_m6_transition_attribution import (  # noqa: E402
    _evaluate_paired,
    _fit_train_latent_scale,
    _load_model,
)
from src.body.evaluation.reaching_drift_metrics import (  # noqa: E402
    behavior_conditioned_latent_drift,
    extract_consecutive_latents,
    fit_oracle_linear_dynamics,
    latent_distribution_drift,
    latent_distribution_summary,
    observation_drift,
    observation_summary,
    one_step_transition_alignment,
    operator_drift,
    target_oracle_neural_stats,
)
from src.body.evaluation.reaching_metrics import (  # noqa: E402
    denormalize_velocity,
    regression_metrics,
)
from src.body.models.reaching_decoders import (  # noqa: E402
    DirectGRUDecoder,
    LatentVelocityModel,
    rollout_dynamics,
)
from src.body.trainers.reaching import evaluate_direct_gru, resolve_device, set_seed  # noqa: E402
from src.body.trainers.reaching_dynamics import (  # noqa: E402
    _sequence_steps,
    evaluate_current_only,
    evaluate_direct_future_gru,
)


SCHEMA_VERSION = 2
FORMAL_NAMES = {
    "gru_current": "GRU-current",
    "gru_future": "GRU-future-MH-dense-[0:4:384ms]",
    "m3": "M3",
    "m6": "M6-nonlinear",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/reaching/phaseB_cross_session_drift.yaml"
    )
    parser.add_argument("--mode", choices=("source", "smoke", "full"), default="smoke")
    parser.add_argument("--session", action="append")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stats(value: Mapping[str, Any]) -> NormalizationStats:
    return NormalizationStats(
        **{key: np.asarray(item, dtype=np.float64) for key, item in value.items()}
    )


def _json_observation(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: np.asarray(item).astype(float).tolist()
        if isinstance(item, np.ndarray)
        else float(item)
        for key, item in value.items()
    }


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            for key in (
                "signed_days_from_source",
                "abs_days_from_source",
                "num_M1_channels",
                "num_total_channels",
            ):
                row[key] = int(row[key])
            row["usable"] = str(row["usable"]).lower() == "true"
            rows.append(row)
    return rows


def select_smoke_sessions(
    rows: Sequence[Mapping[str, Any]], source_session: str, count: int
) -> list[str]:
    """Choose near/medium/far targets only from elapsed-day rank."""

    targets = sorted(
        [row for row in rows if row["usable"] and row["session_id"] != source_session],
        key=lambda row: (int(row["abs_days_from_source"]), str(row["session_id"])),
    )
    if len(targets) < int(count):
        raise ValueError("Insufficient usable target sessions for smoke selection.")
    indices = np.linspace(0, len(targets) - 1, int(count)).round().astype(int)
    return [str(targets[index]["session_id"]) for index in indices]


def _source_paths(
    config: Mapping[str, Any], output_root: Path, source: str, seed: int
) -> dict[str, Path]:
    phase = absolute_path(config["outputs"]["control_root"]) / source / "M1"
    return {
        "gru_current": output_root
        / "source_models"
        / source
        / "M1"
        / "gru"
        / f"seed{seed}",
        "gru_future": phase / "direct_future_gru" / f"seed{seed}",
        "m3": phase / "latent" / "m3_no_dynamics" / f"seed{seed}",
        "m6": phase / "latent" / "m6_nonlinear_future" / f"seed{seed}",
    }


def _checkpoint_bundle(
    config: Mapping[str, Any], output_root: Path, source: str, seed: int
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for name, directory in _source_paths(config, output_root, source, seed).items():
        checkpoint = directory / "best_checkpoint.pt"
        metrics = directory / "metrics.json"
        if not checkpoint.exists() or not metrics.exists():
            raise FileNotFoundError(f"Missing Phase-B source model: {checkpoint}")
        output[name] = {
            "directory": directory,
            "checkpoint": checkpoint,
            "metrics_path": metrics,
            "metrics": _read_json(metrics),
            "checkpoint_sha256": _sha256(checkpoint),
        }
    return output


def _load_current_gru(
    path: Path, config: Mapping[str, Any], input_dim: int, device: torch.device
) -> DirectGRUDecoder:
    spec = config["gru"]
    model = DirectGRUDecoder(
        input_dim,
        projection_dim=int(spec["projection_dim"]),
        hidden_dim=int(spec["hidden_dim"]),
        num_layers=int(spec["num_layers"]),
        dropout=float(spec["dropout"]),
    ).to(device)
    checkpoint = load_checkpoint(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def _load_future_gru(
    path: Path, config: Mapping[str, Any], input_dim: int, device: torch.device
) -> DirectGRUDecoder:
    spec = config["latent_model"]
    checkpoint = load_checkpoint(path, map_location=device, weights_only=False)
    future_steps = int(checkpoint["future_steps"])
    model = DirectGRUDecoder(
        input_dim,
        projection_dim=int(spec["projection_dim"]),
        hidden_dim=int(spec["hidden_dim"]),
        num_layers=int(spec["num_layers"]),
        dropout=float(spec["dropout"]),
        future_steps=future_steps,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def _source_contract(
    config: Mapping[str, Any], output_root: Path, registry: Sequence[str]
) -> tuple[NormalizationStats, float, dict[str, Any]]:
    source = str(config["cross_session"]["source_session"])
    dataset = _read_json(
        absolute_path(config["outputs"]["control_root"])
        / source
        / "M1"
        / "dataset_metadata.json"
    )
    if list(dataset["channel_names"]) != list(registry):
        raise ValueError("Common M1 registry is not the source checkpoint channel order.")
    rows = []
    normalization: dict[str, Any] | None = None
    lag: float | None = None
    for seed in [int(value) for value in config["training"]["seeds"]]:
        bundle = _checkpoint_bundle(config, output_root, source, seed)
        for name, item in bundle.items():
            metrics = item["metrics"]
            current_norm = metrics["normalization"]
            current_lag = float(metrics["selected_behavior_lag_ms"])
            if normalization is None:
                normalization = current_norm
                lag = current_lag
            else:
                for key in normalization:
                    if not np.array_equal(
                        np.asarray(normalization[key]), np.asarray(current_norm[key])
                    ):
                        raise ValueError(f"Source normalization mismatch: {name}/seed{seed}")
                if current_lag != lag:
                    raise ValueError("Source behavior lag differs across source models.")
            state = load_checkpoint(
                item["checkpoint"], map_location="cpu", weights_only=False
            )["model_state"]
            projection_key = next(
                key for key in state if key.endswith("projection.0.weight")
            )
            input_dim = int(state[projection_key].shape[1])
            if input_dim != len(registry):
                raise ValueError(f"Checkpoint input dimension mismatch: {name}/seed{seed}")
            rows.append(
                {
                    "model": FORMAL_NAMES[name],
                    "seed": seed,
                    "checkpoint": str(item["checkpoint"].resolve()),
                    "checkpoint_sha256": item["checkpoint_sha256"],
                    "input_channels": input_dim,
                    "source_lag_ms": current_lag,
                }
            )
    assert normalization is not None and lag is not None
    report = {
        "source_session": source,
        "registry_exactly_matches_source_checkpoint_order": True,
        "num_common_M1_channels": len(registry),
        "registry_triggered_retraining_required": False,
        "independent_gru_current_newly_trained_for_phaseB": True,
        "all_source_models_share_normalization": True,
        "all_source_models_share_lag": True,
        "source_behavior_lag_ms": lag,
        "models": rows,
    }
    write_json(output_root / "source_checkpoint_compatibility.json", report)
    return _stats(normalization), lag, report


def _selected_metrics(
    metrics: Mapping[str, Any], steps: Sequence[int]
) -> dict[str, Any]:
    return {str(step): dict(metrics[str(step)]) for step in steps}


@torch.no_grad()
def _extract_f_training_arrays(
    model: LatentVelocityModel,
    split: AlignedSplit,
    config: Mapping[str, Any],
    device: torch.device,
    *,
    sample_step: int,
) -> dict[str, np.ndarray]:
    sequence_steps = _sequence_steps(config)
    future_steps = int(config["evaluation"]["rollout_steps"])
    dataset = CausalWindowDataset(
        split,
        sequence_steps=sequence_steps,
        future_steps=future_steps,
        sample_step=int(sample_step),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
    )
    current_rows, teacher_rows, velocity_rows = [], [], []
    model.eval()
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        sequence = model.encoder(x)
        current_rows.append(sequence[:, sequence_steps - 1].cpu().numpy())
        teacher_rows.append(
            sequence[:, sequence_steps : sequence_steps + future_steps].cpu().numpy()
        )
        velocity_rows.append(batch["velocity"][:, 1:].numpy())
    return {
        "current": np.concatenate(current_rows).astype(np.float32),
        "teacher": np.concatenate(teacher_rows).astype(np.float32),
        "future_velocity": np.concatenate(velocity_rows).astype(np.float32),
    }


def _f_loss_batches(
    dynamics: torch.nn.Module,
    decoder: torch.nn.Module,
    arrays: Mapping[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int,
) -> float:
    losses = []
    dynamics.eval()
    with torch.no_grad():
        for start in range(0, len(arrays["current"]), int(batch_size)):
            stop = min(len(arrays["current"]), start + int(batch_size))
            current = torch.from_numpy(arrays["current"][start:stop]).to(device)
            teacher = torch.from_numpy(arrays["teacher"][start:stop]).to(device)
            velocity = torch.from_numpy(arrays["future_velocity"][start:stop]).to(device)
            prediction = rollout_dynamics(dynamics, current, teacher.shape[1])
            loss = torch.nn.functional.mse_loss(prediction, teacher)
            loss = loss + torch.nn.functional.mse_loss(decoder(prediction), velocity)
            losses.append(float(loss.cpu()) * (stop - start))
    return float(np.sum(losses) / len(arrays["current"]))


def _fit_target_f_oracle(
    source_model: LatentVelocityModel,
    train_arrays: Mapping[str, np.ndarray],
    validation_arrays: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    device: torch.device,
    *,
    seed: int,
    artifact_dir: Path,
    force: bool,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint_path = artifact_dir / "target_f_oracle.pt"
    history_path = artifact_dir / "target_f_oracle_history.json"
    if checkpoint_path.exists() and history_path.exists() and not force:
        dynamics = copy.deepcopy(source_model.dynamics).to(device)
        state = load_checkpoint(checkpoint_path, map_location=device, weights_only=False)
        dynamics.load_state_dict(state["model_state"])
        return dynamics, _read_json(history_path)[-1]
    if source_model.dynamics is None:
        raise ValueError("M6 source checkpoint has no dynamics module.")
    set_seed(seed, bool(config["training"].get("deterministic", True)))
    dynamics = copy.deepcopy(source_model.dynamics).to(device)
    decoder = source_model.velocity_decoder
    decoder.eval()
    for parameter in decoder.parameters():
        parameter.requires_grad_(False)
    spec = config["cross_session"]
    optimizer = torch.optim.AdamW(
        dynamics.parameters(),
        lr=float(spec["target_f_learning_rate"]),
        weight_decay=float(spec["target_f_weight_decay"]),
    )
    dataset = TensorDataset(
        torch.from_numpy(train_arrays["current"]),
        torch.from_numpy(train_arrays["teacher"]),
        torch.from_numpy(train_arrays["future_velocity"]),
    )
    generator = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=int(spec["target_f_batch_size"]),
        shuffle=True,
        generator=generator,
    )
    best_loss = math.inf
    patience = 0
    history: list[dict[str, Any]] = []
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(int(spec["target_f_epochs"])):
        dynamics.train()
        weighted_loss = 0.0
        count = 0
        for current, teacher, velocity in loader:
            current = current.to(device, non_blocking=True)
            teacher = teacher.to(device, non_blocking=True)
            velocity = velocity.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = rollout_dynamics(dynamics, current, teacher.shape[1])
            latent_loss = torch.nn.functional.mse_loss(prediction, teacher)
            behavior_loss = torch.nn.functional.mse_loss(decoder(prediction), velocity)
            loss = latent_loss + behavior_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                dynamics.parameters(), float(spec["target_f_gradient_clip"])
            )
            optimizer.step()
            weighted_loss += float(loss.detach().cpu()) * len(current)
            count += len(current)
        validation_loss = _f_loss_batches(
            dynamics,
            decoder,
            validation_arrays,
            device,
            batch_size=int(spec["target_f_batch_size"]),
        )
        row = {
            "epoch": epoch + 1,
            "train_total_loss": weighted_loss / count,
            "validation_total_loss": validation_loss,
        }
        history.append(row)
        if validation_loss < best_loss - 1e-7:
            best_loss = validation_loss
            patience = 0
            torch.save(
                {
                    "model_state": dynamics.state_dict(),
                    "epoch": epoch + 1,
                    "initialized_from_source_F": True,
                    "analysis_only": True,
                },
                checkpoint_path,
            )
        else:
            patience += 1
        write_json(history_path, history)
        if patience >= int(spec["target_f_patience"]):
            break
    best = load_checkpoint(checkpoint_path, map_location=device, weights_only=False)
    dynamics.load_state_dict(best["model_state"])
    summary = {
        **history[-1],
        "best_epoch": int(best["epoch"]),
        "best_validation_total_loss": float(best_loss),
    }
    return dynamics, summary


@torch.no_grad()
def _evaluate_dynamics_candidate(
    dynamics: torch.nn.Module,
    decoder: torch.nn.Module,
    current: np.ndarray,
    teacher_selected: np.ndarray,
    truth_mm_s: np.ndarray,
    source_stats: NormalizationStats,
    source_scale: np.ndarray,
    horizon_steps: Sequence[int],
    device: torch.device,
    *,
    batch_size: int,
) -> dict[str, Any]:
    selected = np.asarray([int(step) - 1 for step in horizon_steps], dtype=np.int64)
    prediction_rows = []
    latent_error_rows = []
    dynamics.eval()
    for start in range(0, len(current), int(batch_size)):
        stop = min(len(current), start + int(batch_size))
        initial = torch.from_numpy(current[start:stop]).to(device)
        rollout = rollout_dynamics(dynamics, initial, max(horizon_steps))
        chosen = rollout[:, selected]
        prediction_rows.append(decoder(chosen).cpu().numpy())
        latent_error_rows.append(
            (
                (chosen.cpu().numpy() - teacher_selected[start:stop])
                / np.maximum(source_scale, 1e-8)[None, None, :]
            )
            ** 2
        )
    prediction = denormalize_velocity(np.concatenate(prediction_rows), source_stats)
    latent_error = np.concatenate(latent_error_rows)
    return {
        "behavior": {
            str(step): regression_metrics(truth_mm_s[:, index], prediction[:, index])
            for index, step in enumerate(horizon_steps)
        },
        "normalized_latent_rmse": {
            str(step): float(np.sqrt(latent_error[:, index].mean()))
            for index, step in enumerate(horizon_steps)
        },
    }


def _select_ridge_decoder(
    train_latent: np.ndarray,
    train_velocity: np.ndarray,
    validation_latent: np.ndarray,
    validation_velocity: np.ndarray,
    alphas: Sequence[float],
) -> tuple[Ridge, dict[str, Any]]:
    rows = []
    best: Ridge | None = None
    best_score = -math.inf
    for alpha in alphas:
        model = Ridge(alpha=float(alpha), fit_intercept=True, solver="lsqr")
        model.fit(train_latent, train_velocity)
        metric = regression_metrics(validation_velocity, model.predict(validation_latent))
        rows.append({"alpha": float(alpha), "validation": metric})
        if float(metric["mean_r2"]) > best_score:
            best_score = float(metric["mean_r2"])
            best = model
    assert best is not None
    return best, {
        "selection_split": "target-validation",
        "fit_split": "target-train",
        "selected_alpha": float(best.alpha),
        "candidates": rows,
        "analysis_only": True,
    }


def _select_linear_transition(
    train_latent: np.ndarray,
    validation_latent: np.ndarray,
    source_scale: np.ndarray,
    alphas: Sequence[float],
    maximum_pairs: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = []
    best: dict[str, Any] | None = None
    best_loss = math.inf
    for alpha in alphas:
        model = fit_oracle_linear_dynamics(
            train_latent, alpha=float(alpha), maximum_pairs=maximum_pairs
        )
        prediction = validation_latent[:-1] @ np.asarray(model["coefficient"]).T
        prediction += np.asarray(model["intercept"])
        error = (prediction - validation_latent[1:]) / np.maximum(source_scale, 1e-8)
        nrmse = float(np.sqrt(np.mean(error**2)))
        rows.append({"alpha": float(alpha), "validation_one_step_nrmse": nrmse})
        if nrmse < best_loss:
            best_loss = nrmse
            best = model
    assert best is not None
    return best, {
        "fit_split": "train",
        "selection_split": "validation",
        "selected_alpha": float(best["alpha"]),
        "validation_one_step_nrmse": best_loss,
        "candidates": rows,
        "analysis_only": True,
    }


def _linear_rollout_selected(
    model: Mapping[str, Any],
    current: np.ndarray,
    teacher_selected: np.ndarray,
    source_scale: np.ndarray,
    horizon_steps: Sequence[int],
) -> dict[str, float]:
    state = np.asarray(current, dtype=np.float64)
    coefficient = np.asarray(model["coefficient"], dtype=np.float64)
    intercept = np.asarray(model["intercept"], dtype=np.float64)
    requested = {int(step): index for index, step in enumerate(horizon_steps)}
    output = {}
    for step in range(1, max(requested) + 1):
        state = state @ coefficient.T + intercept
        if step in requested:
            error = (
                state - teacher_selected[:, requested[step]]
            ) / np.maximum(source_scale, 1e-8)
            output[str(step)] = float(np.sqrt(np.mean(error**2)))
    return output


def _save_linear(path: Path, model: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        coefficient=np.asarray(model["coefficient"]),
        intercept=np.asarray(model["intercept"]),
        alpha=np.asarray(model["alpha"]),
        num_fit_pairs=np.asarray(model["num_fit_pairs"]),
    )


def _load_linear(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as value:
        return {
            "coefficient": value["coefficient"],
            "intercept": value["intercept"],
            "alpha": float(value["alpha"]),
            "num_fit_pairs": int(value["num_fit_pairs"]),
        }


def _latent_train_val(
    model: LatentVelocityModel,
    aligned: Mapping[str, AlignedSplit],
    config: Mapping[str, Any],
    device: torch.device,
    maximum: int,
) -> dict[str, dict[str, np.ndarray]]:
    output = {}
    for split_name in ("train", "validation"):
        values = extract_consecutive_latents(
            model,
            aligned[split_name],
            config,
            device,
            maximum_samples=maximum,
        )
        values["velocity_mm_s"] = aligned[split_name].velocity_mm_s[values["indices"]]
        output[split_name] = values
    return output


def _lag_oracle(
    config: Mapping[str, Any],
    splits: Mapping[str, Any],
    source_stats: NormalizationStats,
    models: Sequence[DirectGRUDecoder],
    device: torch.device,
    source_lag: float,
    is_source: bool,
) -> tuple[float, dict[str, Any], Mapping[str, AlignedSplit]]:
    if is_source:
        aligned, _ = align_and_normalize(
            splits,
            lag_ms=source_lag,
            stride_ms=float(config["preprocessing"]["stride_ms"]),
            stats=source_stats,
        )
        return source_lag, {
            "analysis_only": True,
            "selection_split": "source-fixed",
            "selected_lag_ms": source_lag,
            "lag_shift_from_source_ms": 0.0,
            "candidates": [],
        }, aligned
    candidates = []
    selected_aligned: Mapping[str, AlignedSplit] | None = None
    best_lag = source_lag
    best_score = -math.inf
    for lag in config["cross_session"]["target_lag_candidates_ms"]:
        aligned, _ = align_and_normalize(
            splits,
            lag_ms=float(lag),
            stride_ms=float(config["preprocessing"]["stride_ms"]),
            stats=source_stats,
        )
        scores = [
            float(evaluate_direct_gru(model, aligned["validation"], source_stats, config, device)[0]["mean_r2"])
            for model in models
        ]
        score = float(np.mean(scores))
        candidates.append({"lag_ms": float(lag), "seed_mean_validation_R2": score, "seed_values": scores})
        if score > best_score:
            best_score = score
            best_lag = float(lag)
            selected_aligned = aligned
    assert selected_aligned is not None
    return best_lag, {
        "analysis_only": True,
        "uses_target_labels": True,
        "fit_split": "none",
        "selection_split": "target-validation",
        "test_used_for_selection": False,
        "selected_lag_ms": best_lag,
        "lag_shift_from_source_ms": best_lag - source_lag,
        "candidates": candidates,
    }, selected_aligned


def _evaluate_session(
    *,
    session_row: Mapping[str, Any],
    config: Mapping[str, Any],
    output_root: Path,
    registry: Sequence[str],
    source_stats: NormalizationStats,
    source_lag: float,
    device: torch.device,
    force: bool,
) -> dict[str, Any]:
    session = str(session_row["session_id"])
    source = str(config["cross_session"]["source_session"])
    is_source = session == source
    directory = output_root / "sessions" / session
    result_path = directory / "result.json"
    marker_path = directory / "complete.json"
    if result_path.exists() and marker_path.exists() and not force:
        result = _read_json(result_path)
        marker = _read_json(marker_path)
        if result.get("schema_version") == SCHEMA_VERSION and marker.get("complete"):
            print(f"session={session} complete=true skip")
            return result
    directory.mkdir(parents=True, exist_ok=True)
    session_config = copy.deepcopy(config)
    session_config["data"]["neural_region"] = "M1"
    session_config["data"]["channel_registry"] = list(registry)
    splits, metadata = prepare_splits(session_config, session_override=session, use_cache=True)
    target_stats = fit_normalization(splits["train"])
    target_stat = target_oracle_neural_stats(source_stats, target_stats)
    aligned_source, _ = align_and_normalize(
        splits,
        lag_ms=source_lag,
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        stats=source_stats,
    )
    aligned_target_stat, _ = align_and_normalize(
        splits,
        lag_ms=source_lag,
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        stats=target_stat,
    )
    seeds = [int(value) for value in config["training"]["seeds"]]
    bundles = {
        seed: _checkpoint_bundle(config, output_root, source, seed) for seed in seeds
    }
    lag_models = [
        _load_current_gru(
            bundles[seed]["gru_current"]["checkpoint"], config, len(registry), device
        )
        for seed in seeds
    ]
    target_lag, lag_summary, aligned_lag = _lag_oracle(
        config,
        splits,
        source_stats,
        lag_models,
        device,
        source_lag,
        is_source,
    )
    del lag_models
    horizon_steps = [int(value) for value in config["cross_session"]["future_horizon_steps"]]
    primary_steps = [int(value) for value in config["cross_session"]["primary_horizon_steps"]]
    maximum = int(config["cross_session"]["oracle_linear_max_fit_samples"])
    observation = observation_summary(
        aligned_source["test"].spikes,
        splits["test"].spikes[: len(aligned_source["test"].spikes)],
    )
    observation_reference_path = output_root / "source_reference" / "observation.json"
    if is_source:
        write_json(observation_reference_path, _json_observation(observation))
    if not observation_reference_path.exists():
        raise FileNotFoundError("Evaluate source session before target sessions.")
    observation_metrics = observation_drift(
        _read_json(observation_reference_path), observation
    )
    source_split_config = copy.deepcopy(session_config)
    source_splits, _ = prepare_splits(
        source_split_config, session_override=source, use_cache=True
    )
    source_aligned, _ = align_and_normalize(
        source_splits,
        lag_ms=source_lag,
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        stats=source_stats,
    )
    speed = np.linalg.norm(source_aligned["train"].velocity_mm_s, axis=1)
    speed_edges = np.quantile(speed, [1.0 / 3.0, 2.0 / 3.0]).astype(float)
    seed_results = []
    for seed in seeds:
        bundle = bundles[seed]
        gru_current = _load_current_gru(
            bundle["gru_current"]["checkpoint"], config, len(registry), device
        )
        gru_future = _load_future_gru(
            bundle["gru_future"]["checkpoint"], config, len(registry), device
        )
        m3, _ = _load_model(
            bundle["m3"]["checkpoint"],
            config,
            arm="m3_no_dynamics",
            input_dim=len(registry),
            device=device,
        )
        m6, _ = _load_model(
            bundle["m6"]["checkpoint"],
            config,
            arm="m6_nonlinear_future",
            input_dim=len(registry),
            device=device,
        )
        scale_dir = output_root / "source_reference" / f"seed{seed}"
        scale_path = scale_dir / "latent_scales.npz"
        if is_source:
            m3_scale = _fit_train_latent_scale(
                m3, aligned_source["train"], config, device, sample_step=4
            )["std"]
            m6_scale = _fit_train_latent_scale(
                m6, aligned_source["train"], config, device, sample_step=4
            )["std"]
            scale_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                scale_path,
                m3_std=m3_scale.astype(np.float32),
                m6_std=m6_scale.astype(np.float32),
                source_speed_edges=speed_edges,
            )
        if not scale_path.exists():
            raise FileNotFoundError("Evaluate source latent scales before targets.")
        with np.load(scale_path, allow_pickle=False) as value:
            m3_scale = value["m3_std"].astype(np.float64)
            m6_scale = value["m6_std"].astype(np.float64)
            fixed_speed_edges = value["source_speed_edges"].astype(np.float64)
        gru_current_metric = evaluate_direct_gru(
            gru_current, aligned_source["test"], source_stats, config, device
        )[0]
        m3_current = evaluate_current_only(
            m3, aligned_source["test"], source_stats, config, device
        )
        m6_current = evaluate_current_only(
            m6, aligned_source["test"], source_stats, config, device
        )
        future_gru_metric, _ = evaluate_direct_future_gru(
            gru_future, aligned_source["test"], source_stats, config, device
        )
        paired, arrays = _evaluate_paired(
            m6,
            m3,
            aligned_source["test"],
            source_stats,
            m6_scale,
            config,
            device,
            horizon_steps=horizon_steps,
        )
        formal_future = {
            "gru_future_mh": _selected_metrics(
                future_gru_metric["future_velocity"], horizon_steps
            ),
            **{name: _selected_metrics(values, horizon_steps) for name, values in paired["behavior"].items()},
        }
        target_stat_current = {
            "GRU-current": evaluate_direct_gru(
                gru_current, aligned_target_stat["test"], target_stat, config, device
            )[0],
            "M3": evaluate_current_only(
                m3, aligned_target_stat["test"], target_stat, config, device
            ),
            "M6": evaluate_current_only(
                m6, aligned_target_stat["test"], target_stat, config, device
            ),
        }
        target_stat_paired, _ = _evaluate_paired(
            m6,
            m3,
            aligned_target_stat["test"],
            target_stat,
            m6_scale,
            config,
            device,
            horizon_steps=primary_steps,
        )
        lag_test_metric = evaluate_direct_gru(
            gru_current, aligned_lag["test"], source_stats, config, device
        )[0]
        reference_path = scale_dir / "test_latent_reference.npz"
        velocity_current = aligned_source["test"].velocity_mm_s[arrays["indices"]]
        if is_source:
            np.savez_compressed(
                reference_path,
                m3=arrays["m3_current_latent"],
                m6=arrays["m6_current_latent"],
                velocity_mm_s=velocity_current.astype(np.float32),
            )
        if not reference_path.exists():
            raise FileNotFoundError("Evaluate source test latent reference before targets.")
        with np.load(reference_path, allow_pickle=False) as value:
            source_m3 = value["m3"]
            source_m6 = value["m6"]
            source_velocity = value["velocity_mm_s"]
        m3_drift = latent_distribution_drift(
            latent_distribution_summary(source_m3),
            latent_distribution_summary(arrays["m3_current_latent"]),
            source_scale=m3_scale,
        )
        m6_drift = latent_distribution_drift(
            latent_distribution_summary(source_m6),
            latent_distribution_summary(arrays["m6_current_latent"]),
            source_scale=m6_scale,
        )
        m3_conditioned = behavior_conditioned_latent_drift(
            source_m3,
            source_velocity,
            arrays["m3_current_latent"],
            velocity_current,
            direction_bins=int(config["cross_session"]["direction_bins"]),
            speed_edges=fixed_speed_edges,
            minimum_samples=int(config["cross_session"]["minimum_behavior_bin_samples"]),
            minimum_valid_bins=int(config["cross_session"]["minimum_valid_behavior_bins"]),
            source_scale=m3_scale,
        )
        m6_conditioned = behavior_conditioned_latent_drift(
            source_m6,
            source_velocity,
            arrays["m6_current_latent"],
            velocity_current,
            direction_bins=int(config["cross_session"]["direction_bins"]),
            speed_edges=fixed_speed_edges,
            minimum_samples=int(config["cross_session"]["minimum_behavior_bin_samples"]),
            minimum_valid_bins=int(config["cross_session"]["minimum_valid_behavior_bins"]),
            source_scale=m6_scale,
        )
        transition = {
            "transition_true_step_magnitude_mean": float(arrays["true_step_norm"].mean()),
            "transition_predicted_step_magnitude_mean": float(arrays["learned_step_norm"].mean()),
            "transition_step_ratio": float(
                arrays["learned_step_norm"].mean()
                / max(arrays["true_step_norm"].mean(), 1e-12)
            ),
            "transition_cosine_mean": float(arrays["step_cosine"].mean()),
            "transition_cosine_median": float(np.median(arrays["step_cosine"])),
        }
        train_val = _latent_train_val(m6, aligned_source, config, device, maximum)
        linear_model, linear_selection = _select_linear_transition(
            train_val["train"]["latent"],
            train_val["validation"]["latent"],
            m6_scale,
            config["cross_session"]["linear_transition_alpha_candidates"],
            maximum,
        )
        linear_path = directory / f"seed{seed}" / "target_linear_transition.npz"
        _save_linear(linear_path, linear_model)
        source_linear_path = scale_dir / "source_linear_transition.npz"
        if is_source:
            _save_linear(source_linear_path, linear_model)
        if not source_linear_path.exists():
            raise FileNotFoundError("Evaluate source linear transition before targets.")
        source_linear = _load_linear(source_linear_path)
        linear_source_rollout = _linear_rollout_selected(
            source_linear,
            arrays["m6_current_latent"],
            arrays["m6_teacher_latent"],
            m6_scale,
            horizon_steps,
        )
        linear_target_rollout = _linear_rollout_selected(
            linear_model,
            arrays["m6_current_latent"],
            arrays["m6_teacher_latent"],
            m6_scale,
            horizon_steps,
        )
        decoder, decoder_selection = _select_ridge_decoder(
            train_val["train"]["latent"],
            train_val["train"]["velocity_mm_s"],
            train_val["validation"]["latent"],
            train_val["validation"]["velocity_mm_s"],
            config["cross_session"]["decoder_alpha_candidates"],
        )
        decoder_test = regression_metrics(
            velocity_current, decoder.predict(arrays["m6_current_latent"])
        )
        target_f = None
        target_f_training = None
        if not is_source:
            train_f = _extract_f_training_arrays(
                m6,
                aligned_source["train"],
                config,
                device,
                sample_step=int(config["latent_model"]["training_sample_stride"]),
            )
            validation_f = _extract_f_training_arrays(
                m6,
                aligned_source["validation"],
                config,
                device,
                sample_step=int(config["latent_model"]["training_sample_stride"]),
            )
            target_dynamics, target_f_training = _fit_target_f_oracle(
                m6,
                train_f,
                validation_f,
                config,
                device,
                seed=seed,
                artifact_dir=directory / f"seed{seed}",
                force=force,
            )
            target_f = _evaluate_dynamics_candidate(
                target_dynamics,
                m6.velocity_decoder,
                arrays["m6_current_latent"],
                arrays["m6_teacher_latent"],
                arrays["truth_velocity_mm_s"],
                source_stats,
                m6_scale,
                horizon_steps,
                device,
                batch_size=int(config["latent_model"]["evaluation_batch_size"]),
            )
            del train_f, validation_f, target_dynamics
        canonical_steps = int(config["cross_session"]["canonical_block_steps"])
        canonical_blocks = int(config["cross_session"]["canonical_blocks_per_session"])
        canonical_count = canonical_steps * canonical_blocks
        if len(arrays["m6_current_latent"]) < canonical_count:
            raise ValueError(f"Session {session} lacks canonical trajectory samples.")
        canonical_path = directory / f"seed{seed}" / "canonical_latents.npz"
        canonical_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            canonical_path,
            m3=arrays["m3_current_latent"][:canonical_count].reshape(
                canonical_blocks, canonical_steps, -1
            ),
            m6=arrays["m6_current_latent"][:canonical_count].reshape(
                canonical_blocks, canonical_steps, -1
            ),
        )
        seed_results.append(
            {
                "seed": seed,
                "checkpoint_sha256": {
                    name: item["checkpoint_sha256"] for name, item in bundle.items()
                },
                "formal_zero_shot": {
                    "analysis_only": False,
                    "source_model_parameters_frozen": True,
                    "source_normalization_frozen": True,
                    "source_lag_ms": source_lag,
                    "current": {
                        "GRU-current": gru_current_metric,
                        "M3": m3_current,
                        "M6": m6_current,
                    },
                    "future": formal_future,
                },
                "m6_attribution": {
                    "pure_f_gain": {
                        str(step): paired["attribution"][str(step)]["pure_f_gain_mean_r2"]
                        for step in horizon_steps
                    },
                    "teacher_gap": {
                        str(step): paired["attribution"][str(step)]["teacher_remaining_gap_mean_r2"]
                        for step in horizon_steps
                    },
                    "f_nrmse": {
                        str(step): paired["normalized_latent_rmse"]["learned_f"][str(step)]
                        for step in horizon_steps
                    },
                    "identity_nrmse": {
                        str(step): paired["normalized_latent_rmse"]["identity"][str(step)]
                        for step in horizon_steps
                    },
                    "latent_f_gain": {
                        str(step): paired["attribution"][str(step)]["normalized_latent_rmse_improvement"]
                        for step in horizon_steps
                    },
                    "transition": transition,
                },
                "observation_drift": observation_metrics,
                "representation_drift": {
                    "M3": {**m3_drift, **m3_conditioned},
                    "M6": {**m6_drift, **m6_conditioned},
                    "source_speed_tertile_edges_mm_s": fixed_speed_edges.tolist(),
                },
                "target_stat_normalization_control": {
                    "analysis_only": True,
                    "fit_split": "target-train neural moments only",
                    "current": target_stat_current,
                    "M6_learned_F": _selected_metrics(
                        target_stat_paired["behavior"]["m6_learned_f"], primary_steps
                    ),
                },
                "target_lag_oracle_test": {
                    "analysis_only": True,
                    "selected_on": "target-validation seed mean",
                    "lag_ms": target_lag,
                    "GRU-current": lag_test_metric,
                },
                "target_decoder_oracle": {
                    "analysis_only": True,
                    "uses_target_behavior_labels": True,
                    "selection": decoder_selection,
                    "test": decoder_test,
                    "current_R2_recovery": float(
                        decoder_test["mean_r2"] - m6_current["mean_r2"]
                    ),
                },
                "target_f_oracle": {
                    "analysis_only": True,
                    "uses_target_neural_and_behavior_train_data": not is_source,
                    "initialized_from_source_F": True,
                    "training": target_f_training,
                    "test": target_f,
                },
                "linear_transition_diagnostic": {
                    "analysis_only": True,
                    "selection": linear_selection,
                    "operator_drift": operator_drift(source_linear, linear_model),
                    "source_A_test_nrmse": linear_source_rollout,
                    "target_A_test_nrmse": linear_target_rollout,
                },
                "canonical_artifact": str(canonical_path.resolve()),
            }
        )
        del gru_current, gru_future, m3, m6, arrays, train_val
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"session={session} seed={seed} complete=true", flush=True)
    result = {
        "schema_version": SCHEMA_VERSION,
        "session_id": session,
        "date": session_row["date"],
        "signed_days_from_source": int(session_row["signed_days_from_source"]),
        "abs_days_from_source": int(session_row["abs_days_from_source"]),
        "source_session": source,
        "source_session_day_zero": is_source,
        "session_data_fingerprint": metadata["fingerprint"],
        "session_cache_path": metadata["cache_path"],
        "common_M1_channels": len(registry),
        "source_behavior_lag_ms": source_lag,
        "target_lag_oracle": lag_summary,
        "formal_zero_shot_uses_target_fit": False,
        "oracle_results_analysis_only": True,
        "seeds_are_optimization_repeats": True,
        "seed_results": seed_results,
    }
    write_json(result_path, result)
    write_json(
        marker_path,
        {
            "complete": True,
            "schema_version": SCHEMA_VERSION,
            "session": session,
            "seed_count": len(seed_results),
            "session_data_fingerprint": metadata["fingerprint"],
        },
    )
    print(f"session={session} complete=true seeds={len(seed_results)}")
    return result


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    output_root = (
        absolute_path(args.output_dir)
        if args.output_dir
        else absolute_path(config["outputs"]["phaseB_root"])
    )
    manifest_path = output_root / "indy_session_manifest.csv"
    registry_path = output_root / "common_m1_registry.json"
    if not manifest_path.exists() or not registry_path.exists():
        raise FileNotFoundError("Run reaching_session_manifest.py for Phase B first.")
    manifest = _read_manifest(manifest_path)
    usable = {str(row["session_id"]): row for row in manifest if row["usable"]}
    source = str(config["cross_session"]["source_session"])
    registry = _read_json(registry_path)["common_M1_registry"]
    source_stats, source_lag, _ = _source_contract(
        config, output_root, registry
    )
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    if args.mode == "full":
        smoke = output_root / "smoke_verification.json"
        if not smoke.exists() or not _read_json(smoke).get("passed"):
            raise RuntimeError("Full sweep requires passing smoke_verification.json.")
    if args.session:
        sessions = [str(value) for value in args.session]
    elif args.mode == "source":
        sessions = [source]
    elif args.mode == "smoke":
        targets = select_smoke_sessions(
            manifest,
            source,
            int(config["cross_session"]["smoke_target_count"]),
        )
        sessions = [source, *targets]
        write_json(
            output_root / "smoke_selection.json",
            {
                "source": source,
                "targets": targets,
                "selection": "near/medium/far quantiles of abs elapsed day only",
                "performance_used": False,
            },
        )
    else:
        sessions = sorted(
            usable,
            key=lambda session: (
                int(usable[session]["abs_days_from_source"]),
                session,
            ),
        )
        sessions.remove(source)
    unknown = [session for session in sessions if session not in usable]
    if unknown:
        raise ValueError(f"Requested sessions are not usable: {unknown}")
    device = resolve_device(args.device)
    results = []
    for session in sessions:
        if session != source and not (
            output_root / "sessions" / source / "complete.json"
        ).exists():
            raise RuntimeError("Source session must complete before target evaluation.")
        results.append(
            _evaluate_session(
                session_row=usable[session],
                config=config,
                output_root=output_root,
                registry=registry,
                source_stats=source_stats,
                source_lag=source_lag,
                device=device,
                force=args.force,
            )
        )
    if args.mode == "smoke" and not args.session:
        errors = []
        for result in results:
            if len(result["seed_results"]) != 3:
                errors.append(f"{result['session_id']}: seed count")
            if not np.isfinite(
                [
                    seed["formal_zero_shot"]["current"]["M6"]["mean_r2"]
                    for seed in result["seed_results"]
                ]
            ).all():
                errors.append(f"{result['session_id']}: nonfinite formal metric")
            for seed in result["seed_results"]:
                if result["session_id"] != source and seed["target_f_oracle"]["test"] is None:
                    errors.append(f"{result['session_id']}: missing target-F oracle")
                conditioned = seed["representation_drift"]["M6"]
                if int(conditioned.get("behavior_conditioned_total_bins", 0)) != 24:
                    errors.append(f"{result['session_id']}: conditioned grid is not 8x3")
                if int(conditioned.get("behavior_conditioned_bins_used", 0)) < 1:
                    errors.append(f"{result['session_id']}: no shared conditioned bins")
        verification = {
            "passed": not errors,
            "errors": errors,
            "sessions": [result["session_id"] for result in results],
            "checks": [
                "three source seeds",
                "strict source normalization and lag",
                "finite formal current metrics",
                "paired M6 identity/learned/teacher",
                "fixed 24-bin conditioned drift with explicit reliability flag",
                "target lag/decoder/F oracle isolation",
                "linear operator diagnostic",
            ],
        }
        write_json(output_root / "smoke_verification.json", verification)
        if errors:
            raise RuntimeError(f"Smoke verification failed: {errors}")
    print(f"config={config_path}")
    print(f"sessions={sessions}")


if __name__ == "__main__":
    main()
