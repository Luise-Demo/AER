"""Reusable training utilities for continuous reaching regression."""

from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

from dataclasses import asdict
from src.body.utils import artifact_json as json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import Ridge
import torch
from torch.utils.data import DataLoader

from src.body.data.odoherty_reaching import (
    AlignedSplit,
    CausalWindowDataset,
    ContinuousSplit,
    NormalizationStats,
    align_and_normalize,
    fit_normalization,
    write_json,
)
from src.body.evaluation.reaching_metrics import (
    denormalize_velocity,
    merge_duplicate_predictions,
    persistence_current,
    persistence_future,
    regression_metrics,
)
from src.body.models.reaching_decoders import DirectGRUDecoder, parameter_count


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


def resolve_device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {value}")
    return device


def aligned_for_lag(
    splits: Mapping[str, ContinuousSplit],
    stats: NormalizationStats,
    *,
    lag_ms: float,
    stride_ms: float,
) -> dict[str, AlignedSplit]:
    aligned, _ = align_and_normalize(
        splits, lag_ms=lag_ms, stride_ms=stride_ms, stats=stats
    )
    return aligned


def persistence_metrics(
    split: AlignedSplit, horizons: Sequence[int]
) -> dict[str, Any]:
    truth, prediction = persistence_current(split.velocity_mm_s)
    return {
        "current": regression_metrics(truth, prediction),
        "future": {
            str(step): metrics
            for step, metrics in persistence_future(split.velocity_mm_s, horizons).items()
        },
    }


def ridge_tap_offsets(
    history_ms: float, tap_stride_ms: float, neural_stride_ms: float
) -> np.ndarray:
    history_steps_float = float(history_ms) / float(neural_stride_ms)
    tap_steps_float = float(tap_stride_ms) / float(neural_stride_ms)
    history_steps = int(round(history_steps_float))
    tap_steps = int(round(tap_steps_float))
    if not np.isclose(history_steps_float, history_steps) or not np.isclose(
        tap_steps_float, tap_steps
    ):
        raise ValueError("Ridge history and tap stride must align with the neural grid.")
    if history_steps < 0 or tap_steps < 1:
        raise ValueError("Invalid Ridge temporal tap geometry.")
    offsets = set(range(0, history_steps + 1, tap_steps))
    offsets.add(history_steps)
    return np.asarray(sorted(offsets, reverse=True), dtype=np.int64)


def _ridge_design(
    spikes: np.ndarray, centers: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    values = spikes[centers[:, None] - offsets[None, :], :]
    return np.ascontiguousarray(values.reshape(len(centers), -1), dtype=np.float32)


def fit_ridge_decoder(
    train: AlignedSplit,
    *,
    history_ms: float,
    tap_stride_ms: float,
    neural_stride_ms: float,
    alpha: float,
    max_fit_samples: int,
) -> tuple[Ridge, np.ndarray, dict[str, Any]]:
    offsets = ridge_tap_offsets(history_ms, tap_stride_ms, neural_stride_ms)
    centers = np.arange(int(offsets.max()), len(train.spikes), dtype=np.int64)
    if len(centers) > int(max_fit_samples):
        selected = np.linspace(0, len(centers) - 1, int(max_fit_samples)).round().astype(np.int64)
        centers = centers[selected]
    design = _ridge_design(train.spikes, centers, offsets)
    target = np.ascontiguousarray(train.velocity[centers], dtype=np.float32)
    model = Ridge(alpha=float(alpha), fit_intercept=True, solver="lsqr", copy_X=False)
    model.fit(design, target)
    details = {
        "history_ms": float(history_ms),
        "tap_stride_ms": float(tap_stride_ms),
        "alpha": float(alpha),
        "num_taps": int(len(offsets)),
        "feature_dim": int(design.shape[1]),
        "num_fit_samples": int(len(centers)),
        "parameter_count": int(model.coef_.size + model.intercept_.size),
    }
    return model, offsets, details


def evaluate_ridge_decoder(
    model: Ridge,
    offsets: np.ndarray,
    split: AlignedSplit,
    stats: NormalizationStats,
    *,
    chunk_size: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    centers = np.arange(int(offsets.max()), len(split.spikes), dtype=np.int64)
    chunks = []
    for start in range(0, len(centers), int(chunk_size)):
        selected = centers[start:start + int(chunk_size)]
        chunks.append(model.predict(_ridge_design(split.spikes, selected, offsets)))
    prediction_normalized = np.concatenate(chunks, axis=0)
    prediction = denormalize_velocity(prediction_normalized, stats)
    truth = split.velocity_mm_s[centers]
    return regression_metrics(truth, prediction), {
        "indices": centers,
        "truth": truth,
        "prediction": prediction,
    }


def select_ridge_lag(
    splits: Mapping[str, ContinuousSplit],
    stats: NormalizationStats,
    config: Mapping[str, Any],
) -> tuple[float, list[dict[str, Any]]]:
    preprocessing = config["preprocessing"]
    ridge = config["ridge"]
    rows = []
    for lag_ms in config["split"]["behavior_lag_candidates_ms"]:
        aligned = aligned_for_lag(
            splits,
            stats,
            lag_ms=float(lag_ms),
            stride_ms=float(preprocessing["stride_ms"]),
        )
        model, offsets, details = fit_ridge_decoder(
            aligned["train"],
            history_ms=float(ridge["lag_selection_history_ms"]),
            tap_stride_ms=float(ridge["tap_stride_ms"]),
            neural_stride_ms=float(preprocessing["stride_ms"]),
            alpha=float(ridge["lag_selection_alpha"]),
            max_fit_samples=int(ridge["max_fit_samples"]),
        )
        metrics, _ = evaluate_ridge_decoder(
            model,
            offsets,
            aligned["validation"],
            stats,
            chunk_size=int(ridge["prediction_chunk_size"]),
        )
        rows.append({"lag_ms": float(lag_ms), "validation": metrics, "fit": details})
    best = max(rows, key=lambda row: row["validation"]["mean_r2"])
    return float(best["lag_ms"]), rows


def select_and_evaluate_ridge(
    splits: Mapping[str, ContinuousSplit],
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray], Ridge, np.ndarray, NormalizationStats]:
    stats = fit_normalization(splits["train"])
    best_lag, lag_rows = select_ridge_lag(splits, stats, config)
    preprocessing = config["preprocessing"]
    ridge = config["ridge"]
    aligned = aligned_for_lag(
        splits,
        stats,
        lag_ms=best_lag,
        stride_ms=float(preprocessing["stride_ms"]),
    )
    selection_rows = []
    candidates: list[tuple[float, float, Ridge, np.ndarray, dict[str, Any]]] = []
    for history_ms in ridge["history_candidates_ms"]:
        for alpha in ridge["alpha_candidates"]:
            model, offsets, details = fit_ridge_decoder(
                aligned["train"],
                history_ms=float(history_ms),
                tap_stride_ms=float(ridge["tap_stride_ms"]),
                neural_stride_ms=float(preprocessing["stride_ms"]),
                alpha=float(alpha),
                max_fit_samples=int(ridge["max_fit_samples"]),
            )
            validation, _ = evaluate_ridge_decoder(
                model,
                offsets,
                aligned["validation"],
                stats,
                chunk_size=int(ridge["prediction_chunk_size"]),
            )
            row = {"fit": details, "validation": validation}
            selection_rows.append(row)
            candidates.append((validation["mean_r2"], float(history_ms), model, offsets, row))
    _, _, best_model, best_offsets, best_row = max(candidates, key=lambda value: value[0])
    test, predictions = evaluate_ridge_decoder(
        best_model,
        best_offsets,
        aligned["test"],
        stats,
        chunk_size=int(ridge["prediction_chunk_size"]),
    )
    metrics = {
        "model": "ridge_wiener",
        "selected_behavior_lag_ms": best_lag,
        "lag_selection": lag_rows,
        "hyperparameter_selection": selection_rows,
        "selected": best_row,
        "test": test,
        "normalization": stats.to_json(),
    }
    return metrics, predictions, best_model, best_offsets, stats


@torch.no_grad()
def evaluate_direct_gru(
    model: DirectGRUDecoder,
    split: AlignedSplit,
    stats: NormalizationStats,
    config: Mapping[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    gru = config["gru"]
    stride_ms = float(config["preprocessing"]["stride_ms"])
    sequence_float = float(gru["sequence_length_ms"]) / stride_ms
    sequence_steps = int(round(sequence_float))
    if not np.isclose(sequence_float, sequence_steps):
        raise ValueError("GRU sequence length must align with the neural grid.")
    dataset = CausalWindowDataset(split, sequence_steps=sequence_steps, sample_step=1)
    loader = DataLoader(
        dataset,
        batch_size=int(gru["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(gru["num_workers"]),
    )
    model.eval()
    indices: list[np.ndarray] = []
    truths: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        prediction = model(x, current_index=sequence_steps - 1)[:, 0]
        indices.append(batch["center_index"].numpy())
        truths.append(batch["velocity"][:, 0].numpy())
        predictions.append(prediction.cpu().numpy())
    index = np.concatenate(indices)
    truth_normalized = np.concatenate(truths)
    prediction_normalized = np.concatenate(predictions)
    index, truth_normalized, prediction_normalized = merge_duplicate_predictions(
        index, truth_normalized, prediction_normalized
    )
    truth = denormalize_velocity(truth_normalized, stats)
    prediction = denormalize_velocity(prediction_normalized, stats)
    return regression_metrics(truth, prediction), {
        "indices": index,
        "truth": truth,
        "prediction": prediction,
    }


def fit_direct_gru(
    splits: Mapping[str, ContinuousSplit],
    stats: NormalizationStats,
    config: Mapping[str, Any],
    *,
    lag_ms: float,
    seed: int,
    device: torch.device,
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    deterministic = bool(config["training"].get("deterministic", True))
    set_seed(seed, deterministic)
    aligned = aligned_for_lag(
        splits,
        stats,
        lag_ms=float(lag_ms),
        stride_ms=float(config["preprocessing"]["stride_ms"]),
    )
    gru = config["gru"]
    sequence_steps = int(round(float(gru["sequence_length_ms"]) / float(config["preprocessing"]["stride_ms"])))
    train_dataset = CausalWindowDataset(
        aligned["train"],
        sequence_steps=sequence_steps,
        sample_step=int(gru["training_sample_stride"]),
    )
    generator = torch.Generator().manual_seed(int(seed))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(gru["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=int(gru["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    model = DirectGRUDecoder(
        aligned["train"].spikes.shape[1],
        projection_dim=int(gru["projection_dim"]),
        hidden_dim=int(gru["hidden_dim"]),
        num_layers=int(gru["num_layers"]),
        dropout=float(gru["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(gru["learning_rate"]),
        weight_decay=float(gru["weight_decay"]),
    )
    history = []
    best_score = -math.inf
    best_epoch = -1
    patience = 0
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        "shapes: spikes=[B,T,C] velocity=[B,1,2] "
        f"example=[B,{sequence_steps},{aligned['train'].spikes.shape[1]}]"
    )
    for epoch in range(int(gru["epochs"])):
        model.train()
        losses = []
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            target = batch["velocity"][:, 0].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, current_index=sequence_steps - 1)[:, 0]
            loss = torch.nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite GRU training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(gru["gradient_clip"]))
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation, _ = evaluate_direct_gru(
            model, aligned["validation"], stats, config, device
        )
        row = {
            "epoch": epoch + 1,
            "training_mse_normalized": float(np.mean(losses)),
            "validation": validation,
        }
        history.append(row)
        score = float(validation["mean_r2"])
        checkpoint = {
            "model_state": model.state_dict(),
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
            f"epoch={epoch + 1} loss={row['training_mse_normalized']:.6f} "
            f"val_mean_r2={score:.4f} patience={patience}"
        )
        if patience >= int(gru["patience"]):
            break
    best = load_checkpoint(output_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    validation, _ = evaluate_direct_gru(model, aligned["validation"], stats, config, device)
    test, predictions = evaluate_direct_gru(model, aligned["test"], stats, config, device)
    metrics = {
        "model": "direct_gru",
        "seed": int(seed),
        "selected_behavior_lag_ms": float(lag_ms),
        "best_epoch": int(best_epoch),
        "parameter_count": parameter_count(model),
        "sequence_length_ms": float(gru["sequence_length_ms"]),
        "validation": validation,
        "test": test,
        "normalization": stats.to_json(),
    }
    write_json(output_dir / "metrics.json", metrics)
    return metrics, predictions


def save_ridge_model(
    output: Path, model: Ridge, offsets: np.ndarray, metrics: Mapping[str, Any]
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        coef=np.asarray(model.coef_),
        intercept=np.asarray(model.intercept_),
        offsets=np.asarray(offsets),
        metrics_json=np.asarray(json.dumps(metrics, sort_keys=True)),
    )
