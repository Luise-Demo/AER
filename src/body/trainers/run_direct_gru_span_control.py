"""Controlled dense-short versus dense-long Direct GRU training experiment."""

from __future__ import annotations



import argparse
import copy

import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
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
    fit_normalization,
    load_config,
    prepare_splits,
    write_json,
)
from src.body.evaluation.reaching_metrics import (  # noqa: E402
    denormalize_velocity,
    regression_metrics,
)
from src.body.models.reaching_decoders import DirectGRUDecoder, parameter_count  # noqa: E402
from src.body.trainers.reaching import aligned_for_lag, resolve_device, set_seed  # noqa: E402


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@torch.no_grad()
def _evaluate(
    model: DirectGRUDecoder,
    split: AlignedSplit,
    stats: NormalizationStats,
    config: Mapping[str, Any],
    device: torch.device,
    *,
    common_future_steps: int,
    horizon_steps: Sequence[int],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    stride_ms = float(config["preprocessing"]["stride_ms"])
    sequence_steps = int(
        round(float(config["latent_model"]["sequence_length_ms"]) / stride_ms)
    )
    dataset = CausalWindowDataset(
        split,
        sequence_steps=sequence_steps,
        future_steps=int(common_future_steps),
        sample_step=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
    )
    truth_rows: list[np.ndarray] = []
    prediction_rows: list[np.ndarray] = []
    index_rows: list[np.ndarray] = []
    for batch in loader:
        x = batch["x"][:, :sequence_steps].to(device, non_blocking=True)
        prediction = model(x, current_index=sequence_steps - 1)
        if prediction.shape[1] != int(common_future_steps) + 1:
            raise AssertionError(f"Unexpected output shape {prediction.shape}.")
        truth_rows.append(batch["velocity"].numpy())
        prediction_rows.append(prediction.cpu().numpy())
        index_rows.append(batch["center_index"].numpy())
    truth_normalized = np.concatenate(truth_rows)
    prediction_normalized = np.concatenate(prediction_rows)
    truth = denormalize_velocity(truth_normalized, stats)
    prediction = denormalize_velocity(prediction_normalized, stats)
    steps = (0, *tuple(int(step) for step in horizon_steps))
    metrics = {
        str(step): regression_metrics(truth[:, step], prediction[:, step])
        for step in steps
    }
    arrays = {
        "indices": np.concatenate(index_rows),
        "truth": truth[:, list(steps)],
        "prediction": prediction[:, list(steps)],
        "horizon_steps": np.asarray(steps, dtype=np.int64),
    }
    return {"num_origins": int(len(arrays["indices"])), "by_step": metrics}, arrays


def _condition_names(config: Mapping[str, Any], requested: str) -> list[str]:
    names = list(config["consistency_control"]["conditions"])
    if requested == "all":
        return names
    if requested not in names:
        raise ValueError(f"Unknown condition={requested!r}; choices={names}.")
    return [requested]


def _fit_condition(
    splits: Mapping[str, Any],
    stats: NormalizationStats,
    config: Mapping[str, Any],
    *,
    condition: str,
    lag_ms: float,
    seed: int,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    set_seed(seed, bool(config["training"].get("deterministic", True)))
    aligned = aligned_for_lag(
        splits,
        stats,
        lag_ms=lag_ms,
        stride_ms=float(config["preprocessing"]["stride_ms"]),
    )
    control = config["consistency_control"]
    spec = control["conditions"][condition]
    common_future_steps = int(control["common_future_steps"])
    loss_stop = int(spec["loss_stop_step"])
    selection_step = int(control["checkpoint_selection_step"])
    if not 0 < selection_step <= loss_stop <= common_future_steps:
        raise ValueError("Invalid span-control loss or selection step.")
    model_config = config["latent_model"]
    sequence_steps = int(
        round(
            float(model_config["sequence_length_ms"])
            / float(config["preprocessing"]["stride_ms"])
        )
    )
    train_dataset = CausalWindowDataset(
        aligned["train"],
        sequence_steps=sequence_steps,
        future_steps=common_future_steps,
        sample_step=int(model_config["training_sample_stride"]),
    )
    generator = torch.Generator().manual_seed(int(seed))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(model_config["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=int(model_config["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    # Both conditions deliberately retain the exact same 97-head architecture.
    # The short condition leaves rows 33..96 outside the loss, so only loss span changes.
    model = DirectGRUDecoder(
        int(aligned["train"].spikes.shape[1]),
        projection_dim=int(model_config["projection_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        future_steps=common_future_steps,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(model_config["learning_rate"]),
        weight_decay=float(model_config["weight_decay"]),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_score = -math.inf
    best_epoch = -1
    patience = 0
    evaluation_steps = tuple(
        int(step)
        for step in config["transition_attribution"]["horizon_steps"]
    )
    for epoch in range(int(model_config["epochs"])):
        model.train()
        losses = []
        for batch in train_loader:
            x = batch["x"][:, :sequence_steps].to(device, non_blocking=True)
            target = batch["velocity"][:, : loss_stop + 1].to(
                device, non_blocking=True
            )
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, current_index=sequence_steps - 1)[
                :, : loss_stop + 1
            ]
            loss = torch.nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite span-control loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(model_config["gradient_clip"])
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation, _ = _evaluate(
            model,
            aligned["validation"],
            stats,
            config,
            device,
            common_future_steps=common_future_steps,
            horizon_steps=evaluation_steps,
        )
        score = float(validation["by_step"][str(selection_step)]["mean_r2"])
        row = {
            "epoch": epoch + 1,
            "training_mse_normalized": float(np.mean(losses)),
            "validation": validation,
            "selection_step": selection_step,
            "selection_score": score,
        }
        history.append(row)
        checkpoint = {
            "model_state": model.state_dict(),
            "condition": condition,
            "seed": int(seed),
            "epoch": epoch + 1,
            "behavior_lag_ms": lag_ms,
            "common_future_steps": common_future_steps,
            "loss_stop_step": loss_stop,
            "checkpoint_selection_step": selection_step,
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
            f"condition={condition} seed={seed} epoch={epoch + 1} "
            f"loss={row['training_mse_normalized']:.6f} "
            f"val128={score:.4f} patience={patience}"
        )
        if patience >= int(model_config["patience"]):
            break
    best = load_checkpoint(
        output_dir / "best_checkpoint.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(best["model_state"])
    validation, _ = _evaluate(
        model,
        aligned["validation"],
        stats,
        config,
        device,
        common_future_steps=common_future_steps,
        horizon_steps=evaluation_steps,
    )
    test, arrays = _evaluate(
        model,
        aligned["test"],
        stats,
        config,
        device,
        common_future_steps=common_future_steps,
        horizon_steps=evaluation_steps,
    )
    metrics = {
        "experiment": "controlled_direct_gru_dense_span",
        "condition": condition,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "parameter_count": parameter_count(model),
        "input_dim": int(aligned["train"].spikes.shape[1]),
        "sequence_steps": sequence_steps,
        "common_future_steps": common_future_steps,
        "loss_stop_step": loss_stop,
        "loss_timepoints": loss_stop + 1,
        "checkpoint_selection_step": selection_step,
        "train_origins": int(len(train_dataset)),
        "validation": validation,
        "test": test,
        "normalization": stats.to_json(),
        "only_manipulated_variable": "number of dense target timepoints included in loss",
    }
    write_json(output_dir / "metrics.json", metrics)
    np.savez_compressed(output_dir / "test_predictions.npz", **arrays)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/reaching/gru_consistency_f_attribution.yaml"
    )
    parser.add_argument("--condition", default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    if str(config["consistency_control"]["region"]) != "all":
        raise ValueError("The controlled discrepancy experiment must use M1+S1/all.")
    config = copy.deepcopy(config)
    config["data"]["neural_region"] = "all"
    splits, metadata = prepare_splits(config, use_cache=True)
    if int(splits["train"].spikes.shape[1]) != 192:
        raise ValueError("Expected the exact 192-channel M1+S1 input.")
    stats = fit_normalization(splits["train"])
    lag_record = _read_json(
        absolute_path(config["outputs"]["control_root"])
        / str(config["data"]["session"])
        / "all"
        / "lag_selection.json"
    )
    lag_ms = float(lag_record["selected_behavior_lag_ms"])
    root = (
        absolute_path(args.output_root)
        if args.output_root
        else absolute_path(config["outputs"]["audit_root"])
        / "controlled_gru_span"
    )
    root.mkdir(parents=True, exist_ok=True)
    (root / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    write_json(root / "dataset_metadata.json", metadata)
    device = resolve_device(args.device)
    summary = {
        "config": str(config_path),
        "seed": int(args.seed),
        "conditions": {},
    }
    for condition in _condition_names(config, args.condition):
        directory = root / condition / f"seed{int(args.seed)}"
        metrics_path = directory / "metrics.json"
        checkpoint_path = directory / "best_checkpoint.pt"
        if metrics_path.exists() and checkpoint_path.exists() and not args.force:
            metrics = _read_json(metrics_path)
        else:
            metrics = _fit_condition(
                splits,
                stats,
                config,
                condition=condition,
                lag_ms=lag_ms,
                seed=int(args.seed),
                device=device,
                output_dir=directory,
            )
        summary["conditions"][condition] = {
            "metrics": str(metrics_path.resolve()),
            "test_128ms_mean_r2": float(metrics["test"]["by_step"]["32"]["mean_r2"]),
        }
    write_json(root / f"run_summary_seed{int(args.seed)}.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
