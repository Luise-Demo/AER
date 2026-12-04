"""Paired test-time attribution of a frozen M6 transition module."""

from __future__ import annotations



import argparse
import csv
import hashlib

import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader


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
from src.body.models.reaching_decoders import (  # noqa: E402
    LatentVelocityModel,
    rollout_dynamics,
)
from src.body.trainers.reaching import aligned_for_lag, resolve_device  # noqa: E402
from src.body.trainers.reaching_dynamics import _arm_dynamics  # noqa: E402


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalization(value: Mapping[str, Any]) -> NormalizationStats:
    return NormalizationStats(
        **{key: np.asarray(item, dtype=np.float64) for key, item in value.items()}
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_model(
    checkpoint_path: Path,
    config: Mapping[str, Any],
    *,
    arm: str,
    input_dim: int,
    device: torch.device,
) -> tuple[LatentVelocityModel, dict[str, Any]]:
    model_config = config["latent_model"]
    latent_dim = int(model_config["latent_dim"])
    model = LatentVelocityModel(
        input_dim,
        projection_dim=int(model_config["projection_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        latent_dim=latent_dim,
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        dynamics=_arm_dynamics(config, arm, latent_dim),
    ).to(device)
    checkpoint = load_checkpoint(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def _fit_train_latent_scale(
    model: LatentVelocityModel,
    split: AlignedSplit,
    config: Mapping[str, Any],
    device: torch.device,
    *,
    sample_step: int,
) -> dict[str, np.ndarray]:
    sequence_steps = int(
        round(
            float(config["latent_model"]["sequence_length_ms"])
            / float(config["preprocessing"]["stride_ms"])
        )
    )
    dataset = CausalWindowDataset(
        split, sequence_steps=sequence_steps, sample_step=int(sample_step)
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
    )
    rows = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        rows.append(model.encoder(x)[:, sequence_steps - 1].cpu().numpy())
    latent = np.concatenate(rows).astype(np.float64)
    scale = latent.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return {
        "mean": latent.mean(axis=0),
        "std": scale,
        "num_samples": np.asarray(len(latent), dtype=np.int64),
    }


def paired_block_bootstrap_r2_gain(
    truth: np.ndarray,
    identity_prediction: np.ndarray,
    learned_prediction: np.ndarray,
    *,
    block_steps: int,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap paired R2 gain using non-overlapping trajectory blocks.

    Point estimates elsewhere use every test origin. For the interval, the tail
    shorter than one fixed block is excluded so every resampled block contributes
    the same number of highly autocorrelated 4-ms samples.
    """

    truth = np.asarray(truth, dtype=np.float64)
    identity_prediction = np.asarray(identity_prediction, dtype=np.float64)
    learned_prediction = np.asarray(learned_prediction, dtype=np.float64)
    if truth.shape != identity_prediction.shape or truth.shape != learned_prediction.shape:
        raise ValueError("Bootstrap arrays must have identical shapes.")
    if truth.ndim != 2 or truth.shape[1] != 2:
        raise ValueError("Bootstrap expects [time,2] arrays.")
    block = int(block_steps)
    count = len(truth) // block
    if count < 2:
        raise ValueError("At least two complete trajectory blocks are required.")
    used = count * block
    y = truth[:used].reshape(count, block, 2)
    identity = identity_prediction[:used].reshape(count, block, 2)
    learned = learned_prediction[:used].reshape(count, block, 2)
    sums = y.sum(axis=1)
    sums_squared = np.square(y).sum(axis=1)
    identity_sse = np.square(y - identity).sum(axis=1)
    learned_sse = np.square(y - learned).sum(axis=1)
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, count, size=(int(bootstrap_samples), count))
    gains = np.empty(int(bootstrap_samples), dtype=np.float64)
    for draw_index, selected in enumerate(draws):
        total_sum = sums[selected].sum(axis=0)
        total_squared = sums_squared[selected].sum(axis=0)
        n = count * block
        tss = total_squared - np.square(total_sum) / n
        if np.any(tss <= 1e-12):
            raise ValueError("Degenerate bootstrap target variance.")
        identity_r2 = 1.0 - identity_sse[selected].sum(axis=0) / tss
        learned_r2 = 1.0 - learned_sse[selected].sum(axis=0) / tss
        gains[draw_index] = float(np.mean(learned_r2 - identity_r2))
    low, high = np.percentile(gains, [2.5, 97.5])
    return {
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_mean": float(gains.mean()),
        "bootstrap_sd": float(gains.std(ddof=1)),
        "bootstrap_samples": int(bootstrap_samples),
        "block_steps": block,
        "complete_blocks": count,
        "samples_used_for_interval": used,
        "tail_samples_excluded_from_interval_only": int(len(truth) - used),
        "resampling_unit": "non-overlapping contiguous trajectory block",
    }


@torch.no_grad()
def _evaluate_paired(
    m6: LatentVelocityModel,
    m3: LatentVelocityModel,
    split: AlignedSplit,
    stats: NormalizationStats,
    train_latent_scale: np.ndarray,
    config: Mapping[str, Any],
    device: torch.device,
    *,
    horizon_steps: Sequence[int],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    sequence_steps = int(
        round(
            float(config["latent_model"]["sequence_length_ms"])
            / float(config["preprocessing"]["stride_ms"])
        )
    )
    rollout_steps = max(int(step) for step in horizon_steps)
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
    selected = np.asarray([int(step) - 1 for step in horizon_steps], dtype=np.int64)
    selected_tensor = torch.as_tensor(selected, dtype=torch.long, device=device)
    truth_rows: list[np.ndarray] = []
    velocity_rows: dict[str, list[np.ndarray]] = {
        "m3_identity": [],
        "m6_identity": [],
        "m6_learned_f": [],
        "m6_teacher_latent": [],
    }
    raw_squared_rows: dict[str, list[np.ndarray]] = {"identity": [], "learned_f": []}
    normalized_squared_rows: dict[str, list[np.ndarray]] = {
        "identity": [],
        "learned_f": [],
    }
    index_rows: list[np.ndarray] = []
    current_latent_rows: list[np.ndarray] = []
    m3_current_latent_rows: list[np.ndarray] = []
    teacher_selected_rows: list[np.ndarray] = []
    learned_selected_rows: list[np.ndarray] = []
    learned_step_norm_rows: list[np.ndarray] = []
    true_step_norm_rows: list[np.ndarray] = []
    step_cosine_rows: list[np.ndarray] = []
    scale = torch.as_tensor(
        train_latent_scale, dtype=torch.float32, device=device
    ).view(1, 1, -1)
    if m6.dynamics is None:
        raise ValueError("M6 checkpoint has no learned dynamics module.")
    for batch in loader:
        full_x = batch["x"].to(device, non_blocking=True)
        past_x = full_x[:, :sequence_steps]
        m6_sequence = m6.encoder(full_x)
        current = m6_sequence[:, sequence_steps - 1]
        teacher = m6_sequence[:, sequence_steps : sequence_steps + rollout_steps]
        identity = current[:, None, :].expand(-1, rollout_steps, -1)
        learned = rollout_dynamics(m6.dynamics, current, rollout_steps)
        if identity.shape != teacher.shape or learned.shape != teacher.shape:
            raise AssertionError("M6 attribution latent shapes do not match.")
        m3_current = m3.encoder(past_x)[:, sequence_steps - 1]
        m3_identity = m3_current[:, None, :].expand(-1, rollout_steps, -1)
        velocity_rows["m3_identity"].append(
            m3.velocity_decoder(m3_identity.index_select(1, selected_tensor)).cpu().numpy()
        )
        velocity_rows["m6_identity"].append(
            m6.velocity_decoder(identity.index_select(1, selected_tensor)).cpu().numpy()
        )
        velocity_rows["m6_learned_f"].append(
            m6.velocity_decoder(learned.index_select(1, selected_tensor)).cpu().numpy()
        )
        velocity_rows["m6_teacher_latent"].append(
            m6.velocity_decoder(teacher.index_select(1, selected_tensor)).cpu().numpy()
        )
        identity_selected = identity.index_select(1, selected_tensor)
        teacher_selected = teacher.index_select(1, selected_tensor)
        learned_selected = learned.index_select(1, selected_tensor)
        identity_error = identity_selected - teacher_selected
        learned_error = learned_selected - teacher_selected
        raw_squared_rows["identity"].append(
            identity_error.square().mean(dim=-1).cpu().numpy()
        )
        raw_squared_rows["learned_f"].append(
            learned_error.square().mean(dim=-1).cpu().numpy()
        )
        normalized_squared_rows["identity"].append(
            (identity_error / scale).square().mean(dim=-1).cpu().numpy()
        )
        normalized_squared_rows["learned_f"].append(
            (learned_error / scale).square().mean(dim=-1).cpu().numpy()
        )
        learned_step = learned[:, 0] - current
        true_step = teacher[:, 0] - current
        learned_norm = torch.linalg.vector_norm(learned_step, dim=-1)
        true_norm = torch.linalg.vector_norm(true_step, dim=-1)
        cosine = torch.nn.functional.cosine_similarity(
            learned_step, true_step, dim=-1, eps=1e-8
        )
        learned_step_norm_rows.append(learned_norm.cpu().numpy())
        true_step_norm_rows.append(true_norm.cpu().numpy())
        step_cosine_rows.append(cosine.cpu().numpy())
        truth_rows.append(batch["velocity"].numpy()[:, 1:][:, selected])
        index_rows.append(batch["center_index"].numpy())
        current_latent_rows.append(current.cpu().numpy())
        m3_current_latent_rows.append(m3_current.cpu().numpy())
        teacher_selected_rows.append(teacher_selected.cpu().numpy())
        learned_selected_rows.append(learned_selected.cpu().numpy())
    truth_normalized = np.concatenate(truth_rows)
    truth = denormalize_velocity(truth_normalized, stats)
    velocity = {
        name: denormalize_velocity(np.concatenate(rows), stats)
        for name, rows in velocity_rows.items()
    }
    behavior = {
        name: {
            str(step): regression_metrics(truth[:, index], values[:, index])
            for index, step in enumerate(horizon_steps)
        }
        for name, values in velocity.items()
    }
    raw_squared = {
        name: np.concatenate(rows) for name, rows in raw_squared_rows.items()
    }
    normalized_squared = {
        name: np.concatenate(rows)
        for name, rows in normalized_squared_rows.items()
    }
    latent = {
        name: {
            str(step): float(np.sqrt(values[:, index].mean()))
            for index, step in enumerate(horizon_steps)
        }
        for name, values in raw_squared.items()
    }
    normalized_latent = {
        name: {
            str(step): float(np.sqrt(values[:, index].mean()))
            for index, step in enumerate(horizon_steps)
        }
        for name, values in normalized_squared.items()
    }
    learned_step_norm = np.concatenate(learned_step_norm_rows)
    true_step_norm = np.concatenate(true_step_norm_rows)
    cosine = np.concatenate(step_cosine_rows)
    metrics = {
        "num_origins": int(len(truth)),
        "horizon_steps": [int(step) for step in horizon_steps],
        "behavior": behavior,
        "latent_rmse": latent,
        "normalized_latent_rmse": normalized_latent,
        "attribution": {
            str(step): {
                "pure_f_gain_mean_r2": float(
                    behavior["m6_learned_f"][str(step)]["mean_r2"]
                    - behavior["m6_identity"][str(step)]["mean_r2"]
                ),
                "representation_gain_identity_mean_r2": float(
                    behavior["m6_identity"][str(step)]["mean_r2"]
                    - behavior["m3_identity"][str(step)]["mean_r2"]
                ),
                "system_gain_mean_r2": float(
                    behavior["m6_learned_f"][str(step)]["mean_r2"]
                    - behavior["m3_identity"][str(step)]["mean_r2"]
                ),
                "teacher_remaining_gap_mean_r2": float(
                    behavior["m6_teacher_latent"][str(step)]["mean_r2"]
                    - behavior["m6_learned_f"][str(step)]["mean_r2"]
                ),
                "latent_rmse_improvement": float(
                    latent["identity"][str(step)] - latent["learned_f"][str(step)]
                ),
                "normalized_latent_rmse_improvement": float(
                    normalized_latent["identity"][str(step)]
                    - normalized_latent["learned_f"][str(step)]
                ),
            }
            for step in horizon_steps
        },
        "one_step_transition": {
            "learned_step_magnitude_mean": float(learned_step_norm.mean()),
            "true_step_magnitude_mean": float(true_step_norm.mean()),
            "step_ratio": float(
                learned_step_norm.mean() / max(true_step_norm.mean(), 1e-12)
            ),
            "cosine_similarity_mean": float(cosine.mean()),
            "cosine_similarity_sd": float(cosine.std(ddof=1)),
        },
    }
    arrays = {
        "indices": np.concatenate(index_rows),
        "horizon_steps": np.asarray(horizon_steps, dtype=np.int64),
        "truth_velocity_mm_s": truth.astype(np.float32),
        **{
            f"{name}_velocity_mm_s": values.astype(np.float32)
            for name, values in velocity.items()
        },
        "m6_current_latent": np.concatenate(current_latent_rows).astype(np.float32),
        "m3_current_latent": np.concatenate(m3_current_latent_rows).astype(np.float32),
        "m6_teacher_latent": np.concatenate(teacher_selected_rows).astype(np.float32),
        "m6_learned_latent": np.concatenate(learned_selected_rows).astype(np.float32),
        "identity_latent_mse": raw_squared["identity"].astype(np.float32),
        "learned_latent_mse": raw_squared["learned_f"].astype(np.float32),
        "identity_normalized_latent_mse": normalized_squared["identity"].astype(np.float32),
        "learned_normalized_latent_mse": normalized_squared["learned_f"].astype(np.float32),
        "learned_step_norm": learned_step_norm.astype(np.float32),
        "true_step_norm": true_step_norm.astype(np.float32),
        "step_cosine": cosine.astype(np.float32),
    }
    return metrics, arrays


def _write_canonical_bundle(
    output_dir: Path,
    current_latent: np.ndarray,
    indices: np.ndarray,
    split: AlignedSplit,
    *,
    block_steps: int,
    region: str,
    seed: int,
    checkpoint_path: Path,
    preprocessing_id: str,
) -> dict[str, Any]:
    blocks = len(current_latent) // int(block_steps)
    if blocks < 2:
        raise ValueError("Canonical bundle requires at least two trajectory blocks.")
    used = blocks * int(block_steps)
    z = current_latent[:used].reshape(blocks, int(block_steps), -1)
    npz_path = output_dir / "canonical_current_latents.npz"
    csv_path = output_dir / "canonical_trials.csv"
    np.savez_compressed(npz_path, Z=z.astype(np.float32))
    fields = [
        "trial_id",
        "entity_id",
        "group_id",
        "condition",
        "split",
        "source_index",
        "original_time_start",
        "original_time_step",
        "latent_time_start",
        "latent_time_step",
        "layer",
        "checkpoint",
        "seed",
        "preprocessing_id",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for block_index in range(blocks):
            start = block_index * int(block_steps)
            source_index = int(indices[start])
            time_start = float(split.neural_times_s[source_index])
            writer.writerow(
                {
                    "trial_id": f"{region}_seed{seed}_block{block_index:03d}",
                    "entity_id": "indy",
                    "group_id": "indy_20160411_02",
                    "condition": "continuous_reaching",
                    "split": "test",
                    "source_index": source_index,
                    "original_time_start": time_start,
                    "original_time_step": 0.004,
                    "latent_time_start": time_start,
                    "latent_time_step": 0.004,
                    "layer": "m6_current_latent",
                    "checkpoint": str(checkpoint_path.resolve()),
                    "seed": seed,
                    "preprocessing_id": preprocessing_id,
                }
            )
    return {
        "latents": str(npz_path.resolve()),
        "metadata": str(csv_path.resolve()),
        "shape": list(z.shape),
        "blocks": blocks,
        "block_steps": int(block_steps),
        "tail_samples_excluded": int(len(current_latent) - used),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/reaching/gru_consistency_f_attribution.yaml"
    )
    parser.add_argument("--region", choices=("all", "M1"), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    region = str(args.region)
    if region not in [str(value) for value in config["transition_attribution"]["regions"]]:
        raise ValueError(f"Region {region} is not configured for attribution.")
    if int(args.seed) not in [int(value) for value in config["transition_attribution"]["seeds"]]:
        raise ValueError(f"Seed {args.seed} is not configured for attribution.")
    config["data"]["neural_region"] = region
    splits, metadata = prepare_splits(config, use_cache=True)
    control_root = (
        absolute_path(config["outputs"]["control_root"])
        / str(config["data"]["session"])
        / region
    )
    m6_dir = control_root / "latent" / "m6_nonlinear_future" / f"seed{args.seed}"
    m3_dir = control_root / "latent" / "m3_no_dynamics" / f"seed{args.seed}"
    m6_metrics = _read_json(m6_dir / "metrics.json")
    m3_metrics = _read_json(m3_dir / "metrics.json")
    stats = fit_normalization(splits["train"])
    checkpoint_stats = _normalization(m6_metrics["normalization"])
    for name in checkpoint_stats.__dict__:
        if not np.array_equal(
            np.asarray(getattr(stats, name)), np.asarray(getattr(checkpoint_stats, name))
        ):
            raise ValueError(f"Current preprocessing differs from M6 checkpoint: {name}.")
    if m6_metrics["normalization"] != m3_metrics["normalization"]:
        raise ValueError("M3 and M6 normalization records differ.")
    lag_ms = float(m6_metrics["selected_behavior_lag_ms"])
    if lag_ms != float(m3_metrics["selected_behavior_lag_ms"]):
        raise ValueError("M3 and M6 behavior lags differ.")
    aligned = aligned_for_lag(
        splits,
        stats,
        lag_ms=lag_ms,
        stride_ms=float(config["preprocessing"]["stride_ms"]),
    )
    device = resolve_device(args.device)
    input_dim = int(aligned["train"].spikes.shape[1])
    m6_checkpoint = m6_dir / "best_checkpoint.pt"
    m3_checkpoint = m3_dir / "best_checkpoint.pt"
    m6, m6_record = _load_model(
        m6_checkpoint,
        config,
        arm="m6_nonlinear_future",
        input_dim=input_dim,
        device=device,
    )
    m3, m3_record = _load_model(
        m3_checkpoint,
        config,
        arm="m3_no_dynamics",
        input_dim=input_dim,
        device=device,
    )
    if int(m6_record["seed"]) != int(args.seed) or int(m3_record["seed"]) != int(args.seed):
        raise ValueError("Checkpoint seed metadata mismatch.")
    scale_record = _fit_train_latent_scale(
        m6,
        aligned["train"],
        config,
        device,
        sample_step=int(
            config["transition_attribution"]["train_latent_scale_sample_step"]
        ),
    )
    horizon_steps = tuple(
        int(step) for step in config["transition_attribution"]["horizon_steps"]
    )
    metrics, arrays = _evaluate_paired(
        m6,
        m3,
        aligned["test"],
        stats,
        np.asarray(scale_record["std"]),
        config,
        device,
        horizon_steps=horizon_steps,
    )
    bootstrap: dict[str, Any] = {}
    for index, step in enumerate(horizon_steps):
        if step not in [
            int(value)
            for value in config["transition_attribution"]["primary_bootstrap_steps"]
        ]:
            continue
        bootstrap[str(step)] = paired_block_bootstrap_r2_gain(
            arrays["truth_velocity_mm_s"][:, index],
            arrays["m6_identity_velocity_mm_s"][:, index],
            arrays["m6_learned_f_velocity_mm_s"][:, index],
            block_steps=int(config["transition_attribution"]["bootstrap_block_steps"]),
            bootstrap_samples=int(
                config["transition_attribution"]["bootstrap_samples"]
            ),
            seed=int(config["transition_attribution"]["bootstrap_seed"])
            + (0 if region == "all" else 10000)
            + int(args.seed) * 100
            + step,
        )
    output_root = (
        absolute_path(args.output_root)
        if args.output_root
        else absolute_path(config["outputs"]["audit_root"])
        / "m6_transition_attribution"
    )
    output_dir = output_root / region / f"seed{int(args.seed)}"
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays_path = output_dir / "paired_attribution_arrays.npz"
    np.savez_compressed(arrays_path, **arrays)
    preprocessing_id = hashlib.sha256(
        json.dumps(stats.to_json(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    canonical = _write_canonical_bundle(
        output_dir,
        arrays["m6_current_latent"],
        arrays["indices"],
        aligned["test"],
        block_steps=int(config["transition_attribution"]["canonical_block_steps"]),
        region=region,
        seed=int(args.seed),
        checkpoint_path=m6_checkpoint,
        preprocessing_id=preprocessing_id,
    )
    result = {
        "schema_version": 1,
        "config": str(config_path),
        "session": str(config["data"]["session"]),
        "region": region,
        "seed": int(args.seed),
        "channel_count": input_dim,
        "behavior_lag_ms": lag_ms,
        "paired_evaluation": True,
        "teacher_latent_oracle": True,
        "oracle_analysis_only": True,
        "teacher_latent_uses_future_neural_information": True,
        "m6_checkpoint": str(m6_checkpoint.resolve()),
        "m6_checkpoint_sha256": _sha256(m6_checkpoint),
        "m3_checkpoint": str(m3_checkpoint.resolve()),
        "m3_checkpoint_sha256": _sha256(m3_checkpoint),
        "train_latent_scale": {
            "fit_split": "train",
            "sample_step": int(
                config["transition_attribution"]["train_latent_scale_sample_step"]
            ),
            "num_samples": int(scale_record["num_samples"]),
            "mean": np.asarray(scale_record["mean"]).astype(float).tolist(),
            "std": np.asarray(scale_record["std"]).astype(float).tolist(),
        },
        "metrics": metrics,
        "paired_block_bootstrap": bootstrap,
        "arrays": str(arrays_path.resolve()),
        "canonical_bundle": canonical,
        "interpretation_boundary": (
            "Pure F gain is a paired test-time module contribution within a jointly "
            "trained representation; representation and F effects are not causally independent."
        ),
    }
    write_json(output_dir / "metrics.json", result)
    print(
        json.dumps(
            {
                "output": str(output_dir),
                "region": region,
                "seed": int(args.seed),
                "origins": metrics["num_origins"],
                "pure_f_gain_128": metrics["attribution"]["32"][
                    "pure_f_gain_mean_r2"
                ],
                "pure_f_gain_256": metrics["attribution"]["64"][
                    "pure_f_gain_mean_r2"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
