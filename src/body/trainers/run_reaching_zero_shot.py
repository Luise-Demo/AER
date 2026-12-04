"""Frozen-source Indy zero-shot evaluation and drift decomposition."""

from __future__ import annotations



import argparse
import copy
import csv

from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils.local_artifacts import load_checkpoint
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import (
    NormalizationStats,
    absolute_path,
    align_and_normalize,
    fit_normalization,
    load_config,
    prepare_splits,
    write_json,
)
from src.body.evaluation.reaching_drift_metrics import (
    behavior_conditioned_latent_drift,
    extract_consecutive_latents,
    fit_oracle_linear_dynamics,
    latent_distribution_drift,
    latent_distribution_summary,
    observation_drift,
    observation_summary,
    operator_drift,
    rollout_oracle_linear_dynamics,
    target_oracle_neural_stats,
)
from src.body.evaluation.reaching_dynamics_controls import evaluate_latent_with_controls
from src.body.evaluation.reaching_session_manifest import write_manifest
from src.body.models.reaching_decoders import DirectGRUDecoder, LatentVelocityModel
from src.body.trainers.reaching import evaluate_direct_gru, resolve_device
from src.body.trainers.reaching_dynamics import (
    _arm_dynamics,
    evaluate_current_only,
    evaluate_direct_future_gru,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/cross_session_drift.yaml")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--session", action="append", help="Explicit target; may be repeated.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            for key in (
                "elapsed_days_from_source",
                "absolute_elapsed_days",
                "num_M1_channels",
                "num_S1_channels",
                "total_channels",
            ):
                row[key] = int(row[key])
            row["usable"] = str(row["usable"]).lower() == "true"
            rows.append(row)
    return rows


def _stats(value: Mapping[str, Any]) -> NormalizationStats:
    return NormalizationStats(
        **{key: np.asarray(item, dtype=np.float64) for key, item in value.items()}
    )


def _same_stats(left: NormalizationStats, right: NormalizationStats) -> bool:
    return all(
        np.allclose(getattr(left, key), getattr(right, key), atol=1e-10)
        for key in left.__dict__
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def select_smoke_sessions(
    manifest: Sequence[Mapping[str, Any]], *, source_session: str, count: int
) -> list[str]:
    candidates = sorted(
        [row for row in manifest if bool(row["usable"]) and row["session_id"] != source_session],
        key=lambda row: (int(row["absolute_elapsed_days"]), str(row["session_id"])),
    )
    if len(candidates) < int(count):
        raise ValueError("Not enough usable target sessions for smoke selection.")
    indices = np.linspace(0, len(candidates) - 1, int(count)).round().astype(int)
    selected: list[str] = []
    for index in indices:
        session = str(candidates[int(index)]["session_id"])
        if session not in selected:
            selected.append(session)
    if len(selected) != int(count):
        for row in candidates:
            session = str(row["session_id"])
            if session not in selected:
                selected.append(session)
            if len(selected) == int(count):
                break
    return selected


def _load_latent_model(
    checkpoint_path: Path,
    *,
    config: Mapping[str, Any],
    arm: str,
    input_dim: int,
    device: torch.device,
) -> LatentVelocityModel:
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
    return model


def _load_direct_model(
    checkpoint_path: Path,
    *,
    config: Mapping[str, Any],
    input_dim: int,
    device: torch.device,
) -> DirectGRUDecoder:
    model_config = config["latent_model"]
    model = DirectGRUDecoder(
        input_dim,
        projection_dim=int(model_config["projection_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        future_steps=int(config["evaluation"]["rollout_steps"]),
    ).to(device)
    checkpoint = load_checkpoint(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return model


def _phase_paths(
    config: Mapping[str, Any], source_session: str, model_name: str, seed: int
) -> tuple[Path, Path, Path]:
    phase_root = absolute_path(config["outputs"]["control_root"]) / source_session / "M1"
    if model_name == "direct_future_gru":
        directory = phase_root / model_name / f"seed{seed}"
    else:
        directory = phase_root / "latent" / model_name / f"seed{seed}"
    return directory, directory / "best_checkpoint.pt", directory / "metrics.json"


def _model_source_stats(
    config: Mapping[str, Any], source_session: str
) -> NormalizationStats:
    reference: NormalizationStats | None = None
    for model_name in config["cross_session"]["models"]:
        for seed in config["training"]["seeds"]:
            _, checkpoint_path, metrics_path = _phase_paths(
                config, source_session, str(model_name), int(seed)
            )
            if not checkpoint_path.exists() or not metrics_path.exists():
                raise FileNotFoundError(
                    f"Phase A must finish before zero-shot evaluation: {checkpoint_path}"
                )
            current = _stats(_read(metrics_path)["normalization"])
            if reference is None:
                reference = current
            elif not _same_stats(reference, current):
                raise ValueError("Phase-A source models do not share identical normalization.")
    assert reference is not None
    return reference


def _save_latent_bundle(
    path: Path,
    *,
    latent: np.ndarray,
    indices: np.ndarray,
    aligned_split: Any,
    session_id: str,
    model_name: str,
    seed: int,
    normalization_condition: str,
    checkpoint: Path,
) -> None:
    timestamps = aligned_split.neural_times_s[indices]
    velocity = aligned_split.velocity_mm_s[indices]
    speed = np.linalg.norm(velocity, axis=1)
    direction = np.arctan2(velocity[:, 1], velocity[:, 0])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        Z=latent[None].astype(np.float32),
        indices=indices.astype(np.int64),
        timestamp_s=timestamps.astype(np.float64),
        velocity_mm_s=velocity.astype(np.float32),
        speed_mm_s=speed.astype(np.float32),
        direction_rad=direction.astype(np.float32),
    )
    metadata = {
        "trial_id": f"{session_id}:continuous_test",
        "entity_id": "indy",
        "group_id": session_id,
        "condition": "continuous_reaching",
        "split": "test",
        "layer": f"{model_name}:latent",
        "seed": int(seed),
        "normalization_condition": normalization_condition,
        "checkpoint": str(checkpoint),
        "tensor_layout": "[trial=1,time,feature]",
        "latent_time_step_s": 0.004,
    }
    write_json(path.with_suffix(".metadata.json"), metadata)


def _oracle_model_npz(path: Path, model: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        coefficient=np.asarray(model["coefficient"]),
        intercept=np.asarray(model["intercept"]),
        alpha=np.asarray(float(model["alpha"])),
        num_fit_pairs=np.asarray(int(model["num_fit_pairs"])),
    )


def _load_oracle_model(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as value:
        return {
            "coefficient": value["coefficient"],
            "intercept": value["intercept"],
            "alpha": float(value["alpha"]),
            "num_fit_pairs": int(value["num_fit_pairs"]),
        }


def _source_reference_paths(
    output_root: Path, model_name: str, seed: int
) -> tuple[Path, Path, Path]:
    directory = output_root / "source_references" / model_name / f"seed{seed}"
    return (
        directory / "latents.npz",
        directory / "observation_summary.json",
        directory / "oracle_linear_dynamics.npz",
    )


def _metric_value(metrics: Mapping[str, Any], step: int, key: str = "mean_r2") -> float:
    return float(metrics[str(int(step))][key])


def _evaluate_one(
    *,
    config: Mapping[str, Any],
    source_session: str,
    target_row: Mapping[str, Any],
    model_name: str,
    seed: int,
    normalization_condition: str,
    splits: Mapping[str, Any],
    aligned: Mapping[str, Any],
    transform_stats: NormalizationStats,
    source_stats: NormalizationStats,
    output_root: Path,
    registry: Sequence[str],
    device: torch.device,
    force: bool,
) -> dict[str, Any]:
    target_session = str(target_row["session_id"])
    directory = (
        output_root
        / "evaluations"
        / target_session
        / model_name
        / f"seed{seed}"
        / normalization_condition
    )
    metrics_path = directory / "metrics.json"
    if metrics_path.exists() and not force:
        return _read(metrics_path)
    directory.mkdir(parents=True, exist_ok=True)
    phase_directory, checkpoint_path, source_metrics_path = _phase_paths(
        config, source_session, model_name, seed
    )
    source_metrics = _read(source_metrics_path)
    checkpoint_stats = _stats(source_metrics["normalization"])
    if not _same_stats(checkpoint_stats, source_stats):
        raise ValueError(f"Unexpected source stats in {source_metrics_path}.")
    input_dim = len(registry)
    future_steps = [int(value) for value in config["cross_session"]["future_horizon_steps"]]
    dynamics_steps = [int(value) for value in config["cross_session"]["dynamics_horizon_steps"]]
    row: dict[str, Any] = {
        "source_session": source_session,
        "target_session": target_session,
        "target_date": target_row["date"],
        "elapsed_days": int(target_row["elapsed_days_from_source"]),
        "absolute_elapsed_days": int(target_row["absolute_elapsed_days"]),
        "region": "M1",
        "num_channels": input_dim,
        "model": model_name,
        "seed": int(seed),
        "normalization_condition": normalization_condition,
        "oracle_analysis_only": normalization_condition == "target_oracle",
        "source_model_frozen": True,
        "source_normalization_frozen": normalization_condition == "source",
        "target_labels_used_for_model_selection": False,
        "checkpoint": str(checkpoint_path),
        "selected_behavior_lag_ms": float(source_metrics["selected_behavior_lag_ms"]),
    }

    if model_name == "direct_future_gru":
        model = _load_direct_model(
            checkpoint_path, config=config, input_dim=input_dim, device=device
        )
        future_metrics, predictions = evaluate_direct_future_gru(
            model, aligned["test"], transform_stats, config, device
        )
        current_metrics, _ = evaluate_direct_gru(
            model, aligned["test"], transform_stats, config, device
        )
        indices = predictions["indices"]
        row.update(
            {
                "current_R2_x": current_metrics["r2_x"],
                "current_R2_y": current_metrics["r2_y"],
                "current_mean_R2": current_metrics["mean_r2"],
                "current_RMSE_mm_s": current_metrics["rmse_mm_s"],
                "current_Pearson_r": current_metrics["mean_pearson_r"],
            }
        )
        for step in future_steps:
            milliseconds = int(step * float(config["preprocessing"]["stride_ms"]))
            row[f"future_R2_{milliseconds}"] = _metric_value(
                future_metrics["future_velocity"], step
            )
            row[f"future_RMSE_{milliseconds}"] = _metric_value(
                future_metrics["future_velocity"], step, "rmse_mm_s"
            )
        latent_arrays = None
        del model
    else:
        model = _load_latent_model(
            checkpoint_path,
            config=config,
            arm=model_name,
            input_dim=input_dim,
            device=device,
        )
        current_metrics = evaluate_current_only(
            model, aligned["test"], transform_stats, config, device
        )
        controls_path = phase_directory / "extended_controls_metrics.json"
        selected_local_window = int(_read(controls_path)["selected_local_linear_window"])
        control_metrics, latent_arrays = evaluate_latent_with_controls(
            model,
            aligned["test"],
            transform_stats,
            config,
            device,
            local_linear_windows=(selected_local_window,),
            return_target_future_latent=True,
        )
        indices = latent_arrays["indices"]
        primary_method = "learned" if model_name == "m6_nonlinear_future" else "identity"
        row.update(
            {
                "current_R2_x": current_metrics["r2_x"],
                "current_R2_y": current_metrics["r2_y"],
                "current_mean_R2": current_metrics["mean_r2"],
                "current_RMSE_mm_s": current_metrics["rmse_mm_s"],
                "current_Pearson_r": current_metrics["mean_pearson_r"],
                "selected_local_linear_window": selected_local_window,
            }
        )
        for step in future_steps:
            milliseconds = int(step * float(config["preprocessing"]["stride_ms"]))
            row[f"future_R2_{milliseconds}"] = _metric_value(
                control_metrics["future_velocity"][primary_method], step
            )
            row[f"future_RMSE_{milliseconds}"] = _metric_value(
                control_metrics["future_velocity"][primary_method], step, "rmse_mm_s"
            )
        for step in dynamics_steps:
            milliseconds = int(step * float(config["preprocessing"]["stride_ms"]))
            row[f"identity_latent_RMSE_{milliseconds}"] = float(
                control_metrics["latent_rmse"]["identity"][str(step)]
            )
            row[f"local_linear_latent_RMSE_{milliseconds}"] = float(
                control_metrics["latent_rmse"][f"local_linear_w{selected_local_window}"][str(step)]
            )
            dynamics_method = "learned" if model_name == "m6_nonlinear_future" else f"local_linear_w{selected_local_window}"
            row[f"dynamics_RMSE_{milliseconds}"] = float(
                control_metrics["latent_rmse"][dynamics_method][str(step)]
            )

        maximum_pairs = int(config["cross_session"]["oracle_linear_max_fit_samples"])
        train_latent = extract_consecutive_latents(
            model,
            aligned["train"],
            config,
            device,
            maximum_samples=maximum_pairs + 1,
        )["latent"]
        oracle_model = fit_oracle_linear_dynamics(
            train_latent,
            alpha=float(config["cross_session"]["oracle_linear_alpha"]),
            maximum_pairs=maximum_pairs,
        )
        oracle_rmse = rollout_oracle_linear_dynamics(
            oracle_model,
            latent_arrays["current_latent"],
            latent_arrays["target_future_latent"],
            horizons=dynamics_steps,
        )
        oracle_path = directory / "target_oracle_linear_dynamics.npz"
        _oracle_model_npz(oracle_path, oracle_model)
        for step in dynamics_steps:
            milliseconds = int(step * float(config["preprocessing"]["stride_ms"]))
            value = float(oracle_rmse[str(step)])
            row[f"target_oracle_dynamics_RMSE_{milliseconds}"] = value
            row[f"dynamics_mismatch_{milliseconds}"] = (
                float(row[f"dynamics_RMSE_{milliseconds}"]) - value
            )

        latent_path = directory / "test_latents.npz"
        _save_latent_bundle(
            latent_path,
            latent=latent_arrays["current_latent"],
            indices=indices,
            aligned_split=aligned["test"],
            session_id=target_session,
            model_name=model_name,
            seed=seed,
            normalization_condition=normalization_condition,
            checkpoint=checkpoint_path,
        )
        row["latent_artifact"] = str(latent_path)
        row["target_oracle_dynamics_artifact"] = str(oracle_path)

        source_latent_path, _, source_oracle_path = _source_reference_paths(
            output_root, model_name, seed
        )
        if target_session == source_session and normalization_condition == "source":
            source_latent_path.parent.mkdir(parents=True, exist_ok=True)
            # Keep a stable, compact source reference separate from per-session outputs.
            np.savez_compressed(
                source_latent_path,
                Z=latent_arrays["current_latent"].astype(np.float32),
                velocity_mm_s=aligned["test"].velocity_mm_s[indices].astype(np.float32),
            )
            _oracle_model_npz(source_oracle_path, oracle_model)
        if not source_latent_path.exists() or not source_oracle_path.exists():
            raise FileNotFoundError("Source reference must be evaluated before target sessions.")
        with np.load(source_latent_path, allow_pickle=False) as source_value:
            source_latent = source_value["Z"]
            source_velocity = source_value["velocity_mm_s"]
        target_latent = latent_arrays["current_latent"]
        target_velocity = aligned["test"].velocity_mm_s[indices]
        row.update(
            latent_distribution_drift(
                latent_distribution_summary(source_latent),
                latent_distribution_summary(target_latent),
            )
        )
        row.update(
            behavior_conditioned_latent_drift(
                source_latent,
                source_velocity,
                target_latent,
                target_velocity,
                direction_bins=int(config["cross_session"]["direction_bins"]),
                minimum_samples=int(config["cross_session"]["minimum_behavior_bin_samples"]),
            )
        )
        row["dynamics_operator_drift"] = operator_drift(
            _load_oracle_model(source_oracle_path), oracle_model
        )
        del latent_arrays, train_latent, model

    raw_for_indices = splits["test"].spikes[indices]
    target_observation = observation_summary(aligned["test"].spikes[indices], raw_for_indices)
    _, source_observation_path, _ = _source_reference_paths(
        output_root, "observation", 0
    )
    if target_session == source_session and normalization_condition == "source":
        write_json(
            source_observation_path,
            {
                "normalized_mean": np.asarray(target_observation["normalized_mean"]).tolist(),
                "normalized_std": np.asarray(target_observation["normalized_std"]).tolist(),
                "population_count_per_bin": target_observation["population_count_per_bin"],
            },
        )
    if not source_observation_path.exists():
        raise FileNotFoundError("Source observation reference is missing.")
    row.update(observation_drift(_read(source_observation_path), target_observation))
    row["num_test_origins"] = int(len(indices))
    write_json(metrics_path, row)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def _collect_rows(output_root: Path) -> list[dict[str, Any]]:
    return [
        _read(path)
        for path in sorted((output_root / "evaluations").glob("*/*/seed*/*/metrics.json"))
    ]


def _wide_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row["target_session"]), str(row["model"]), int(row["seed"]))
        grouped.setdefault(key, {})[str(row["normalization_condition"])] = row
    output: list[dict[str, Any]] = []
    for (session, model, seed), values in sorted(grouped.items()):
        source = values.get("source")
        if source is None:
            continue
        oracle = values.get("target_oracle", source if session == source["source_session"] else None)
        row = dict(source)
        row["source_norm_current_R2"] = source["current_mean_R2"]
        row["oracle_norm_current_R2"] = float("nan") if oracle is None else oracle["current_mean_R2"]
        for milliseconds in (64, 128, 256, 384):
            row[f"source_norm_future_R2_{milliseconds}"] = source.get(
                f"future_R2_{milliseconds}", float("nan")
            )
            row[f"oracle_norm_future_R2_{milliseconds}"] = (
                float("nan") if oracle is None else oracle.get(f"future_R2_{milliseconds}", float("nan"))
            )
        if oracle is not None:
            for key, value in oracle.items():
                if any(
                    key.startswith(prefix)
                    for prefix in (
                        "input_",
                        "population_",
                        "latent_",
                        "behavior_conditioned_",
                        "dynamics_",
                        "target_oracle_",
                    )
                ):
                    row[f"oracle_norm_{key}"] = value
        output.append(row)
    return output


def _seed_summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["target_session"]),
            str(row["model"]),
            str(row["normalization_condition"]),
        )
        grouped.setdefault(key, []).append(row)
    metrics = [
        "current_mean_R2",
        "future_R2_64",
        "future_R2_128",
        "future_R2_256",
        "future_R2_384",
        "latent_mean_drift",
        "latent_cov_drift",
        "dynamics_mismatch_128",
        "dynamics_mismatch_256",
    ]
    output: list[dict[str, Any]] = []
    for (session, model, condition), group in sorted(grouped.items()):
        row: dict[str, Any] = {
            "target_session": session,
            "model": model,
            "normalization_condition": condition,
            "num_seeds": len(group),
            "elapsed_days": group[0]["elapsed_days"],
        }
        for metric in metrics:
            values = np.asarray(
                [float(value[metric]) for value in group if metric in value], dtype=np.float64
            )
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else float("nan")
            row[f"{metric}_sd"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0 if len(values) else float("nan")
            )
        output.append(row)
    return output


def _verify_smoke(
    rows: Sequence[Mapping[str, Any]],
    *,
    sessions: Sequence[str],
    models: Sequence[str],
    seeds: Sequence[int],
    output_root: Path,
) -> dict[str, Any]:
    errors: list[str] = []
    observed_lags: set[float] = set()
    for session in sessions:
        for model in models:
            for seed in seeds:
                matches = [
                    row
                    for row in rows
                    if row["target_session"] == session
                    and row["model"] == model
                    and int(row["seed"]) == int(seed)
                ]
                conditions = {row["normalization_condition"] for row in matches}
                if conditions != {"source", "target_oracle"}:
                    errors.append(f"{session}/{model}/seed{seed}: conditions={conditions}")
                for row in matches:
                    observed_lags.add(float(row["selected_behavior_lag_ms"]))
                    for key in ("current_mean_R2", "future_R2_128", "future_R2_256"):
                        if not np.isfinite(float(row[key])):
                            errors.append(f"{session}/{model}/seed{seed}: nonfinite {key}")
                    for key in ("input_mean_drift", "input_std_drift"):
                        if not np.isfinite(float(row[key])):
                            errors.append(f"{session}/{model}/seed{seed}: nonfinite {key}")
                    if int(row["num_channels"]) != 96 or row["region"] != "M1":
                        errors.append(f"{session}/{model}/seed{seed}: channel registry mismatch")
                    if not row["source_model_frozen"] or row["target_labels_used_for_model_selection"]:
                        errors.append(f"{session}/{model}/seed{seed}: frozen zero-shot flags invalid")
                    if not Path(str(row["checkpoint"])).exists():
                        errors.append(f"{session}/{model}/seed{seed}: checkpoint missing")
                    if row["normalization_condition"] == "source" and not row["source_normalization_frozen"]:
                        errors.append(f"{session}/{model}/seed{seed}: source normalization flag missing")
                    if row["normalization_condition"] == "target_oracle" and not row["oracle_analysis_only"]:
                        errors.append(f"{session}/{model}/seed{seed}: oracle flag missing")
                    if model != "direct_future_gru":
                        for key in (
                            "latent_mean_drift",
                            "latent_cov_drift",
                            "dynamics_RMSE_128",
                            "target_oracle_dynamics_RMSE_128",
                            "dynamics_mismatch_128",
                            "dynamics_operator_drift",
                        ):
                            if not np.isfinite(float(row[key])):
                                errors.append(f"{session}/{model}/seed{seed}: nonfinite {key}")
                        if int(row["behavior_conditioned_bins_used"]) <= 0:
                            errors.append(f"{session}/{model}/seed{seed}: no behavior-conditioned bins")
                        latent_path = Path(str(row["latent_artifact"]))
                        oracle_path = Path(str(row["target_oracle_dynamics_artifact"]))
                        if not latent_path.exists() or not oracle_path.exists():
                            errors.append(f"{session}/{model}/seed{seed}: latent/oracle artifact missing")
                            continue
                        with np.load(latent_path, allow_pickle=False) as value:
                            latent = value["Z"]
                            required_keys = {
                                "Z",
                                "indices",
                                "timestamp_s",
                                "velocity_mm_s",
                                "speed_mm_s",
                                "direction_rad",
                            }
                            if set(value.files) != required_keys:
                                errors.append(f"{session}/{model}/seed{seed}: latent keys invalid")
                            if latent.ndim != 3 or latent.shape[0] != 1 or latent.shape[2] != 16:
                                errors.append(
                                    f"{session}/{model}/seed{seed}: latent shape={latent.shape}"
                                )
                            if not np.isfinite(latent).all():
                                errors.append(f"{session}/{model}/seed{seed}: latent nonfinite")
                        with np.load(oracle_path, allow_pickle=False) as value:
                            if value["coefficient"].shape != (16, 16):
                                errors.append(
                                    f"{session}/{model}/seed{seed}: oracle shape invalid"
                                )
    if len(observed_lags) != 1:
        errors.append(f"source lag was not frozen: observed={sorted(observed_lags)}")
    observation_reference = (
        output_root / "source_references" / "observation" / "seed0" / "observation_summary.json"
    )
    if not observation_reference.exists():
        errors.append("source observation reference missing")
    return {
        "passed": not errors,
        "errors": errors,
        "sessions": list(sessions),
        "models": list(models),
        "seeds": [int(value) for value in seeds],
        "checks": [
            "source and target-oracle conditions present",
            "core current/128/256 metrics finite",
            "oracle condition marked analysis-only",
            "source checkpoint and lag frozen",
            "exact common M1 96-channel contract",
            "latent [1,time,16] bundle and finite drift metrics",
            "target-train oracle operator [16,16]",
            "behavior-conditioned bins and source observation reference",
        ],
    }


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    source_session = str(config["cross_session"]["source_session"])
    output_root = (
        absolute_path(args.output_dir)
        if args.output_dir
        else absolute_path(config["outputs"]["drift_root"]) / f"source_{source_session}"
    )
    manifest_path = output_root / "indy_session_manifest.csv"
    registry_path = output_root / "indy_common_m1_registry.json"
    if not manifest_path.exists() or not registry_path.exists():
        raise FileNotFoundError("Run reaching_session_manifest before zero-shot evaluation.")
    manifest = _read_manifest(manifest_path)
    registry = _read(registry_path)["common_M1_registry"]
    if len(registry) != 96:
        raise ValueError(f"Primary common M1 registry has {len(registry)} channels, not 96.")
    source_stats = _model_source_stats(config, source_session)
    usable = {str(row["session_id"]): row for row in manifest if bool(row["usable"])}
    if args.session:
        targets = [str(value) for value in args.session]
    elif args.mode == "smoke":
        targets = select_smoke_sessions(
            manifest,
            source_session=source_session,
            count=int(config["cross_session"]["smoke_target_count"]),
        )
        write_json(
            output_root / "smoke_selection.json",
            {
                "source_session": source_session,
                "targets": targets,
                "selection": "even quantiles of absolute elapsed day; no performance used",
            },
        )
    else:
        verification_path = output_root / "smoke_verification.json"
        if not verification_path.exists() or not bool(_read(verification_path).get("passed")):
            raise RuntimeError("Full sweep is gated on a passing smoke_verification.json.")
        targets = sorted(
            [session for session in usable if session != source_session],
            key=lambda session: (int(usable[session]["absolute_elapsed_days"]), session),
        )
    unknown = [session for session in targets if session not in usable]
    if unknown:
        raise ValueError(f"Requested sessions are not usable: {unknown}")
    ordered_sessions = [source_session, *[value for value in targets if value != source_session]]
    device = resolve_device(args.device)
    models = [str(value) for value in config["cross_session"]["models"]]
    seeds = [int(value) for value in config["training"]["seeds"]]
    normalizations = [str(value) for value in config["cross_session"]["normalization_conditions"]]
    for session in ordered_sessions:
        session_config = copy.deepcopy(config)
        session_config["data"]["neural_region"] = "M1"
        session_config["data"]["channel_registry"] = list(registry)
        splits, metadata = prepare_splits(session_config, session_override=session, use_cache=True)
        if splits["train"].spikes.shape[1] != len(registry):
            raise AssertionError(f"Channel registry mismatch for {session}.")
        target_train_stats = fit_normalization(splits["train"])
        stats_by_condition = {
            "source": source_stats,
            "target_oracle": target_oracle_neural_stats(source_stats, target_train_stats),
        }
        lag_ms = float(
            _read(
                absolute_path(config["outputs"]["control_root"])
                / source_session
                / "M1"
                / "lag_selection.json"
            )["selected_behavior_lag_ms"]
        )
        aligned_by_condition = {
            condition: align_and_normalize(
                splits,
                lag_ms=lag_ms,
                stride_ms=float(config["preprocessing"]["stride_ms"]),
                stats=stats_by_condition[condition],
            )[0]
            for condition in normalizations
        }
        write_json(
            output_root / "session_metadata" / f"{session}.json",
            {
                **metadata,
                "common_channel_registry": list(registry),
                "source_behavior_lag_ms": lag_ms,
                "target_stats_used_for_formal_zero_shot": False,
            },
        )
        conditions = ["source"] if session == source_session else normalizations
        for condition in conditions:
            for seed in seeds:
                for model_name in models:
                    row = _evaluate_one(
                        config=session_config,
                        source_session=source_session,
                        target_row=usable[session],
                        model_name=model_name,
                        seed=seed,
                        normalization_condition=condition,
                        splits=splits,
                        aligned=aligned_by_condition[condition],
                        transform_stats=stats_by_condition[condition],
                        source_stats=source_stats,
                        output_root=output_root,
                        registry=registry,
                        device=device,
                        force=args.force,
                    )
                    print(
                        f"target={session} model={model_name} seed={seed} norm={condition} "
                        f"current_R2={row['current_mean_R2']:.4f} "
                        f"future128_R2={row['future_R2_128']:.4f}"
                    )
    rows = _collect_rows(output_root)
    _write_csv(output_root / "indy_zero_shot_results_long.csv", rows)
    _write_csv(output_root / "indy_zero_shot_results.csv", _wide_rows(rows))
    _write_csv(output_root / "indy_zero_shot_seed_summary.csv", _seed_summary(rows))
    if args.mode == "smoke" and not args.session:
        verification = _verify_smoke(
            rows,
            sessions=targets,
            models=models,
            seeds=seeds,
            output_root=output_root,
        )
        write_json(output_root / "smoke_verification.json", verification)
        if not verification["passed"]:
            raise RuntimeError(f"Smoke verification failed: {verification['errors']}")
    print(f"config={config_path}")
    print(f"mode={args.mode} sessions={ordered_sessions}")
    print(f"results={output_root / 'indy_zero_shot_results.csv'}")


if __name__ == "__main__":
    main()
