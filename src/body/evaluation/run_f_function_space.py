"""Three-anchor analysis-only target-F fitting and function-space SVD reconstruction."""

from __future__ import annotations



import argparse
import copy
import csv
import hashlib

from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils.local_artifacts import load_checkpoint
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import (  # noqa: E402
    NormalizationStats,
    absolute_path,
    align_and_normalize,
    load_config,
    prepare_splits,
    write_json,
)
from src.body.evaluation.evaluate_m6_transition_attribution import _load_model  # noqa: E402
from src.body.evaluation.f_structural_pipeline import (  # noqa: E402
    EVAL_HORIZONS,
    evaluate_candidate,
    extract_split_arrays,
    fit_candidate,
    load_split_arrays,
    save_split_arrays,
)
from src.body.models.f_structural_dynamics import FirstOrderResidualMLP  # noqa: E402
from src.body.trainers.reaching import resolve_device, set_seed  # noqa: E402


FUNCTION_ORACLE_TRAIN_HORIZONS = (1, 4, 8, 16, 32, 48, 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_structural_characterization.yaml")
    parser.add_argument("--mode", choices=("fit", "svd"), required=True)
    parser.add_argument("--anchor", action="append")
    parser.add_argument("--target", action="append")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalization(value: Mapping[str, Any]) -> NormalizationStats:
    return NormalizationStats(
        **{key: np.asarray(item, dtype=np.float64) for key, item in value.items()}
    )


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _anchors(root: Path) -> list[str]:
    panel = _csv(root / "session_panel.csv")
    source = next(row["session_id"] for row in panel if row["source_session"].lower() == "true")
    middle = sorted(
        (row for row in panel if row["stratum"] == "middle"), key=lambda row: int(row["abs_days"])
    )[-1]["session_id"]
    far = sorted(
        (row for row in panel if row["stratum"] == "far"), key=lambda row: int(row["abs_days"])
    )[-1]["session_id"]
    return [source, middle, far]


def _manifest(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = _csv(absolute_path(config["outputs"]["phaseB_root"]) / "indy_session_manifest.csv")
    return [
        {
            "session_id": row["session_id"],
            "abs_days": int(row["abs_days_from_source"]),
            "signed_days": int(row["signed_days_from_source"]),
        }
        for row in rows
        if row["usable"].lower() == "true"
    ]


def _anchor_contract(config: Mapping[str, Any], root: Path, anchor: str):
    contract = _read_json(root / "session_contracts" / f"{anchor}.json")
    stats = _normalization(contract["normalization"])
    local = copy.deepcopy(config)
    local["data"]["neural_region"] = "M1"
    local["data"]["channel_registry"] = contract["channel_registry"]
    checkpoint = root / "checkpoints/F0_deterministic" / anchor / "seed0/best_checkpoint.pt"
    model, _ = _load_model(
        checkpoint, local, arm="m6_nonlinear_future", input_dim=96, device=torch.device("cpu")
    )
    del model
    return local, contract, stats, checkpoint


def _load_anchor_model(
    config: Mapping[str, Any], checkpoint: Path, device: torch.device
) -> torch.nn.Module:
    model, _ = _load_model(
        checkpoint,
        config,
        arm="m6_nonlinear_future",
        input_dim=96,
        device=device,
    )
    return model


def _source_wrapper(anchor_model: torch.nn.Module, device: torch.device) -> FirstOrderResidualMLP:
    model = FirstOrderResidualMLP(16, 32).to(device)
    model.field.load_state_dict(anchor_model.dynamics.field.state_dict())
    return model


def _target_arrays(
    config: Mapping[str, Any],
    root: Path,
    anchor: str,
    target: str,
    contract: Mapping[str, Any],
    stats: NormalizationStats,
    anchor_model: torch.nn.Module,
    device: torch.device,
    force: bool,
) -> Path:
    cache = root / "function_space" / anchor / "target_cache" / target
    cache.mkdir(parents=True, exist_ok=True)
    if all((cache / f"{split}.npz").exists() for split in ("train", "validation", "test")) and not force:
        return cache
    local = copy.deepcopy(config)
    local["data"]["neural_region"] = "M1"
    local["data"]["channel_registry"] = contract["channel_registry"]
    splits, metadata = prepare_splits(local, session_override=target, use_cache=True)
    aligned, _ = align_and_normalize(
        splits,
        lag_ms=float(contract["selected_behavior_lag_ms"]),
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        stats=stats,
    )
    definitions = {
        "train": (
            int(config["f_structural"]["function_oracle_training_sample_step"]),
            FUNCTION_ORACLE_TRAIN_HORIZONS,
        ),
        "validation": (
            int(config["f_structural"]["function_oracle_validation_sample_step"]),
            FUNCTION_ORACLE_TRAIN_HORIZONS,
        ),
        "test": (1, EVAL_HORIZONS),
    }
    for split, (sample_step, horizons) in definitions.items():
        arrays = extract_split_arrays(
            anchor_model,
            aligned[split],
            config,
            device,
            sample_step=sample_step,
            horizons=horizons,
        )
        save_split_arrays(cache / f"{split}.npz", arrays, horizons)
    train = load_split_arrays(cache / "train.npz")
    scale = train["history"][:, -1].std(axis=0)
    np.savez_compressed(cache / "train_latent_scale.npz", std=np.maximum(scale, 1e-8))
    write_json(
        cache / "metadata.json",
        {
            "anchor": anchor,
            "target": target,
            "target_preprocessing_fingerprint": metadata["fingerprint"],
            "normalization_and_lag_from_anchor": True,
            "analysis_only_target_train_validation_fit": True,
            "test_used_for_fitting": False,
        },
    )
    return cache


def _fit_one(
    config: Mapping[str, Any],
    root: Path,
    anchor: str,
    target_row: Mapping[str, Any],
    device: torch.device,
    force: bool,
) -> None:
    target = str(target_row["session_id"])
    output = root / "function_space" / anchor / "targets" / target
    if (output / "complete.json").exists() and not force:
        print(f"anchor={anchor} target={target} function_oracle skip=true", flush=True)
        return
    contract = _read_json(root / "session_contracts" / f"{anchor}.json")
    stats = _normalization(contract["normalization"])
    local = copy.deepcopy(config)
    local["data"]["neural_region"] = "M1"
    local["data"]["channel_registry"] = contract["channel_registry"]
    checkpoint = root / "checkpoints/F0_deterministic" / anchor / "seed0/best_checkpoint.pt"
    anchor_model = _load_anchor_model(local, checkpoint, device)
    cache = _target_arrays(
        local, root, anchor, target, contract, stats, anchor_model, device, force
    )
    train = load_split_arrays(cache / "train.npz")
    validation = load_split_arrays(cache / "validation.npz")
    test = load_split_arrays(cache / "test.npz")
    with np.load(cache / "train_latent_scale.npz") as value:
        scale = value["std"]
    source_model = _source_wrapper(anchor_model, device)
    source_validation = evaluate_candidate(
        source_model, "F_source_firstorder", anchor_model.velocity_decoder, validation, scale, device, batch_size=1024
    )
    source_test = evaluate_candidate(
        source_model, "F_source_firstorder", anchor_model.velocity_decoder, test, scale, device, batch_size=1024
    )
    output.mkdir(parents=True, exist_ok=True)
    oracle_checkpoint_dir = output / "oracle_checkpoint"
    if target == anchor:
        oracle_model = source_model
        oracle_validation = source_validation
        oracle_test = source_test
        oracle_checkpoint = checkpoint
        best_validation = None
    else:
        set_seed(0, True)
        oracle_model = _source_wrapper(anchor_model, device)
        oracle_config = copy.deepcopy(local)
        oracle_config["f_structural"]["candidate_epochs"] = int(
            local["f_structural"]["function_oracle_epochs"]
        )
        oracle_config["f_structural"]["candidate_patience"] = int(
            local["f_structural"]["function_oracle_patience"]
        )
        history = fit_candidate(
            oracle_model,
            "F_oracle_firstorder",
            anchor_model.velocity_decoder,
            train,
            validation,
            oracle_config,
            device,
            oracle_checkpoint_dir,
            seed=0,
        )
        oracle_checkpoint = oracle_checkpoint_dir / "best_checkpoint.pt"
        oracle_validation = evaluate_candidate(
            oracle_model, "F_oracle_firstorder", anchor_model.velocity_decoder, validation, scale, device, batch_size=1024
        )
        oracle_test = evaluate_candidate(
            oracle_model, "F_oracle_firstorder", anchor_model.velocity_decoder, test, scale, device, batch_size=1024
        )
        best_validation = min(row["validation_objective"] for row in history)
    result = {
        "anchor_session": anchor,
        "target_session": target,
        "target_abs_days_from_original_source": int(target_row["abs_days"]),
        "analysis_only": True,
        "anchor_encoder_decoder_frozen": True,
        "target_train_validation_used_for_oracle_F": target != anchor,
        "target_test_used_for_fitting": False,
        "anchor_checkpoint_sha256": _sha256(checkpoint),
        "source_F": {"validation": source_validation, "test": source_test},
        "target_oracle_F": {
            "checkpoint": str(oracle_checkpoint.resolve()),
            "checkpoint_sha256": _sha256(oracle_checkpoint),
            "best_validation_objective": best_validation,
            "validation": oracle_validation,
            "test": oracle_test,
        },
    }
    write_json(output / "result.json", result)
    write_json(output / "complete.json", {"complete": True, "analysis_only": True})
    print(f"anchor={anchor} target={target} function_oracle complete=true", flush=True)


def _load_oracle_model(
    config: Mapping[str, Any], root: Path, anchor: str, target: str, anchor_model: torch.nn.Module, device: torch.device
) -> FirstOrderResidualMLP:
    model = _source_wrapper(anchor_model, device)
    if target != anchor:
        checkpoint = root / "function_space" / anchor / "targets" / target / "oracle_checkpoint/best_checkpoint.pt"
        state = load_checkpoint(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
    return model


def _flatten_state(model: torch.nn.Module) -> tuple[np.ndarray, list[tuple[str, torch.Size, int]]]:
    values, spec = [], []
    for key, value in model.state_dict().items():
        array = value.detach().cpu().numpy().reshape(-1)
        values.append(array)
        spec.append((key, value.shape, len(array)))
    return np.concatenate(values), spec


def _load_flat_state(model: torch.nn.Module, vector: np.ndarray, spec, device: torch.device) -> None:
    state = {}
    offset = 0
    for key, shape, size in spec:
        state[key] = torch.as_tensor(vector[offset : offset + size].reshape(shape), dtype=torch.float32, device=device)
        offset += size
    model.load_state_dict(state)


@torch.no_grad()
def _svd_anchor(
    config: Mapping[str, Any], root: Path, anchor: str, targets: Sequence[Mapping[str, Any]], device: torch.device
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    contract = _read_json(root / "session_contracts" / f"{anchor}.json")
    local = copy.deepcopy(config)
    local["data"]["neural_region"] = "M1"
    local["data"]["channel_registry"] = contract["channel_registry"]
    checkpoint = root / "checkpoints/F0_deterministic" / anchor / "seed0/best_checkpoint.pt"
    anchor_model = _load_anchor_model(local, checkpoint, device)
    source_model = _source_wrapper(anchor_model, device)
    anchor_cache = root / "function_space" / anchor / "target_cache" / anchor / "train.npz"
    train = load_split_arrays(anchor_cache)
    bank_size = min(int(config["f_structural"]["function_anchor_bank_size"]), len(train["history"]))
    selected = np.linspace(0, len(train["history"]) - 1, bank_size).round().astype(int)
    bank = torch.from_numpy(train["history"][selected]).to(device)
    source_output = source_model.step(bank).cpu().numpy()
    names = [str(row["session_id"]) for row in targets]
    models = [_load_oracle_model(local, root, anchor, name, anchor_model, device) for name in names]
    function_delta = np.stack(
        [(model.step(bank).cpu().numpy() - source_output).reshape(-1) for model in models]
    )
    uncentered_u, uncentered_singular, _ = np.linalg.svd(
        function_delta, full_matrices=False
    )
    uncentered_energy = np.square(uncentered_singular)
    cumulative = np.cumsum(uncentered_energy) / max(uncentered_energy.sum(), 1e-12)
    function_mean = function_delta.mean(axis=0, keepdims=True)
    centered = function_delta - function_mean
    centered_u, centered_singular, _ = np.linalg.svd(centered, full_matrices=False)
    centered_cumulative = np.cumsum(np.square(centered_singular)) / max(
        np.square(centered_singular).sum(), 1e-12
    )
    ranks = {
        threshold: int(np.searchsorted(centered_cumulative, threshold) + 1)
        for threshold in (0.8, 0.9, 0.95)
    }
    svd_rows = []
    for component in range(1, len(centered_singular) + 1):
        svd_rows.append(
            {
                "anchor_session": anchor,
                "component": component,
                "centered_singular_value": float(centered_singular[component - 1]),
                "uncentered_singular_value": float(uncentered_singular[component - 1]),
                "cumulative_uncentered_correction_energy": float(cumulative[component - 1]),
                "cumulative_centered_variance": float(centered_cumulative[component - 1]),
                "centered_rank_80": ranks[0.8],
                "centered_rank_90": ranks[0.9],
                "centered_rank_95": ranks[0.95],
                "anchor_bank_states": bank_size,
                "latent_dim": 16,
                "n_sessions": len(names),
            }
        )
    source_parameters, parameter_spec = _flatten_state(source_model)
    parameter_delta = np.stack([_flatten_state(model)[0] - source_parameters for model in models])
    parameter_mean = parameter_delta.mean(axis=0, keepdims=True)
    centered_parameter_delta = parameter_delta - parameter_mean
    reconstruction_rows = []
    for components in [int(value) for value in config["f_structural"]["function_basis_components"]]:
        mixing = centered_u[:, :components] @ centered_u[:, :components].T
        reconstructed_function_delta = function_mean + mixing @ centered
        reconstructed_parameters = (
            source_parameters[None] + parameter_mean + mixing @ centered_parameter_delta
        )
        for target_index, target_row in enumerate(targets):
            target = names[target_index]
            reconstructed = _source_wrapper(anchor_model, device)
            _load_flat_state(reconstructed, reconstructed_parameters[target_index], parameter_spec, device)
            cache = root / "function_space" / anchor / "target_cache" / target
            test = load_split_arrays(cache / "test.npz")
            report_horizons = [32, 64]
            report_indices = [test["horizons"].tolist().index(value) for value in report_horizons]
            test_for_reconstruction = dict(test)
            test_for_reconstruction["horizons"] = np.asarray(report_horizons, dtype=np.int64)
            test_for_reconstruction["teacher"] = test["teacher"][:, report_indices]
            test_for_reconstruction["velocity"] = test["velocity"][:, report_indices]
            test_for_reconstruction["velocity_mm_s"] = test["velocity_mm_s"][:, report_indices]
            with np.load(cache / "train_latent_scale.npz") as value:
                scale = value["std"]
            metrics = evaluate_candidate(
                reconstructed,
                "F_lowrank_reconstruction",
                anchor_model.velocity_decoder,
                test_for_reconstruction,
                scale,
                device,
                batch_size=1024,
            )
            original = _read_json(root / "function_space" / anchor / "targets" / target / "result.json")
            for horizon in (32, 64):
                reconstructed_row = next(value for value in metrics["horizons"] if value["horizon_steps"] == horizon)
                source_row = next(value for value in original["source_F"]["test"]["horizons"] if value["horizon_steps"] == horizon)
                oracle_row = next(value for value in original["target_oracle_F"]["test"]["horizons"] if value["horizon_steps"] == horizon)
                denominator = oracle_row["behavior_mean_r2"] - source_row["behavior_mean_r2"]
                recovery = (
                    (reconstructed_row["behavior_mean_r2"] - source_row["behavior_mean_r2"]) / denominator
                    if abs(denominator) > 1e-8
                    else float("nan")
                )
                reconstruction_rows.append(
                    {
                        "anchor_session": anchor,
                        "target_session": target,
                        "target_abs_days_from_original_source": int(target_row["abs_days"]),
                        "components": components,
                        "horizon_steps": horizon,
                        "horizon_ms": 4 * horizon,
                        "source_behavior_r2": source_row["behavior_mean_r2"],
                        "target_oracle_behavior_r2": oracle_row["behavior_mean_r2"],
                        "reconstructed_behavior_r2": reconstructed_row["behavior_mean_r2"],
                        "oracle_recovery_fraction": recovery,
                        "reconstructed_latent_nrmse": reconstructed_row["latent_nrmse"],
                        "anchor_bank_function_relative_error": float(
                            np.linalg.norm(
                                reconstructed_function_delta[target_index]
                                - function_delta[target_index]
                            )
                            / max(np.linalg.norm(function_delta[target_index]), 1e-12)
                        ),
                        "coefficient_basis_selected_in_function_space": True,
                        "off_bank_realization": "function-space centered-PC mixing plus mean applied to aligned parameter deltas; reported as approximation",
                        "analysis_only": True,
                    }
                )
    np.savez_compressed(
        root / "function_space" / anchor / "function_space_svd.npz",
        session_ids=np.asarray(names),
        centered_singular_values=centered_singular,
        uncentered_singular_values=uncentered_singular,
        centered_left_coefficients=centered_u,
        uncentered_left_coefficients=uncentered_u,
        cumulative_uncentered_energy=cumulative,
        centered_cumulative_variance=centered_cumulative,
        anchor_bank_indices=selected,
    )
    return svd_rows, reconstruction_rows


def main() -> None:
    args = parse_args()
    config, _ = load_config(args.config)
    root = absolute_path(config["outputs"]["f_structural_root"])
    anchors = _anchors(root)
    if args.anchor:
        requested = set(args.anchor)
        anchors = [value for value in anchors if value in requested]
        if len(anchors) != len(requested):
            raise ValueError(f"Unknown anchor: {sorted(requested.difference(anchors))}")
    targets = sorted(_manifest(config), key=lambda row: row["session_id"])
    if args.target:
        requested_targets = set(args.target)
        targets = [row for row in targets if row["session_id"] in requested_targets]
        found_targets = {row["session_id"] for row in targets}
        if found_targets != requested_targets:
            raise ValueError(f"Unknown targets: {sorted(requested_targets - found_targets)}")
    device = resolve_device(args.device)
    if args.mode == "fit":
        jobs = [(anchor, target) for anchor in anchors for target in targets]
        jobs = [job for index, job in enumerate(jobs) if index % args.num_shards == args.shard_index]
        for anchor, target in jobs:
            _fit_one(config, root, anchor, target, device, args.force)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        if args.num_shards != 1 or args.shard_index != 0:
            raise ValueError("SVD aggregation is single-process after all fits complete.")
        svd_rows, reconstruction_rows = [], []
        for anchor in anchors:
            for target in targets:
                marker = root / "function_space" / anchor / "targets" / target["session_id"] / "complete.json"
                if not marker.exists():
                    raise FileNotFoundError(f"Function oracle incomplete: {marker}")
            current_svd, current_reconstruction = _svd_anchor(
                config, root, anchor, targets, device
            )
            svd_rows.extend(current_svd)
            reconstruction_rows.extend(current_reconstruction)
        _write_csv(root / "F_function_space_svd.csv", svd_rows)
        _write_csv(root / "F_lowrank_reconstruction.csv", reconstruction_rows)
        print("function_space_svd complete=true", flush=True)


if __name__ == "__main__":
    main()
