"""Extract frozen within-session latents and fit staged F-structure candidates."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib

from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import norm
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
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
    TRAIN_HORIZONS,
    evaluate_candidate,
    evaluate_f0_dynamics,
    extract_split_arrays,
    fit_candidate,
    load_split_arrays,
    residual_statistics,
    save_split_arrays,
    stochastic_calibration,
)
from src.body.models.f_structural_dynamics import (  # noqa: E402
    ConditionalTimescaleMLP,
    FirstOrderResidualMLP,
    GaussianTransition,
    GlobalLinearDynamics,
    LinearCoreSmallResidualDynamics,
    LowRankResidualLinearDynamics,
    SecondOrderResidualMLP,
    ShortHistoryResidualMLP,
    StableRotationDissipationDynamics,
    parameter_count,
)
from src.body.models.reaching_decoders import rollout_dynamics  # noqa: E402
from src.body.trainers.reaching import resolve_device, set_seed  # noqa: E402


STAGE_MODELS = {
    "timescale": ["T1_direct4", "T1_direct16", "T1_direct32", "T1_direct64", "T2_shared_multiscale"],
    "markov": ["M2_second_order", "M3_history4"],
    "stochastic": ["S1_global_diag", "S2_state_diag"],
    "structured": [
        "D1_global_linear",
        "D2_lowrank_r2",
        "D2_lowrank_r4",
        "D2_lowrank_r8",
        "D3_stable_rotation_dissipation",
        "D4_linear_small_residual",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_structural_characterization.yaml")
    parser.add_argument(
        "--stage", choices=("extract", "reference", "timescale", "markov", "residual", "stochastic", "structured"), required=True
    )
    parser.add_argument("--job-scope", choices=("seed0", "confirmatory", "all"), default="seed0")
    parser.add_argument("--model", action="append")
    parser.add_argument("--session", action="append")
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


def _panel(path: Path) -> list[dict[str, Any]]:
    output = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            row["confirmatory_multiseed"] = str(row["confirmatory_multiseed"]).lower() == "true"
            row["source_session"] = str(row["source_session"]).lower() == "true"
            row["abs_days"] = int(row["abs_days"])
            output.append(row)
    return output


def _jobs(root: Path, scope: str, sessions: Sequence[str] | None) -> list[tuple[dict[str, Any], int]]:
    panel = _panel(root / "session_panel.csv")
    jobs = []
    for row in panel:
        seeds = [0, 1, 2] if row["confirmatory_multiseed"] else [0]
        for seed in seeds:
            if scope == "seed0" and seed != 0:
                continue
            if scope == "confirmatory" and seed == 0:
                continue
            if sessions and row["session_id"] not in sessions:
                continue
            f0 = root / "checkpoints/F0_deterministic" / row["session_id"] / f"seed{seed}/complete.json"
            if not f0.exists():
                raise FileNotFoundError(f"F0 is not complete: {f0}")
            jobs.append((row, seed))
    return jobs


def _prepare(
    config: Mapping[str, Any], root: Path, session: str
) -> tuple[dict[str, Any], Mapping[str, Any], NormalizationStats, float]:
    contract = _read_json(root / "session_contracts" / f"{session}.json")
    local = copy.deepcopy(config)
    local["data"]["neural_region"] = "M1"
    local["data"]["channel_registry"] = contract["channel_registry"]
    splits, metadata = prepare_splits(local, session_override=session, use_cache=True)
    if metadata["fingerprint"] != contract["preprocessing_fingerprint"]:
        raise ValueError(f"Preprocessing fingerprint changed: {session}")
    stats = _normalization(contract["normalization"])
    aligned, _ = align_and_normalize(
        splits,
        lag_ms=float(contract["selected_behavior_lag_ms"]),
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        stats=stats,
    )
    return local, aligned, stats, float(contract["selected_behavior_lag_ms"])


def _load_f0(
    config: Mapping[str, Any], root: Path, session: str, seed: int, device: torch.device
) -> tuple[torch.nn.Module, Path]:
    path = root / "checkpoints/F0_deterministic" / session / f"seed{seed}/best_checkpoint.pt"
    model, _ = _load_model(
        path,
        config,
        arm="m6_nonlinear_future",
        input_dim=96,
        device=device,
    )
    return model, path


def _cache_arrays(
    config: Mapping[str, Any],
    root: Path,
    session: str,
    seed: int,
    model: torch.nn.Module,
    aligned: Mapping[str, Any],
    device: torch.device,
    *,
    force: bool,
) -> Path:
    cache = root / "latent_cache" / session / f"seed{seed}"
    cache.mkdir(parents=True, exist_ok=True)
    definitions = {
        "train": (int(config["f_structural"]["training_sample_step"]), TRAIN_HORIZONS),
        "validation": (int(config["f_structural"]["validation_sample_step"]), TRAIN_HORIZONS),
        "test": (1, EVAL_HORIZONS),
    }
    for split_name, (sample_step, horizons) in definitions.items():
        path = cache / f"{split_name}.npz"
        if path.exists() and not force:
            continue
        arrays = extract_split_arrays(
            model,
            aligned[split_name],
            config,
            device,
            sample_step=sample_step,
            horizons=horizons,
        )
        save_split_arrays(path, arrays, horizons)
    train = load_split_arrays(cache / "train.npz")
    latent_scale = train["history"][:, -1].std(axis=0)
    latent_scale = np.where(latent_scale < 1e-8, 1.0, latent_scale)
    np.savez_compressed(cache / "train_latent_scale.npz", std=latent_scale.astype(np.float32))
    write_json(
        cache / "metadata.json",
        {
            "session_id": session,
            "seed": seed,
            "train_horizons": list(TRAIN_HORIZONS),
            "test_horizons": list(EVAL_HORIZONS),
            "history_definition": "encoder latent positions [t-3,t-2,t-1,t] within the same causal teacher window",
            "training_sample_step": int(config["f_structural"]["training_sample_step"]),
            "test_sample_step": 1,
            "test_used_for_fitting": False,
        },
    )
    return cache


def _copy_f0_field(candidate: torch.nn.Module, f0: torch.nn.Module) -> None:
    if f0.dynamics is None:
        raise ValueError("F0 model lacks dynamics.")
    destination = candidate.mean.field if isinstance(candidate, GaussianTransition) else candidate.field
    destination.load_state_dict(f0.dynamics.field.state_dict())


def _build_model(name: str, f0: torch.nn.Module, config: Mapping[str, Any]) -> torch.nn.Module:
    if name.startswith("T1_direct"):
        step_ms = int(name.replace("T1_direct", ""))
        model = FirstOrderResidualMLP(16, 32, dt_s=step_ms / 1000.0)
        _copy_f0_field(model, f0)
        return model
    if name == "T2_shared_multiscale":
        return ConditionalTimescaleMLP(
            16, 32, allowed_steps=config["f_structural"]["shared_timescale_steps"]
        )
    if name == "M2_second_order":
        return SecondOrderResidualMLP(16, 24)
    if name == "M3_history4":
        return ShortHistoryResidualMLP(16, 4, 14)
    if name == "S1_global_diag":
        model = GaussianTransition(16, 32, state_dependent=False)
        _copy_f0_field(model, f0)
        return model
    if name == "S2_state_diag":
        model = GaussianTransition(16, 32, state_dependent=True, sigma_hidden_dim=8)
        _copy_f0_field(model, f0)
        return model
    if name == "D1_global_linear":
        return GlobalLinearDynamics(16)
    if name.startswith("D2_lowrank_r"):
        return LowRankResidualLinearDynamics(16, int(name.rsplit("r", 1)[1]))
    if name == "D3_stable_rotation_dissipation":
        return StableRotationDissipationDynamics(16, 4)
    if name == "D4_linear_small_residual":
        return LinearCoreSmallResidualDynamics(16, 8)
    raise ValueError(f"Unknown structural candidate: {name}")


def _initialize_variance(
    model: GaussianTransition,
    f0: torch.nn.Module,
    train: Mapping[str, np.ndarray],
    device: torch.device,
) -> None:
    current = torch.from_numpy(train["history"][:, -1]).to(device)
    target = train["teacher"][:, train["horizons"].tolist().index(1)]
    values = []
    with torch.no_grad():
        for start in range(0, len(current), 2048):
            values.append(f0.dynamics(current[start : start + 2048]).cpu().numpy())
    residual = target - np.concatenate(values)
    log_variance = np.log(np.maximum(np.var(residual, axis=0), 1e-6))
    with torch.no_grad():
        if model.state_dependent:
            last = [module for module in model.log_variance_head.modules() if isinstance(module, torch.nn.Linear)][-1]
            last.weight.zero_()
            last.bias.copy_(torch.as_tensor(log_variance, dtype=last.bias.dtype, device=last.bias.device))
        else:
            model.log_variance.copy_(
                torch.as_tensor(log_variance, dtype=model.log_variance.dtype, device=model.log_variance.device)
            )


def _reference(
    config: Mapping[str, Any], root: Path, row: Mapping[str, Any], seed: int, device: torch.device, force: bool
) -> None:
    session = str(row["session_id"])
    output = root / "raw/reference" / session / f"seed{seed}"
    if (output / "complete.json").exists() and not force:
        print(f"stage=reference session={session} seed={seed} skip=true", flush=True)
        return
    local, aligned, _, lag = _prepare(config, root, session)
    f0, checkpoint = _load_f0(local, root, session, seed, device)
    cache = _cache_arrays(local, root, session, seed, f0, aligned, device, force=force)
    train = load_split_arrays(cache / "train.npz")
    validation = load_split_arrays(cache / "validation.npz")
    test = load_split_arrays(cache / "test.npz")
    with np.load(cache / "train_latent_scale.npz") as value:
        scale = value["std"]
    result = {
        "stage": "F0",
        "model_name": "F0_deterministic_F4",
        "session_id": session,
        "stratum": row["stratum"],
        "abs_days": int(row["abs_days"]),
        "seed": seed,
        "single_seed_exploratory": not bool(row["confirmatory_multiseed"]),
        "multi_seed_confirmatory": bool(row["confirmatory_multiseed"]),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "parameter_count_dynamics": sum(p.numel() for p in f0.dynamics.parameters()),
        "behavior_lag_ms": lag,
        "selection_split": "validation",
        "validation": evaluate_f0_dynamics(
            f0.dynamics, f0.velocity_decoder, validation, scale, device, batch_size=1024
        ),
        "test": evaluate_f0_dynamics(
            f0.dynamics, f0.velocity_decoder, test, scale, device, batch_size=1024
        ),
        "protocol": "within-session jointly-trained deterministic M6 reference",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "result.json", result)
    write_json(output / "complete.json", {"complete": True, "result": str((output / "result.json").resolve())})
    print(f"stage=reference session={session} seed={seed} complete=true", flush=True)


def _residual(
    config: Mapping[str, Any], root: Path, row: Mapping[str, Any], seed: int, device: torch.device, force: bool
) -> None:
    session = str(row["session_id"])
    output = root / "raw/residual" / session / f"seed{seed}"
    if (output / "complete.json").exists() and not force:
        print(f"stage=residual session={session} seed={seed} skip=true", flush=True)
        return
    local, aligned, _, _ = _prepare(config, root, session)
    f0, checkpoint = _load_f0(local, root, session, seed, device)
    cache = _cache_arrays(local, root, session, seed, f0, aligned, device, force=False)
    train = load_split_arrays(cache / "train.npz")
    test = load_split_arrays(cache / "test.npz")
    current = test["history"][:, -1]
    predictions = []
    horizons = test["horizons"].tolist()
    selected = torch.as_tensor(
        [int(value) - 1 for value in horizons], dtype=torch.long, device=device
    )
    with torch.no_grad():
        for start in range(0, len(current), 2048):
            value = torch.from_numpy(current[start : start + 2048]).to(device)
            rollout = rollout_dynamics(f0.dynamics, value, max(horizons))
            predictions.append(rollout.index_select(1, selected).cpu().numpy())
    prediction = np.concatenate(predictions)
    train_horizons = train["horizons"].tolist()
    train_predictions = []
    train_selected = torch.as_tensor(
        [int(value) - 1 for value in train_horizons], dtype=torch.long, device=device
    )
    with torch.no_grad():
        for start in range(0, len(train["history"]), 2048):
            value = torch.from_numpy(train["history"][start : start + 2048, -1]).to(device)
            rollout = rollout_dynamics(f0.dynamics, value, max(train_horizons))
            train_predictions.append(rollout.index_select(1, train_selected).cpu().numpy())
    train_prediction = np.concatenate(train_predictions)
    horizon_rows = []
    all_details = {}
    for index, horizon in enumerate(horizons):
        summary, details = residual_statistics(
            current,
            prediction[:, index],
            test["teacher"][:, index],
            train["history"][:, -1],
            test["current_speed_mm_s"],
            config["f_structural"]["residual_acf_lags"],
        )
        if horizon in train_horizons:
            train_index = train_horizons.index(horizon)
            train_residual = train["teacher"][:, train_index] - train_prediction[:, train_index]
            test_residual = test["teacher"][:, index] - prediction[:, index]
            variance = np.maximum(np.var(train_residual, axis=0), 1e-8)
            summary["posthoc_train_residual_diag_gaussian_nll"] = float(
                np.mean(0.5 * (np.log(2 * np.pi * variance) + np.square(test_residual) / variance))
            )
            for level in config["f_structural"]["coverage_levels"]:
                quantile = float(norm.ppf((1.0 + float(level)) / 2.0))
                summary[f"posthoc_train_residual_diag_coverage_{int(float(level) * 100)}"] = float(
                    np.mean(np.abs(test_residual) <= quantile * np.sqrt(variance))
                )
        else:
            summary["posthoc_train_residual_diag_gaussian_nll"] = float("nan")
        horizon_rows.append(
            {"horizon_steps": int(horizon), "horizon_ms": 4 * int(horizon), **summary}
        )
        all_details.update({f"h{int(horizon)}_{key}": value for key, value in details.items()})
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "residual_details.npz", **all_details)
    write_json(
        output / "result.json",
        {
            "stage": "residual",
            "session_id": session,
            "stratum": row["stratum"],
            "abs_days": int(row["abs_days"]),
            "seed": seed,
            "checkpoint_sha256": _sha256(checkpoint),
            "behavior_used_for_offline_state_dependence_only": True,
            "horizons": horizon_rows,
            "one_step_summary": next(row for row in horizon_rows if row["horizon_steps"] == 1),
        },
    )
    write_json(output / "complete.json", {"complete": True})
    print(f"stage=residual session={session} seed={seed} complete=true", flush=True)


def _candidate(
    stage: str,
    name: str,
    config: Mapping[str, Any],
    root: Path,
    row: Mapping[str, Any],
    seed: int,
    device: torch.device,
    force: bool,
) -> None:
    session = str(row["session_id"])
    output = root / "raw" / stage / name / session / f"seed{seed}"
    checkpoint_dir = root / "checkpoints" / stage / name / session / f"seed{seed}"
    if (output / "complete.json").exists() and not force:
        print(f"stage={stage} model={name} session={session} seed={seed} skip=true", flush=True)
        return
    local, aligned, _, lag = _prepare(config, root, session)
    f0, f0_checkpoint = _load_f0(local, root, session, seed, device)
    cache = _cache_arrays(local, root, session, seed, f0, aligned, device, force=False)
    train = load_split_arrays(cache / "train.npz")
    validation = load_split_arrays(cache / "validation.npz")
    test = load_split_arrays(cache / "test.npz")
    with np.load(cache / "train_latent_scale.npz") as value:
        scale = value["std"]
    set_seed(seed, bool(config["training"].get("deterministic", True)))
    model = _build_model(name, f0, config).to(device)
    if isinstance(model, GaussianTransition):
        _initialize_variance(model, f0, train, device)
    history = fit_candidate(
        model,
        name,
        f0.velocity_decoder,
        train,
        validation,
        config,
        device,
        checkpoint_dir,
        seed=seed,
    )
    validation_metrics = evaluate_candidate(
        model, name, f0.velocity_decoder, validation, scale, device, batch_size=1024
    )
    test_metrics = evaluate_candidate(
        model, name, f0.velocity_decoder, test, scale, device, batch_size=1024
    )
    stochastic = (
        stochastic_calibration(model, test, device, config)
        if isinstance(model, GaussianTransition)
        else []
    )
    checkpoint = checkpoint_dir / "best_checkpoint.pt"
    result = {
        "stage": stage,
        "model_name": name,
        "session_id": session,
        "stratum": row["stratum"],
        "abs_days": int(row["abs_days"]),
        "seed": seed,
        "single_seed_exploratory": not bool(row["confirmatory_multiseed"]),
        "multi_seed_confirmatory": bool(row["confirmatory_multiseed"]),
        "dynamics_parameter_count": parameter_count(model),
        "f0_dynamics_parameter_count": sum(p.numel() for p in f0.dynamics.parameters()),
        "f0_checkpoint_sha256": _sha256(f0_checkpoint),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "behavior_lag_ms": lag,
        "encoder_decoder_frozen_from_session_F0": True,
        "test_used_for_selection": False,
        "selection_split": "validation",
        "best_validation_objective": min(row["validation_objective"] for row in history),
        "validation": validation_metrics,
        "test": test_metrics,
        "stochastic_calibration": stochastic,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "result.json", result)
    write_json(output / "complete.json", {"complete": True, "result": str((output / "result.json").resolve())})
    print(f"stage={stage} model={name} session={session} seed={seed} complete=true", flush=True)


def main() -> None:
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard selection.")
    config, _ = load_config(args.config)
    root = absolute_path(config["outputs"]["f_structural_root"])
    jobs = _jobs(root, args.job_scope, args.session)
    jobs = [job for index, job in enumerate(jobs) if index % args.num_shards == args.shard_index]
    device = resolve_device(args.device)
    models = [] if args.stage in {"extract", "reference", "residual"} else STAGE_MODELS[args.stage]
    if args.model:
        requested = set(args.model)
        models = [value for value in models if value in requested]
        if len(models) != len(requested):
            missing = requested.difference(models)
            raise ValueError(f"Models not in stage {args.stage}: {sorted(missing)}")
    for row, seed in jobs:
        if args.stage in {"extract", "reference"}:
            _reference(config, root, row, seed, device, args.force)
        elif args.stage == "residual":
            _residual(config, root, row, seed, device, args.force)
        else:
            for name in models:
                _candidate(args.stage, name, config, root, row, seed, device, args.force)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
