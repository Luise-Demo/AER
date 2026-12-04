"""Small early-session M1+S1 consistency check for selected F conclusions."""

from __future__ import annotations

import argparse
import copy
import csv

from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import (  # noqa: E402
    NormalizationStats,
    absolute_path,
    align_and_normalize,
    fit_normalization,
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
    save_split_arrays,
    stochastic_calibration,
)
from src.body.evaluation.run_f_structural_candidates import (  # noqa: E402
    STAGE_MODELS,
    _build_model,
    _initialize_variance,
)
from src.body.models.f_structural_dynamics import GaussianTransition  # noqa: E402
from src.body.trainers.reaching import resolve_device, select_ridge_lag, set_seed  # noqa: E402
from src.body.trainers.reaching_dynamics import fit_latent_arm  # noqa: E402


AVAILABLE = sum(STAGE_MODELS.values(), [])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_structural_characterization.yaml")
    parser.add_argument("--stage", choices=("f0", "candidate"), required=True)
    parser.add_argument("--model", action="append")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalization(value: Mapping[str, Any]) -> NormalizationStats:
    return NormalizationStats(**{key: np.asarray(item) for key, item in value.items()})


def _early_sessions(primary_root: Path) -> list[dict[str, Any]]:
    with (primary_root / "session_panel.csv").open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["stratum"] == "early"]


def _registry(config: Mapping[str, Any]) -> list[str]:
    source = str(config["data"]["session"])
    metadata = _read_json(
        absolute_path(config["outputs"]["control_root"]) / source / "all/dataset_metadata.json"
    )
    channels = [str(value) for value in metadata["channel_names"]]
    if len(channels) != 192:
        raise ValueError(f"Expected 192 M1+S1 source channels, got {len(channels)}")
    return channels


def _contract(
    config: Mapping[str, Any], secondary: Path, session: str, registry: Sequence[str]
) -> tuple[dict[str, Any], Mapping[str, Any], NormalizationStats, Mapping[str, Any]]:
    path = secondary / "contracts" / f"{session}.json"
    local = copy.deepcopy(config)
    local["data"]["neural_region"] = "all"
    local["data"]["channel_registry"] = list(registry)
    splits, metadata = prepare_splits(local, session_override=session, use_cache=True)
    stats = fit_normalization(splits["train"])
    if path.exists():
        value = _read_json(path)
        if value["preprocessing_fingerprint"] != metadata["fingerprint"]:
            raise ValueError(f"Secondary preprocessing changed: {session}")
    else:
        lag, selection = select_ridge_lag(splits, stats, local)
        value = {
            "session_id": session,
            "region": "M1+S1",
            "channels": 192,
            "channel_registry": list(registry),
            "normalization": stats.to_json(),
            "selected_behavior_lag_ms": lag,
            "lag_selection_split": "validation",
            "lag_candidates": selection,
            "test_used_for_selection": False,
            "preprocessing_fingerprint": metadata["fingerprint"],
        }
        write_json(path, value)
    return local, splits, stats, value


def _fit_f0(
    config: Mapping[str, Any], primary: Path, secondary: Path, row: Mapping[str, Any], registry, device, force
) -> None:
    session = row["session_id"]
    output = secondary / "checkpoints/F0_deterministic" / session / "seed0"
    if (output / "complete.json").exists() and not force:
        print(f"secondary F0 session={session} skip=true", flush=True)
        return
    local, splits, stats, contract = _contract(config, secondary, session, registry)
    source = str(config["data"]["session"])
    reused = False
    if session == source:
        formal = absolute_path(config["outputs"]["control_root"]) / source / "all/latent/m6_nonlinear_future/seed0"
        metrics = _read_json(formal / "metrics.json")
        if float(metrics["selected_behavior_lag_ms"]) == float(contract["selected_behavior_lag_ms"]):
            output.mkdir(parents=True, exist_ok=True)
            for name in ("best_checkpoint.pt", "metrics.json", "training_history.json"):
                shutil.copy2(formal / name, output / name)
            reused = True
    if not reused:
        fit_latent_arm(
            splits,
            stats,
            local,
            arm="m6_nonlinear_future",
            lag_ms=float(contract["selected_behavior_lag_ms"]),
            seed=0,
            device=device,
            output_dir=output,
        )
    write_json(
        output / "complete.json",
        {"complete": True, "session_id": session, "seed": 0, "region": "M1+S1", "reused": reused},
    )
    print(f"secondary F0 session={session} complete=true reused={reused}", flush=True)


def _arrays(local, splits, contract, model, secondary, session, device, force):
    cache = secondary / "latent_cache" / session / "seed0"
    stats = _normalization(contract["normalization"])
    aligned, _ = align_and_normalize(
        splits,
        lag_ms=float(contract["selected_behavior_lag_ms"]),
        stride_ms=float(local["preprocessing"]["stride_ms"]),
        stats=stats,
    )
    definitions = {
        "train": (int(local["f_structural"]["training_sample_step"]), TRAIN_HORIZONS),
        "validation": (int(local["f_structural"]["validation_sample_step"]), TRAIN_HORIZONS),
        "test": (1, EVAL_HORIZONS),
    }
    for split, (step, horizons) in definitions.items():
        path = cache / f"{split}.npz"
        if force or not path.exists():
            save_split_arrays(
                path,
                extract_split_arrays(model, aligned[split], local, device, sample_step=step, horizons=horizons),
                horizons,
            )
    train = load_split_arrays(cache / "train.npz")
    scale = np.maximum(train["history"][:, -1].std(axis=0), 1e-8)
    np.savez_compressed(cache / "train_latent_scale.npz", std=scale)
    return cache, scale


def _candidate(
    config: Mapping[str, Any], secondary: Path, row: Mapping[str, Any], registry, names, device, force
) -> None:
    session = row["session_id"]
    local, splits, _, contract = _contract(config, secondary, session, registry)
    f0_path = secondary / "checkpoints/F0_deterministic" / session / "seed0/best_checkpoint.pt"
    if not f0_path.exists():
        raise FileNotFoundError(f0_path)
    f0, _ = _load_model(f0_path, local, arm="m6_nonlinear_future", input_dim=192, device=device)
    cache, scale = _arrays(local, splits, contract, f0, secondary, session, device, force)
    train, validation, test = [load_split_arrays(cache / f"{value}.npz") for value in ("train", "validation", "test")]
    baseline_dir = secondary / "raw/reference" / session / "seed0"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        baseline_dir / "result.json",
        {
            "stage": "secondary_reference",
            "model_name": "F0_deterministic_F4",
            "session_id": session,
            "stratum": "early",
            "abs_days": int(row["abs_days"]),
            "seed": 0,
            "region": "M1+S1",
            "test": evaluate_f0_dynamics(f0.dynamics, f0.velocity_decoder, test, scale, device, batch_size=1024),
        },
    )
    for name in names:
        output = secondary / "raw/candidate" / name / session / "seed0"
        checkpoint = secondary / "checkpoints/candidate" / name / session / "seed0"
        if (output / "complete.json").exists() and not force:
            print(f"secondary model={name} session={session} skip=true", flush=True)
            continue
        set_seed(0, True)
        model = _build_model(name, f0, local).to(device)
        if isinstance(model, GaussianTransition):
            _initialize_variance(model, f0, train, device)
        history = fit_candidate(model, name, f0.velocity_decoder, train, validation, local, device, checkpoint, seed=0)
        result = {
            "stage": "secondary_candidate",
            "model_name": name,
            "session_id": session,
            "stratum": "early",
            "abs_days": int(row["abs_days"]),
            "seed": 0,
            "region": "M1+S1",
            "best_validation_objective": min(value["validation_objective"] for value in history),
            "test": evaluate_candidate(model, name, f0.velocity_decoder, test, scale, device, batch_size=1024),
            "stochastic_calibration": stochastic_calibration(model, test, device, local) if name.startswith("S") else [],
        }
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "result.json", result)
        write_json(output / "complete.json", {"complete": True})
        print(f"secondary model={name} session={session} complete=true", flush=True)


def _aggregate(secondary: Path) -> None:
    rows = []
    paths = [
        *sorted((secondary / "raw/reference").glob("*/seed0/result.json")),
        *sorted((secondary / "raw/candidate").glob("*/*/seed0/result.json")),
    ]
    for path in paths:
        result = _read_json(path)
        for metric in result["test"]["horizons"]:
            rows.append(
                {
                    "session_id": result["session_id"],
                    "abs_days": result["abs_days"],
                    "region": "M1+S1",
                    "seed": 0,
                    "model_name": result["model_name"],
                    "horizon_steps": metric["horizon_steps"],
                    "horizon_ms": metric["horizon_ms"],
                    "latent_nrmse": metric["latent_nrmse"],
                    "step_ratio": metric["step_ratio"],
                    "transition_cosine": metric["cosine_mean"],
                    "behavior_mean_r2": metric["behavior_mean_r2"],
                    "secondary_scope": "three early sessions only; no middle/late/far M1+S1 coverage",
                }
            )
    if rows:
        fields = list(rows[0])
        with (secondary.parent / "secondary_m1s1_models.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    args = parse_args()
    config, _ = load_config(args.config)
    primary = absolute_path(config["outputs"]["f_structural_root"])
    secondary = primary / "secondary_M1S1"
    secondary.mkdir(parents=True, exist_ok=True)
    sessions = _early_sessions(primary)
    sessions = [row for index, row in enumerate(sessions) if index % args.num_shards == args.shard_index]
    registry = _registry(config)
    device = resolve_device(args.device)
    if args.stage == "f0":
        for row in sessions:
            _fit_f0(config, primary, secondary, row, registry, device, args.force)
    else:
        names = args.model or []
        unknown = sorted(set(names).difference(AVAILABLE))
        if not names or unknown:
            raise ValueError(f"Provide valid selected --model values; invalid={unknown}")
        for row in sessions:
            _candidate(config, secondary, row, registry, names, device, args.force)
    _aggregate(secondary)


if __name__ == "__main__":
    main()
