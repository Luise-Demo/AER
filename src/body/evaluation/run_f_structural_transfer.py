"""Frozen-source cross-session transfer for the Pre-Phase-C F candidates."""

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
from src.body.evaluation.f_structural_pipeline import (  # noqa: E402
    EVAL_HORIZONS,
    evaluate_candidate,
    evaluate_f0_dynamics,
    extract_split_arrays,
    load_split_arrays,
    save_split_arrays,
)
from src.body.evaluation.run_f_structural_candidates import (  # noqa: E402
    STAGE_MODELS,
    _build_model,
    _load_f0,
    _panel,
)
from src.body.trainers.reaching import resolve_device  # noqa: E402


ALL_MODELS = ["F0_deterministic_F4", *sum(STAGE_MODELS.values(), [])]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_structural_characterization.yaml")
    parser.add_argument("--model", action="append")
    parser.add_argument("--target", action="append")
    parser.add_argument("--seed", action="append", type=int)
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


def _candidate_stage(name: str) -> str:
    for stage, names in STAGE_MODELS.items():
        if name in names:
            return stage
    raise ValueError(f"Unknown candidate: {name}")


def _load_candidate(
    name: str,
    config: Mapping[str, Any],
    root: Path,
    source: str,
    seed: int,
    f0: torch.nn.Module,
    device: torch.device,
) -> tuple[torch.nn.Module, Path]:
    stage = _candidate_stage(name)
    checkpoint = root / "checkpoints" / stage / name / source / f"seed{seed}/best_checkpoint.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Source candidate is incomplete: {checkpoint}")
    model = _build_model(name, f0, config).to(device)
    state = load_checkpoint(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model, checkpoint


def _source_local(
    config: Mapping[str, Any], root: Path, source: str
) -> tuple[dict[str, Any], Mapping[str, Any], NormalizationStats]:
    contract = _read_json(root / "session_contracts" / f"{source}.json")
    local = copy.deepcopy(config)
    local["data"]["neural_region"] = "M1"
    local["data"]["channel_registry"] = contract["channel_registry"]
    return local, contract, _normalization(contract["normalization"])


def _target_cache(
    config: Mapping[str, Any],
    root: Path,
    source: str,
    target: str,
    seed: int,
    source_model: torch.nn.Module,
    contract: Mapping[str, Any],
    stats: NormalizationStats,
    device: torch.device,
    force: bool,
) -> Path:
    cache = root / "cross_session_cache" / source / f"seed{seed}" / target
    path = cache / "test.npz"
    if path.exists() and not force:
        return path
    splits, metadata = prepare_splits(config, session_override=target, use_cache=True)
    aligned, _ = align_and_normalize(
        splits,
        lag_ms=float(contract["selected_behavior_lag_ms"]),
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        stats=stats,
    )
    arrays = extract_split_arrays(
        source_model,
        aligned["test"],
        config,
        device,
        sample_step=1,
        horizons=EVAL_HORIZONS,
    )
    cache.mkdir(parents=True, exist_ok=True)
    save_split_arrays(path, arrays, EVAL_HORIZONS)
    write_json(
        cache / "metadata.json",
        {
            "source_session": source,
            "target_session": target,
            "source_seed": seed,
            "target_preprocessing_fingerprint": metadata["fingerprint"],
            "normalization_lag_channels_encoder_from_source": True,
            "target_train_or_validation_used": False,
            "target_test_labels_used_for_metrics_only": True,
        },
    )
    return path


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(root: Path) -> None:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / "raw/cross_session").glob("*/*/*/result.json")):
        result = _read_json(path)
        for horizon in result["test"]["horizons"]:
            rows.append(
                {
                    "source_session": result["source_session"],
                    "target_session": result["target_session"],
                    "target_stratum": result["target_stratum"],
                    "target_abs_days": result["target_abs_days"],
                    "source_seed": result["source_seed"],
                    "model_name": result["model_name"],
                    "horizon_steps": horizon["horizon_steps"],
                    "horizon_ms": horizon["horizon_ms"],
                    "latent_nrmse": horizon["latent_nrmse"],
                    "normalized_latent_f_gain": horizon["normalized_latent_f_gain"],
                    "step_ratio": horizon["step_ratio"],
                    "transition_cosine": horizon["cosine_mean"],
                    "behavior_mean_r2": horizon["behavior_mean_r2"],
                    "formal_zero_shot": True,
                }
            )
    if rows:
        _write_csv(root / "cross_session_transfer.csv", rows)


def main() -> None:
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard selection.")
    config, _ = load_config(args.config)
    root = absolute_path(config["outputs"]["f_structural_root"])
    panel = _panel(root / "session_panel.csv")
    source_row = next(row for row in panel if row["source_session"])
    source = str(source_row["session_id"])
    targets = [row for row in panel if not args.target or row["session_id"] in set(args.target)]
    models = list(args.model) if args.model else list(ALL_MODELS)
    unknown = sorted(set(models).difference(ALL_MODELS))
    if unknown:
        raise ValueError(f"Unknown models: {unknown}")
    seeds = list(args.seed) if args.seed else [0, 1, 2]
    jobs = [(seed, target, name) for seed in seeds for target in targets for name in models]
    jobs = [job for index, job in enumerate(jobs) if index % args.num_shards == args.shard_index]
    device = resolve_device(args.device)
    local, contract, stats = _source_local(config, root, source)
    loaded_f0: dict[int, tuple[torch.nn.Module, Path]] = {}
    cached_arrays: dict[tuple[int, str], Mapping[str, np.ndarray]] = {}
    latent_scales: dict[int, np.ndarray] = {}
    candidate_cache: dict[tuple[int, str], tuple[torch.nn.Module, Path]] = {}
    for seed, target_row, name in jobs:
        target = str(target_row["session_id"])
        output = root / "raw/cross_session" / name / target / f"seed{seed}"
        if (output / "complete.json").exists() and not args.force:
            print(f"cross_session model={name} target={target} seed={seed} skip=true", flush=True)
            continue
        if seed not in loaded_f0:
            loaded_f0[seed] = _load_f0(local, root, source, seed, device)
            scale_path = root / "latent_cache" / source / f"seed{seed}/train_latent_scale.npz"
            if not scale_path.exists():
                raise FileNotFoundError(
                    f"Run source reference extraction before structural transfer: {scale_path}"
                )
            with np.load(scale_path) as value:
                latent_scales[seed] = value["std"]
        f0, f0_checkpoint = loaded_f0[seed]
        cache_key = (seed, target)
        if cache_key not in cached_arrays:
            cache_path = _target_cache(
                local, root, source, target, seed, f0, contract, stats, device, args.force
            )
            cached_arrays[cache_key] = load_split_arrays(cache_path)
        arrays = cached_arrays[cache_key]
        if name == "F0_deterministic_F4":
            checkpoint = f0_checkpoint
            metrics = evaluate_f0_dynamics(
                f0.dynamics,
                f0.velocity_decoder,
                arrays,
                latent_scales[seed],
                device,
                batch_size=1024,
            )
        else:
            candidate_key = (seed, name)
            if candidate_key not in candidate_cache:
                candidate_cache[candidate_key] = _load_candidate(
                    name, local, root, source, seed, f0, device
                )
            candidate, checkpoint = candidate_cache[candidate_key]
            metrics = evaluate_candidate(
                candidate,
                name,
                f0.velocity_decoder,
                arrays,
                latent_scales[seed],
                device,
                batch_size=1024,
            )
        output.mkdir(parents=True, exist_ok=True)
        result = {
            "protocol": "frozen-source cross-session structural transfer",
            "source_session": source,
            "target_session": target,
            "target_stratum": target_row["stratum"],
            "target_abs_days": int(target_row["abs_days"]),
            "source_seed": seed,
            "model_name": name,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": _sha256(checkpoint),
            "source_normalization_lag_channels_encoder_decoder_frozen": True,
            "formal_zero_shot_uses_target_fit": False,
            "target_test_used_for_selection": False,
            "test": metrics,
        }
        write_json(output / "result.json", result)
        write_json(output / "complete.json", {"complete": True})
        print(f"cross_session model={name} target={target} seed={seed} complete=true", flush=True)
    _aggregate(root)


if __name__ == "__main__":
    main()
