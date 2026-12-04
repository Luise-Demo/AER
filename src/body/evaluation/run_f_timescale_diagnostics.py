"""Run frozen-M6 latent-transition diagnostics without fitting model parameters."""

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
    align_and_normalize,
    load_config,
    prepare_splits,
    write_json,
)
from src.body.evaluation.evaluate_m6_transition_attribution import _load_model  # noqa: E402
from src.body.evaluation.f_timescale_metrics import (  # noqa: E402
    fit_displacement_scale,
    increment_psd,
    scale_diagnostic,
    transition_metric_rows,
)
from src.body.models.reaching_decoders import rollout_dynamics  # noqa: E402
from src.body.trainers.reaching import resolve_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_timescale_diagnostics.yaml")
    parser.add_argument("--region", choices=("M1", "all"), default="M1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--session", action="append")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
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


def _array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _normalization(value: Mapping[str, Any]) -> NormalizationStats:
    return NormalizationStats(
        **{key: np.asarray(item, dtype=np.float64) for key, item in value.items()}
    )


def _manifest_rows(path: Path) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            row["usable"] = str(row["usable"]).lower() == "true"
            row["abs_days_from_source"] = int(row["abs_days_from_source"])
            row["signed_days_from_source"] = int(row["signed_days_from_source"])
            output.append(row)
    return output


def _pure_f_gain_lookup(path: Path) -> dict[tuple[str, int, int], float]:
    output: dict[tuple[str, int, int], float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            output[(row["session_id"], int(row["seed"]), int(row["horizon_steps"]))] = float(
                row["PureFGain"]
            )
    return output


def _checkpoint_dir(config: Mapping[str, Any], source: str, region: str, seed: int) -> Path:
    return (
        absolute_path(config["outputs"]["control_root"])
        / source
        / region
        / "latent"
        / "m6_nonlinear_future"
        / f"seed{seed}"
    )


def _source_region_contract(
    config: Mapping[str, Any], source: str, region: str
) -> tuple[NormalizationStats, float, int, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    normalization: Mapping[str, Any] | None = None
    lag: float | None = None
    input_dim: int | None = None
    for seed_value in config["training"]["seeds"]:
        seed = int(seed_value)
        directory = _checkpoint_dir(config, source, region, seed)
        checkpoint_path = directory / "best_checkpoint.pt"
        metrics_path = directory / "metrics.json"
        metrics = _read_json(metrics_path)
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint["model_state"]
        projection_key = next(key for key in state if key.endswith("projection.0.weight"))
        current_dim = int(state[projection_key].shape[1])
        current_lag = float(metrics["selected_behavior_lag_ms"])
        if normalization is None:
            normalization = metrics["normalization"]
            lag = current_lag
            input_dim = current_dim
        else:
            if current_lag != lag or current_dim != input_dim:
                raise ValueError(f"Inconsistent {region} source checkpoint contract.")
            for key in normalization:
                if not np.array_equal(
                    np.asarray(normalization[key]), np.asarray(metrics["normalization"][key])
                ):
                    raise ValueError(f"Normalization differs for {region}/seed{seed}.")
        records.append(
            {
                "seed": seed,
                "checkpoint": str(checkpoint_path.resolve()),
                "checkpoint_sha256": _sha256(checkpoint_path),
            }
        )
    assert normalization is not None and lag is not None and input_dim is not None
    return _normalization(normalization), lag, input_dim, records


def _source_registry(config: Mapping[str, Any], source: str) -> list[str]:
    metadata = _read_json(
        absolute_path(config["outputs"]["control_root"])
        / source
        / "M1"
        / "dataset_metadata.json"
    )
    return [str(value) for value in metadata["channel_names"]]


@torch.no_grad()
def _extract_transition_arrays(
    model: torch.nn.Module,
    split: AlignedSplit,
    config: Mapping[str, Any],
    device: torch.device,
    horizon_steps: Sequence[int],
) -> dict[str, np.ndarray]:
    sequence_steps = int(
        round(
            float(config["latent_model"]["sequence_length_ms"])
            / float(config["preprocessing"]["stride_ms"])
        )
    )
    rollout_steps = max(int(value) for value in horizon_steps)
    dataset = CausalWindowDataset(
        split, sequence_steps=sequence_steps, future_steps=rollout_steps, sample_step=1
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["f_diagnostics"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    selected = torch.as_tensor(
        [int(value) - 1 for value in horizon_steps], dtype=torch.long, device=device
    )
    output: dict[str, list[np.ndarray]] = {
        "indices": [],
        "current": [],
        "teacher": [],
        "learned": [],
        "truth_velocity": [],
    }
    if model.dynamics is None:
        raise ValueError("Frozen M6 checkpoint has no dynamics F.")
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        encoded = model.encoder(x)
        current = encoded[:, sequence_steps - 1]
        teacher = encoded[:, sequence_steps : sequence_steps + rollout_steps]
        learned = rollout_dynamics(model.dynamics, current, rollout_steps)
        output["indices"].append(batch["center_index"].numpy())
        output["current"].append(current.cpu().numpy())
        output["teacher"].append(teacher.index_select(1, selected).cpu().numpy())
        output["learned"].append(learned.index_select(1, selected).cpu().numpy())
        output["truth_velocity"].append(
            batch["velocity_mm_s"].numpy()[:, 1:][:, [int(x) - 1 for x in horizon_steps]]
        )
    return {key: np.concatenate(values, axis=0) for key, values in output.items()}


def _audit_existing_indices(region: str, seed: int, indices: np.ndarray) -> dict[str, Any]:
    path = (
        PROJECT_ROOT
        / "outputs/reaching/audit/m6_transition_attribution"
        / region
        / f"seed{seed}"
        / "paired_attribution_arrays.npz"
    )
    if not path.exists():
        return {"available": False, "exact_match": None, "reference": str(path)}
    with np.load(path, allow_pickle=False) as value:
        reference = value["indices"]
    return {
        "available": True,
        "exact_match": bool(np.array_equal(reference, indices)),
        "reference": str(path.resolve()),
        "reference_count": int(len(reference)),
    }


def _run_one(
    *,
    session_row: Mapping[str, Any],
    region: str,
    config: Mapping[str, Any],
    source_stats: NormalizationStats,
    source_lag: float,
    input_dim: int,
    registry: Sequence[str],
    pure_gain: Mapping[tuple[str, int, int], float],
    device: torch.device,
    output_root: Path,
    force: bool,
) -> None:
    session = str(session_row["session_id"])
    source = str(config["cross_session"]["source_session"])
    if region == "all" and session != source:
        raise ValueError("M1+S1 secondary analysis is source-only by design.")
    local_config = copy.deepcopy(config)
    local_config["data"]["neural_region"] = region
    local_config["data"].pop("channel_registry", None)
    if region == "M1":
        local_config["data"]["channel_registry"] = list(registry)
    splits, preprocessing = prepare_splits(
        local_config, session_override=session, use_cache=True
    )
    aligned, _ = align_and_normalize(
        splits,
        lag_ms=source_lag,
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        stats=source_stats,
    )
    if aligned["test"].spikes.shape[1] != input_dim:
        raise ValueError(f"{session}/{region}: checkpoint input dimension mismatch.")
    horizons = [int(value) for value in config["f_diagnostics"]["horizon_steps"]]
    scale_horizons = [int(value) for value in config["f_diagnostics"]["scale_horizon_steps"]]
    epsilon = float(config["f_diagnostics"]["epsilon"])
    for seed_value in config["training"]["seeds"]:
        seed = int(seed_value)
        directory = output_root / "raw" / session / region / f"seed{seed}"
        result_path = directory / "result.json"
        marker_path = directory / "complete.json"
        if result_path.exists() and marker_path.exists() and not force:
            marker = _read_json(marker_path)
            if marker.get("complete") is True:
                print(f"session={session} region={region} seed={seed} skip=true", flush=True)
                continue
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint_path = _checkpoint_dir(config, source, region, seed) / "best_checkpoint.pt"
        model, _ = _load_model(
            checkpoint_path,
            config,
            arm="m6_nonlinear_future",
            input_dim=input_dim,
            device=device,
        )
        test_arrays = _extract_transition_arrays(
            model, aligned["test"], config, device, horizons
        )
        weight = model.velocity_decoder.weight.detach().cpu().numpy()
        bias = model.velocity_decoder.bias.detach().cpu().numpy()
        metrics = transition_metric_rows(
            test_arrays["current"],
            test_arrays["teacher"],
            test_arrays["learned"],
            weight,
            horizons,
            epsilon=epsilon,
        )
        for row in metrics:
            row["horizon_ms"] = int(
                row["horizon_steps"] * float(config["preprocessing"]["stride_ms"])
            )
            value = pure_gain.get((session, seed, int(row["horizon_steps"])))
            row["behavior_pure_f_gain"] = None if value is None else float(value)

        scale_rows: list[dict[str, Any]] = []
        psd_rows: list[dict[str, Any]] = []
        if session == source:
            validation_arrays = _extract_transition_arrays(
                model, aligned["validation"], config, device, scale_horizons
            )
            test_index = {step: horizons.index(step) for step in scale_horizons}
            for validation_index, step in enumerate(scale_horizons):
                scale = fit_displacement_scale(
                    validation_arrays["current"],
                    validation_arrays["teacher"][:, validation_index],
                    validation_arrays["learned"][:, validation_index],
                )
                index = test_index[step]
                evaluated = scale_diagnostic(
                    test_arrays["current"],
                    test_arrays["teacher"][:, index],
                    test_arrays["learned"][:, index],
                    test_arrays["truth_velocity"][:, index],
                    weight,
                    bias,
                    source_stats.velocity_mean,
                    source_stats.velocity_std,
                    scale,
                )
                scale_rows.append(
                    {
                        "horizon_steps": int(step),
                        "horizon_ms": int(step * float(config["preprocessing"]["stride_ms"])),
                        "validation_selected_scale": float(scale),
                        "selection_split": "validation",
                        "evaluation_split": "test",
                        "scale_application": "z_t + a_h * (F^h(z_t) - z_t)",
                        **evaluated,
                    }
                )
            spectra, psd_rows = increment_psd(
                test_arrays["teacher"][:, horizons.index(1)] - test_arrays["current"],
                test_arrays["learned"][:, horizons.index(1)] - test_arrays["current"],
                sampling_rate_hz=float(config["f_diagnostics"]["psd_sampling_rate_hz"]),
                bands_hz=config["f_diagnostics"]["psd_bands_hz"],
            )
            np.savez_compressed(directory / "increment_psd.npz", **spectra)

        index_audit = (
            _audit_existing_indices(region, seed, test_arrays["indices"])
            if session == source
            else {"available": False, "exact_match": None, "reference": None}
        )
        if index_audit["available"] and not index_audit["exact_match"]:
            raise AssertionError(f"Formal test-origin mismatch for {region}/seed{seed}.")
        result = {
            "schema_version": int(config["f_diagnostics"]["schema_version"]),
            "session_id": session,
            "source_session": session == source,
            "region": region,
            "seed": seed,
            "signed_days": int(session_row["signed_days_from_source"]),
            "abs_days": int(session_row["abs_days_from_source"]),
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "source_behavior_lag_ms": float(source_lag),
            "source_normalization_frozen": True,
            "encoder_f_decoder_frozen": True,
            "test_labels_used_only_for_behavior_evaluation": True,
            "f_features_require_target_labels": False,
            "decoder_sensitive_features_use_source_behavior_trained_decoder": True,
            "preprocessing_fingerprint": preprocessing["fingerprint"],
            "test_origin_count": int(len(test_arrays["indices"])),
            "test_origin_first": int(test_arrays["indices"][0]),
            "test_origin_last": int(test_arrays["indices"][-1]),
            "test_origin_sha256": _array_sha256(test_arrays["indices"]),
            "formal_source_index_audit": index_audit,
            "metrics": metrics,
            "scale_diagnostic": scale_rows,
            "psd_bands": psd_rows,
        }
        write_json(result_path, result)
        write_json(
            marker_path,
            {
                "complete": True,
                "result": str(result_path.resolve()),
                "test_origin_count": int(len(test_arrays["indices"])),
            },
        )
        del model, test_arrays
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"session={session} region={region} seed={seed} complete=true",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard selection.")
    config, config_path = load_config(args.config)
    output_root = absolute_path(config["outputs"]["f_diagnostics_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    source = str(config["cross_session"]["source_session"])
    manifest = _manifest_rows(
        absolute_path(config["outputs"]["phaseB_root"]) / "indy_session_manifest.csv"
    )
    usable = [row for row in manifest if row["usable"]]
    if args.region == "all":
        usable = [row for row in usable if row["session_id"] == source]
    if args.session:
        requested = set(args.session)
        usable = [row for row in usable if row["session_id"] in requested]
        missing = requested.difference(row["session_id"] for row in usable)
        if missing:
            raise ValueError(f"Requested sessions unavailable for {args.region}: {sorted(missing)}")
    usable = sorted(usable, key=lambda row: str(row["session_id"]))
    usable = [
        row for index, row in enumerate(usable) if index % args.num_shards == args.shard_index
    ]
    source_stats, source_lag, input_dim, checkpoints = _source_region_contract(
        config, source, args.region
    )
    registry = _source_registry(config, source)
    if args.region == "M1" and len(registry) != input_dim:
        raise ValueError("Source M1 registry does not match checkpoint input dimension.")
    pure_gain = _pure_f_gain_lookup(
        absolute_path(config["outputs"]["phaseB_root"]) / "m6_f_gain_by_session.csv"
    )
    write_json(
        output_root
        / f"run_contract_{args.region}_shard{args.shard_index}-of-{args.num_shards}.json",
        {
            "config": str(config_path),
            "region": args.region,
            "source_session": source,
            "source_behavior_lag_ms": source_lag,
            "input_dim": input_dim,
            "sessions_in_this_invocation": [row["session_id"] for row in usable],
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "checkpoints": checkpoints,
        },
    )
    device = resolve_device(args.device)
    for row in usable:
        _run_one(
            session_row=row,
            region=args.region,
            config=config,
            source_stats=source_stats,
            source_lag=source_lag,
            input_dim=input_dim,
            registry=registry,
            pure_gain=pure_gain,
            device=device,
            output_root=output_root,
            force=args.force,
        )


if __name__ == "__main__":
    main()
