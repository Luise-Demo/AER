"""Build the date-only panel and train within-session deterministic M6 references."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib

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
    absolute_path,
    fit_normalization,
    load_config,
    prepare_splits,
    write_json,
)
from src.body.trainers.reaching import resolve_device, select_ridge_lag  # noqa: E402
from src.body.trainers.reaching_dynamics import fit_latent_arm  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_structural_characterization.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--session", action="append")
    parser.add_argument("--seed", action="append", type=int)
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


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    output = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            row["usable"] = str(row["usable"]).lower() == "true"
            row["abs_days"] = int(row["abs_days_from_source"])
            row["signed_days"] = int(row["signed_days_from_source"])
            output.append(row)
    return output


def _evenly_spaced(values: Sequence[Mapping[str, Any]], count: int) -> list[Mapping[str, Any]]:
    if len(values) < count:
        raise ValueError(f"Stratum has {len(values)} usable sessions, needs {count}.")
    indices = np.linspace(0, len(values) - 1, count).round().astype(int)
    if len(set(indices.tolist())) != count:
        raise AssertionError("Date-rank selection generated duplicate indices.")
    return [values[int(index)] for index in indices]


def build_panel(config: Mapping[str, Any], manifest: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    source = str(config["data"]["session"])
    spec = config["f_structural"]
    count = int(spec["panel_sessions_per_stratum"])
    panel: list[dict[str, Any]] = []
    for stratum, bounds in spec["strata_abs_days"].items():
        low, high = [int(value) for value in bounds]
        eligible = [
            row for row in manifest if row["usable"] and low <= int(row["abs_days"]) <= high
        ]
        eligible = sorted(
            eligible,
            key=lambda row: (
                int(row["abs_days"]),
                0 if stratum == "early" and row["session_id"] == source else 1,
                str(row["session_id"]),
            ),
        )
        selected = _evenly_spaced(eligible, count)
        for rank, row in enumerate(selected):
            panel.append(
                {
                    "session_id": row["session_id"],
                    "date": row["date"],
                    "signed_days": int(row["signed_days"]),
                    "abs_days": int(row["abs_days"]),
                    "stratum": stratum,
                    "stratum_date_rank": rank,
                    "source_session": row["session_id"] == source,
                    "selection_used_performance": False,
                    "selection_rule": str(spec["panel_selection"]),
                }
            )
    if len(panel) != 4 * count or len({row["session_id"] for row in panel}) != len(panel):
        raise AssertionError("Panel must contain 12 unique sessions.")
    for row in panel:
        in_stratum = [value for value in panel if value["stratum"] == row["stratum"]]
        row["confirmatory_multiseed"] = row is in_stratum[0] or row is in_stratum[-1]
        row["training_seeds"] = "0,1,2" if row["confirmatory_multiseed"] else "0"
    return panel


def _write_panel(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _source_registry(config: Mapping[str, Any]) -> list[str]:
    source = str(config["data"]["session"])
    metadata = _read_json(
        absolute_path(config["outputs"]["control_root"])
        / source
        / "M1/dataset_metadata.json"
    )
    return [str(value) for value in metadata["channel_names"]]


def _session_contract(
    config: Mapping[str, Any], session: str, registry: Sequence[str], root: Path
) -> tuple[dict[str, Any], Any, Any]:
    path = root / "session_contracts" / f"{session}.json"
    local = copy.deepcopy(config)
    local["data"]["neural_region"] = "M1"
    local["data"]["channel_registry"] = list(registry)
    splits, metadata = prepare_splits(local, session_override=session, use_cache=True)
    stats = fit_normalization(splits["train"])
    if path.exists():
        contract = _read_json(path)
        if contract["preprocessing_fingerprint"] != metadata["fingerprint"]:
            raise ValueError(f"Session preprocessing changed: {session}")
        lag_ms = float(contract["selected_behavior_lag_ms"])
    else:
        lag_ms, selection = select_ridge_lag(splits, stats, local)
        contract = {
            "session_id": session,
            "preprocessing_fingerprint": metadata["fingerprint"],
            "channel_registry": list(registry),
            "normalization": stats.to_json(),
            "lag_selection_split": "validation",
            "selected_behavior_lag_ms": lag_ms,
            "lag_candidates": selection,
            "test_used_for_selection": False,
        }
        write_json(path, contract)
    return local, splits, stats


def _reuse_formal_source(
    config: Mapping[str, Any], seed: int, output: Path, contract: Mapping[str, Any]
) -> bool:
    source = str(config["data"]["session"])
    formal = (
        absolute_path(config["outputs"]["control_root"])
        / source
        / "M1/latent/m6_nonlinear_future"
        / f"seed{seed}"
    )
    metrics = _read_json(formal / "metrics.json")
    if float(metrics["selected_behavior_lag_ms"]) != float(contract["selected_behavior_lag_ms"]):
        return False
    output.mkdir(parents=True, exist_ok=True)
    for name in ("best_checkpoint.pt", "metrics.json", "training_history.json"):
        if (formal / name).exists():
            shutil.copy2(formal / name, output / name)
    write_json(
        output / "reuse_provenance.json",
        {
            "reused": True,
            "formal_source": str(formal.resolve()),
            "formal_checkpoint_sha256": _sha256(formal / "best_checkpoint.pt"),
            "reason": "exact same session, region, architecture, preprocessing, lag, seeds, and training protocol",
        },
    )
    return True


def main() -> None:
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard selection.")
    config, config_path = load_config(args.config)
    root = absolute_path(config["outputs"]["f_structural_root"])
    root.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest(
        absolute_path(config["outputs"]["phaseB_root"]) / "indy_session_manifest.csv"
    )
    panel = build_panel(config, manifest)
    _write_panel(root / "session_panel.csv", panel)
    _write_panel(root / "F_STRUCTURAL_SESSION_PANEL.csv", panel)
    write_json(root / "resolved_config.json", config)
    registry = _source_registry(config)
    jobs: list[tuple[dict[str, Any], int]] = []
    for row in panel:
        seeds = [0, 1, 2] if row["confirmatory_multiseed"] else [0]
        for seed in seeds:
            jobs.append((row, seed))
    if args.session:
        requested = set(args.session)
        jobs = [job for job in jobs if job[0]["session_id"] in requested]
    if args.seed:
        requested_seeds = set(args.seed)
        jobs = [job for job in jobs if job[1] in requested_seeds]
    jobs = [job for index, job in enumerate(jobs) if index % args.num_shards == args.shard_index]
    device = resolve_device(args.device)
    source = str(config["data"]["session"])
    for row, seed in jobs:
        session = str(row["session_id"])
        output = root / "checkpoints/F0_deterministic" / session / f"seed{seed}"
        marker = output / "complete.json"
        if marker.exists() and not args.force:
            print(f"stage=F0 session={session} seed={seed} skip=true", flush=True)
            continue
        local, splits, stats = _session_contract(config, session, registry, root)
        contract = _read_json(root / "session_contracts" / f"{session}.json")
        reused = session == source and _reuse_formal_source(local, seed, output, contract)
        if not reused:
            fit_latent_arm(
                splits,
                stats,
                local,
                arm="m6_nonlinear_future",
                lag_ms=float(contract["selected_behavior_lag_ms"]),
                seed=seed,
                device=device,
                output_dir=output,
            )
        write_json(
            marker,
            {
                "complete": True,
                "session_id": session,
                "seed": seed,
                "protocol": "within-session chronological 70/15/15",
                "single_seed_exploratory": not bool(row["confirmatory_multiseed"]),
                "multi_seed_confirmatory": bool(row["confirmatory_multiseed"]),
                "checkpoint_sha256": _sha256(output / "best_checkpoint.pt"),
                "reused_existing_formal_source": reused,
                "config": str(config_path),
            },
        )
        print(f"stage=F0 session={session} seed={seed} complete=true reused={reused}", flush=True)


if __name__ == "__main__":
    main()
