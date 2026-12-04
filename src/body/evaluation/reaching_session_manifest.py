"""Build and validate the Indy reaching-session manifest."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime

from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import (
    _matlab_string,
    absolute_path,
    channel_region,
    load_config,
    write_json,
)


SESSION_PATTERN = re.compile(r"^(?P<monkey>[A-Za-z]+)_(?P<date>\d{8})_(?P<run>\d+)$")


def parse_session_identity(session_id: str) -> tuple[str, date]:
    match = SESSION_PATTERN.fullmatch(str(session_id))
    if match is None:
        raise ValueError(f"Session filename does not match monkey_YYYYMMDD_run: {session_id}")
    parsed = datetime.strptime(match.group("date"), "%Y%m%d").date()
    return match.group("monkey").lower(), parsed


def _channel_names(handle: h5py.File) -> tuple[str, ...]:
    references = np.asarray(handle["chan_names"]).reshape(-1)
    return tuple(_matlab_string(handle, reference) for reference in references)


def inspect_session_file(
    path: Path,
    *,
    source_date: date,
    qc: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Read lightweight metadata and behavior QC without binning spikes."""

    reasons: list[str] = []
    try:
        monkey, session_date = parse_session_identity(path.stem)
    except ValueError as error:
        monkey, session_date = "unknown", source_date
        reasons.append(str(error))
    required = {"chan_names", "finger_pos", "spikes", "t"}
    behavior_available = False
    duration_s = float("nan")
    position_std = float("nan")
    velocity_std = float("nan")
    movement_speed_std = float("nan")
    behavior_samples = 0
    spike_events = 0
    spike_events_finite = True
    names: tuple[str, ...] = ()
    with h5py.File(path, "r") as handle:
        missing = sorted(required.difference(handle.keys()))
        if missing:
            reasons.append(f"missing_variables={','.join(missing)}")
        if "chan_names" in handle:
            names = _channel_names(handle)
            if len(set(names)) != len(names):
                reasons.append("duplicate_channel_names")
            try:
                _ = [channel_region(name) for name in names]
            except ValueError as error:
                reasons.append(str(error))
        if "spikes" in handle and names:
            references = np.asarray(handle["spikes"])
            if references.ndim != 2 or references.shape[1] != len(names):
                reasons.append(f"spike_channel_shape={references.shape}")
            else:
                for reference in references.reshape(-1):
                    values = np.asarray(handle[reference], dtype=np.float64).reshape(-1)
                    spike_events += int(values.size)
                    if values.size and not np.isfinite(values).all():
                        spike_events_finite = False
                if not spike_events_finite:
                    reasons.append("non_finite_spike_events")
        if "t" in handle and "finger_pos" in handle:
            timestamps = np.asarray(handle["t"], dtype=np.float64).reshape(-1)
            finger = np.asarray(handle["finger_pos"], dtype=np.float64).T
            if len(timestamps) < 3 or finger.ndim != 2 or finger.shape[1] < 3:
                reasons.append("invalid_behavior_shape")
            elif len(timestamps) != len(finger):
                reasons.append("behavior_length_mismatch")
            elif not np.isfinite(timestamps).all() or not np.isfinite(finger).all():
                reasons.append("non_finite_behavior")
            elif not np.all(np.diff(timestamps) > 0):
                reasons.append("non_monotonic_timestamps")
            else:
                behavior_available = True
                behavior_samples = int(len(timestamps))
                position = -10.0 * finger[:, 1:3]
                velocity = np.gradient(position, timestamps, axis=0, edge_order=2)
                speed = np.linalg.norm(velocity, axis=1)
                duration_s = float(timestamps[-1] - timestamps[0])
                position_std = float(np.mean(np.std(position, axis=0)))
                velocity_std = float(np.mean(np.std(velocity, axis=0)))
                movement_speed_std = float(np.std(speed))
                if duration_s < float(qc["minimum_duration_s"]):
                    reasons.append(f"duration_below_{qc['minimum_duration_s']}")
                if position_std < float(qc["minimum_position_std_mm"]):
                    reasons.append("insufficient_movement_variance")
                if velocity_std < float(qc["minimum_velocity_std_mm_s"]):
                    reasons.append("insufficient_velocity_variance")
    valid_region_by_name: dict[str, str] = {}
    for name in names:
        try:
            valid_region_by_name[name] = channel_region(name)
        except ValueError:
            continue
    regions = sorted(set(valid_region_by_name.values()))
    m1_names = tuple(name for name in names if valid_region_by_name.get(name) == "M1")
    s1_names = tuple(name for name in names if valid_region_by_name.get(name) == "S1")
    m1_ids = tuple(int(name.rsplit(" ", 1)[-1]) for name in m1_names)
    if spike_events <= 0:
        reasons.append("no_spike_events")
    if not m1_names:
        reasons.append("no_M1_channels")
    record = {
        "session_id": path.stem,
        "date": session_date.isoformat(),
        "date_source": "validated_filename_YYYYMMDD",
        "monkey": monkey,
        "duration_s": duration_s,
        "duration_sec": duration_s,
        "available_region": "+".join(regions),
        "num_M1_channels": len(m1_names),
        "num_S1_channels": len(s1_names),
        "total_channels": len(names),
        "num_total_channels": len(names),
        "M1_channel_names": json.dumps(m1_names),
        "M1_channel_ids": json.dumps(m1_ids),
        "behavior_available": behavior_available,
        "behavior_samples": behavior_samples,
        "behavior_duration": duration_s,
        "movement_speed_std": movement_speed_std,
        "velocity_std": velocity_std,
        "spike_event_count": spike_events,
        "spike_events_finite": spike_events_finite,
        "position_std_mm": position_std,
        "velocity_std_mm_s": velocity_std,
        "elapsed_days_from_source": (session_date - source_date).days,
        "absolute_elapsed_days": abs((session_date - source_date).days),
        "signed_days_from_source": (session_date - source_date).days,
        "abs_days_from_source": abs((session_date - source_date).days),
        "date_consistency_validated": True,
        "date_validation_note": "filename_YYYYMMDD; MAT file has no independent date field",
        "usable": not reasons,
        "exclusion_reason": "; ".join(reasons),
        "source_path": str(path.resolve()),
    }
    return record, m1_names


def write_manifest(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write an empty session manifest.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_manifest(config: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = absolute_path(config["data"]["root"])
    source_session = str(config["cross_session"]["source_session"])
    source_monkey, source_date = parse_session_identity(source_session)
    paths = sorted(root.glob(str(config["cross_session"]["session_glob"])))
    if not paths:
        raise FileNotFoundError(f"No sessions matched in {root}.")
    rows: list[dict[str, Any]] = []
    registries: dict[str, tuple[str, ...]] = {}
    for path in paths:
        row, registry = inspect_session_file(
            path, source_date=source_date, qc=config["quality_control"]
        )
        if row["monkey"] != source_monkey:
            row["usable"] = False
            row["exclusion_reason"] = (
                str(row["exclusion_reason"]) + "; wrong_monkey"
            ).strip("; ")
        rows.append(row)
        registries[path.stem] = registry
    source_registry = registries.get(source_session)
    if source_registry is None:
        raise ValueError(f"Source session is absent from manifest: {source_session}")
    usable_ids = [str(row["session_id"]) for row in rows if bool(row["usable"])]
    common = set(source_registry)
    for session_id in usable_ids:
        common.intersection_update(registries[session_id])
    ordered_common = [name for name in source_registry if name in common]
    registry_rows = {}
    for row in rows:
        session_id = str(row["session_id"])
        registry = registries[session_id]
        missing = [name for name in ordered_common if name not in registry]
        row["common_M1_channels"] = len(ordered_common) - len(missing)
        row["M1_registry_matches_source"] = set(registry) == set(source_registry)
        row["M1_order_matches_source"] = tuple(registry) == tuple(source_registry)
        if bool(row["usable"]) and missing:
            row["usable"] = False
            row["exclusion_reason"] = (
                str(row["exclusion_reason"]) + f"; missing_common_M1={len(missing)}"
            ).strip("; ")
        registry_rows[session_id] = {
            "channels": list(registry),
            "missing_from_common": missing,
            "matches_source_set": set(registry) == set(source_registry),
            "matches_source_order": tuple(registry) == tuple(source_registry),
        }
    registry_report = {
        "source_session": source_session,
        "source_M1_registry": list(source_registry),
        "common_M1_registry": ordered_common,
        "num_common_M1_channels": len(ordered_common),
        "channel_identity_validated": all(
            all(name in registries[session_id] for name in ordered_common)
            for session_id in usable_ids
        ),
        "channel_order": "source checkpoint order",
        "sessions": registry_rows,
    }
    return rows, registry_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/cross_session_drift.yaml")
    parser.add_argument("--output-dir")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    source = str(config["cross_session"]["source_session"])
    output = (
        absolute_path(args.output_dir)
        if args.output_dir
        else (
            absolute_path(config["outputs"]["phaseB_root"])
            if "phaseB_root" in config["outputs"]
            else absolute_path(config["outputs"]["drift_root"]) / f"source_{source}"
        )
    )
    rows, registry = build_manifest(config)
    manifest_path = output / "indy_session_manifest.csv"
    write_manifest(manifest_path, rows)
    write_json(output / "common_m1_registry.json", registry)
    # Compatibility alias for the earlier Phase-B prototype.
    write_json(output / "indy_common_m1_registry.json", registry)
    summary = {
        "num_sessions": len(rows),
        "num_usable": sum(bool(row["usable"]) for row in rows),
        "num_excluded": sum(not bool(row["usable"]) for row in rows),
        "num_common_M1_channels": registry["num_common_M1_channels"],
    }
    write_json(output / "manifest_summary.json", summary)
    print(f"config={config_path}")
    print(f"manifest={manifest_path}")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
