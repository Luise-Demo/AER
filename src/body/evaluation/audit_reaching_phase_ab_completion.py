"""Fail-closed completion audit for the reaching Phase-A/Phase-B experiment."""

from __future__ import annotations

import argparse
import csv

from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/cross_session_drift.yaml")
    parser.add_argument(
        "--output",
        default="outputs/reaching/cross_session_drift/source_indy_20160411_02/phase_ab_completion_audit.json",
    )
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _finite(row: Mapping[str, Any], keys: Sequence[str]) -> bool:
    try:
        return all(np.isfinite(float(row[key])) for key in keys)
    except (KeyError, TypeError, ValueError):
        return False


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    source = str(config["cross_session"]["source_session"])
    control_root = absolute_path(config["outputs"]["control_root"]) / source
    drift_root = absolute_path(config["outputs"]["drift_root"]) / f"source_{source}"
    errors: list[str] = []
    checks: dict[str, Any] = {}

    reproducibility_path = absolute_path(config["outputs"]["control_root"]).parent / "dynamics_controls" / "checkpoint_reproducibility.json"
    if not reproducibility_path.exists():
        # The current configured control root already ends in dynamics_controls.
        reproducibility_path = absolute_path(config["outputs"]["control_root"]) / "checkpoint_reproducibility.json"
    reproducibility = _read_json(reproducibility_path) if reproducibility_path.exists() else {}
    checks["checkpoint_reproducibility"] = bool(
        reproducibility.get("checkpoint_code_reproducible")
    )
    if not checks["checkpoint_reproducibility"]:
        errors.append("checkpoint reproducibility audit missing or failed")

    aggregate_path = control_root / "aggregate_controls.json"
    if not aggregate_path.exists():
        errors.append("Phase-A aggregate_controls.json missing")
        phase_a: dict[str, Any] = {}
    else:
        phase_a = _read_json(aggregate_path)
        expected_regions = {"M1", "S1", "all"}
        expected_steps = [8, 16, 32, 48, 64, 96]
        if set(phase_a.get("regions", {})) != expected_regions:
            errors.append("Phase-A region matrix is incomplete")
        if phase_a.get("required_seeds") != [0, 1, 2]:
            errors.append("Phase-A does not contain exactly seeds 0/1/2")
        if phase_a.get("horizon_steps") != expected_steps:
            errors.append("Phase-A report horizons are not 32/64/128/192/256/384 ms")
        for region in expected_regions.intersection(phase_a.get("regions", {})):
            values = phase_a["regions"][region]
            if len(values.get("selected_local_linear_windows", {})) != 3:
                errors.append(f"{region}: validation-selected local-linear windows incomplete")
            for comparison, by_step in values.get("strict_control_gaps", {}).items():
                if set(map(int, by_step)) != set(expected_steps):
                    errors.append(f"{region}/{comparison}: horizon matrix incomplete")
                for step, detail in by_step.items():
                    if int(detail.get("n", 0)) != 3 or len(detail.get("seed_differences", {})) != 3:
                        errors.append(f"{region}/{comparison}/{step}: paired seeds incomplete")
            expected_eval_steps = {"4", "8", "16", "32", "48", "64", "96"}
            for seed in (0, 1, 2):
                for arm in ("m3_no_dynamics", "m6_nonlinear_future"):
                    path = (
                        control_root
                        / region
                        / "latent"
                        / arm
                        / f"seed{seed}"
                        / "extended_controls_metrics.json"
                    )
                    if not path.exists():
                        errors.append(f"missing Phase-A controls: {path}")
                        continue
                    methods = _read_json(path)["test"]["future_velocity"]
                    if not expected_eval_steps.issubset(methods["identity"]):
                        errors.append(f"{region}/{arm}/seed{seed}: 16–384 ms controls incomplete")
                direct_path = (
                    control_root
                    / region
                    / "direct_future_gru"
                    / f"seed{seed}"
                    / "metrics.json"
                )
                if not direct_path.exists():
                    errors.append(f"missing Phase-A direct-future metrics: {direct_path}")
                elif not expected_eval_steps.issubset(
                    _read_json(direct_path)["test"]["future_velocity"]
                ):
                    errors.append(f"{region}/direct/seed{seed}: 16–384 ms horizons incomplete")
        phase_a_artifacts = [
            PROJECT_ROOT / "REACHING_SINGLE_SESSION_BASELINE_REPORT.md",
            PROJECT_ROOT / "REACHING_DYNAMICS_CONTROL_REPORT.md",
            control_root / "future_r2_vs_horizon.png",
            control_root / "future_r2_vs_horizon_zoom.png",
            control_root / "latent_rollout_rmse_vs_horizon.png",
        ]
        missing = [str(path) for path in phase_a_artifacts if not path.exists()]
        if missing:
            errors.append(f"Phase-A artifacts missing: {missing}")
    checks["phase_a_regions"] = sorted(phase_a.get("regions", {}))
    checks["phase_a_seeds"] = phase_a.get("required_seeds")
    checks["phase_a_horizon_steps"] = phase_a.get("horizon_steps")

    manifest_path = drift_root / "indy_session_manifest.csv"
    registry_path = drift_root / "indy_common_m1_registry.json"
    manifest = _read_csv(manifest_path) if manifest_path.exists() else []
    registry = _read_json(registry_path).get("common_M1_registry", []) if registry_path.exists() else []
    usable = [row["session_id"] for row in manifest if row.get("usable", "").lower() == "true"]
    if len(manifest) != 37 or len(usable) != 37:
        errors.append(f"manifest must contain 37/37 usable sessions, got {len(manifest)}/{len(usable)}")
    if len(registry) != 96 or len(set(registry)) != 96:
        errors.append("common M1 registry must contain 96 unique channels")
    checks["manifest_sessions"] = len(manifest)
    checks["usable_sessions"] = len(usable)
    checks["common_M1_channels"] = len(registry)

    smoke_path = drift_root / "smoke_verification.json"
    smoke = _read_json(smoke_path) if smoke_path.exists() else {}
    checks["smoke_passed"] = bool(smoke.get("passed")) and not smoke.get("errors")
    if not checks["smoke_passed"]:
        errors.append("strengthened smoke verification missing or failed")

    long_path = drift_root / "indy_zero_shot_results_long.csv"
    long_rows = _read_csv(long_path) if long_path.exists() else []
    models = [str(value) for value in config["cross_session"]["models"]]
    seeds = [int(value) for value in config["training"]["seeds"]]
    expected_long = len(usable) * len(models) * len(seeds) * 2 - len(models) * len(seeds)
    if len(long_rows) != expected_long:
        errors.append(f"zero-shot long matrix rows={len(long_rows)}, expected={expected_long}")
    identities: set[tuple[str, str, int, str]] = set()
    latent_rows = 0
    for row in long_rows:
        identity = (
            row.get("target_session", ""),
            row.get("model", ""),
            int(row.get("seed", -1)),
            row.get("normalization_condition", ""),
        )
        if identity in identities:
            errors.append(f"duplicate zero-shot row: {identity}")
        identities.add(identity)
        if row.get("target_session") not in usable:
            errors.append(f"unknown target session: {row.get('target_session')}")
        if row.get("model") not in models or int(row.get("seed", -1)) not in seeds:
            errors.append(f"unexpected model/seed: {identity}")
        if row.get("region") != "M1" or int(row.get("num_channels", -1)) != 96:
            errors.append(f"channel contract failed: {identity}")
        if row.get("source_model_frozen", "").lower() != "true":
            errors.append(f"source model not marked frozen: {identity}")
        if row.get("target_labels_used_for_model_selection", "").lower() != "false":
            errors.append(f"target-label selection flag failed: {identity}")
        if not _finite(row, ("current_mean_R2", "future_R2_128", "future_R2_256")):
            errors.append(f"nonfinite core metric: {identity}")
        condition = row.get("normalization_condition")
        if condition == "source" and row.get("source_normalization_frozen", "").lower() != "true":
            errors.append(f"source normalization flag failed: {identity}")
        if condition == "target_oracle" and row.get("oracle_analysis_only", "").lower() != "true":
            errors.append(f"oracle flag failed: {identity}")
        if row.get("model") != "direct_future_gru":
            latent_rows += 1
            if not _finite(
                row,
                (
                    "latent_mean_drift",
                    "latent_cov_drift",
                    "behavior_conditioned_latent_mean_drift",
                    "dynamics_RMSE_128",
                    "target_oracle_dynamics_RMSE_128",
                    "dynamics_mismatch_128",
                    "dynamics_operator_drift",
                ),
            ):
                errors.append(f"nonfinite latent/dynamics metric: {identity}")
            for artifact_key in ("latent_artifact", "target_oracle_dynamics_artifact"):
                if not Path(row.get(artifact_key, "")).exists():
                    errors.append(f"missing {artifact_key}: {identity}")
    checks["zero_shot_long_rows"] = len(long_rows)
    checks["zero_shot_unique_rows"] = len(identities)
    checks["latent_metric_rows"] = latent_rows

    expected_counts = {
        "indy_zero_shot_results.csv": len(usable) * len(models) * len(seeds),
        "indy_zero_shot_seed_summary.csv": len(usable) * len(models) * 2 - len(models),
        "indy_session_seed_mean_points.csv": len(usable) * len(models),
    }
    for filename, expected in expected_counts.items():
        path = drift_root / filename
        count = len(_read_csv(path)) if path.exists() else 0
        checks[f"rows:{filename}"] = count
        if count != expected:
            errors.append(f"{filename} rows={count}, expected={expected}")

    final_artifacts = [
        PROJECT_ROOT / "INDY_CROSS_SESSION_DYNAMICS_DRIFT_REPORT.md",
        drift_root / "cross_session_analysis.json",
        drift_root / "drift_performance_correlations.csv",
        drift_root / "drift_vs_day_associations.csv",
        drift_root / "canonical_bundle_manifest.json",
        *[drift_root / f"figure_B{index}_{suffix}" for index, suffix in (
            (1, "current_R2_vs_day.png"),
            (2, "future_R2_128_vs_day.png"),
            (3, "future_R2_256_vs_day.png"),
            (4, "latent_drift_vs_day.png"),
            (5, "source_dynamics_error_vs_day.png"),
            (6, "dynamics_mismatch_vs_day.png"),
            (7, "performance_drop_vs_latent_drift.png"),
            (8, "performance_drop_vs_dynamics_mismatch.png"),
            (9, "oracle_normalization_recovery.png"),
        )],
    ]
    missing_final = [str(path) for path in final_artifacts if not path.exists()]
    if missing_final:
        errors.append(f"final Phase-B artifacts missing: {missing_final}")

    canonical_path = drift_root / "canonical_bundle_manifest.json"
    canonical = _read_json(canonical_path) if canonical_path.exists() else []
    if len(canonical) != 6:
        errors.append(f"canonical bundle manifest has {len(canonical)} entries, expected 6")
    for item in canonical:
        if item.get("shape") != [len(usable) * 4, 512, 16]:
            errors.append(f"canonical shape invalid: {item}")
        latent_path = Path(item.get("latents", ""))
        metadata_path = Path(item.get("metadata", ""))
        if not latent_path.exists() or not metadata_path.exists():
            errors.append(f"canonical artifact missing: {item}")
        elif len(_read_csv(metadata_path)) != len(usable) * 4:
            errors.append(f"canonical metadata row count invalid: {metadata_path}")
    checks["canonical_bundles"] = len(canonical)

    result = {
        "passed": not errors,
        "errors": errors,
        "checks": checks,
        "config": str(config_path),
        "source_session": source,
    }
    output_path = absolute_path(args.output)
    write_json(output_path, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
