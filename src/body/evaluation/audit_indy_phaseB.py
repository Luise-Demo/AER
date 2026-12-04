"""Strict completeness and leakage-boundary audit for Indy Phase B."""

from __future__ import annotations

import argparse
import csv

from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json  # noqa: E402


REQUIRED_TABLES = (
    "indy_session_manifest.csv",
    "common_m1_registry.json",
    "source_checkpoint_compatibility.json",
    "smoke_selection.json",
    "smoke_verification.json",
    "source_reference_metrics.json",
    "zero_shot_current_long.csv",
    "zero_shot_future_long.csv",
    "teacher_latent_oracle.csv",
    "m6_f_gain_by_session.csv",
    "input_drift_by_session.csv",
    "latent_drift_by_session.csv",
    "conditioned_latent_drift_by_session.csv",
    "dynamics_drift_by_session.csv",
    "target_norm_control.csv",
    "target_lag_oracle.csv",
    "target_decoder_oracle.csv",
    "target_f_oracle.csv",
    "linear_operator_drift.csv",
    "phaseB_session_level_summary.csv",
    "phaseB_statistics.json",
    "resolved_config.yaml",
    "run_provenance.json",
    "canonical_bundles/manifest.json",
)

REQUIRED_FIGURES = tuple(
    f"B{index}_{suffix}.png"
    for index, suffix in enumerate(
        (
            "current_R2_vs_day",
            "future_R2_128_vs_day",
            "future_R2_256_vs_day",
            "pure_F_gain_vs_day",
            "teacher_gap_vs_day",
            "input_drift_vs_day",
            "latent_drift_vs_day",
            "conditioned_latent_drift_vs_day",
            "F_NRMSE_vs_day",
            "linear_operator_drift_vs_day",
            "target_norm_recovery",
            "decoder_oracle_recovery",
            "F_oracle_recovery",
            "performance_vs_drift_correlations",
        ),
        start=1,
    )
)

SUMMARY_COLUMNS = {
    "session_id", "date", "signed_days", "abs_days", "usable",
    "GRU_current_R2", "M3_current_R2", "M6_current_R2",
    "GRU_MH_R2_128", "GRU_MH_R2_256",
    "M6_identity_R2_128", "M6_identity_R2_256",
    "M6_F_R2_128", "M6_F_R2_256", "teacher_R2_128", "teacher_R2_256",
    "PureFGain_128", "PureFGain_256", "FGainRetention_128", "FGainRetention_256",
    "TeacherGap_128", "TeacherGap_256", "F_NRMSE_128", "F_NRMSE_256",
    "latent_F_gain_128", "latent_F_gain_256", "input_mean_drift",
    "input_scale_drift", "input_cov_drift", "M3_latent_mean_drift",
    "M3_latent_cov_drift", "M6_latent_mean_drift", "M6_latent_cov_drift",
    "M6_conditioned_drift", "transition_cosine", "transition_step_ratio",
    "linear_operator_drift", "target_stat_norm_recovery", "target_optimal_lag",
    "lag_shift", "decoder_oracle_recovery", "F_oracle_R2_128",
    "F_oracle_R2_256", "F_oracle_recovery_128", "F_oracle_recovery_256",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _truth(value: Any) -> bool:
    return value is True or str(value).lower() == "true"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/phaseB_cross_session_drift.yaml")
    parser.add_argument("--output-dir")
    parser.add_argument("--report", default="INDY_PHASEB_CROSS_SESSION_DRIFT_REPORT.md")
    args = parser.parse_args()
    config, _ = load_config(args.config)
    output = absolute_path(args.output_dir) if args.output_dir else absolute_path(config["outputs"]["phaseB_root"])
    errors: list[str] = []
    warnings: list[str] = []
    for name in (*REQUIRED_TABLES, *REQUIRED_FIGURES):
        path = output / name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing_or_empty:{name}")
    report = absolute_path(args.report)
    if not report.is_file() or report.stat().st_size == 0:
        errors.append(f"missing_or_empty_report:{report}")
    if errors:
        summary = {"passed": False, "errors": errors, "warnings": warnings}
        write_json(output / "phaseB_requirement_audit.json", summary)
        raise RuntimeError(summary)

    manifest = _read_csv(output / "indy_session_manifest.csv")
    usable = [row for row in manifest if _truth(row["usable"])]
    source = str(config["cross_session"]["source_session"])
    if len(usable) != 37:
        warnings.append(f"usable_session_count={len(usable)} (design expected 37 if all pass QC)")
    for row in usable:
        session = row["session_id"]
        marker_path = output / "sessions" / session / "complete.json"
        result_path = output / "sessions" / session / "result.json"
        if not marker_path.is_file() or not result_path.is_file():
            errors.append(f"missing_session_result:{session}")
            continue
        marker, result = _read_json(marker_path), _read_json(result_path)
        if not marker.get("complete") or int(marker.get("seed_count", -1)) != 3:
            errors.append(f"bad_completion_marker:{session}")
        if result.get("formal_zero_shot_uses_target_fit") is not False:
            errors.append(f"formal_target_fit_leakage:{session}")
        if not result.get("session_data_fingerprint"):
            errors.append(f"missing_data_fingerprint:{session}")
        if int(result.get("common_M1_channels", -1)) != 96:
            errors.append(f"common_registry_width:{session}")
        if float(result.get("source_behavior_lag_ms", np.nan)) != 50.0:
            errors.append(f"source_lag_contract:{session}")
        if not result.get("oracle_results_analysis_only"):
            errors.append(f"oracle_not_labeled:{session}")
        if len(result.get("seed_results", [])) != 3:
            errors.append(f"seed_count:{session}")
            continue
        for seed in result["seed_results"]:
            formal = seed["formal_zero_shot"]
            if set(seed.get("checkpoint_sha256", {})) != {"gru_current", "gru_future", "m3", "m6"}:
                errors.append(f"checkpoint_hashes:{session}:seed{seed['seed']}")
            if formal.get("analysis_only") or not formal.get("source_model_parameters_frozen") or not formal.get("source_normalization_frozen"):
                errors.append(f"formal_freeze_contract:{session}:seed{seed['seed']}")
            if set(formal["current"]) != {"GRU-current", "M3", "M6"}:
                errors.append(f"current_model_names:{session}:seed{seed['seed']}")
            required_future = {"gru_future_mh", "m6_identity", "m6_learned_f", "m6_teacher_latent"}
            if not required_future.issubset(formal["future"]):
                errors.append(f"future_model_names:{session}:seed{seed['seed']}")
            values = [metric["mean_r2"] for metric in formal["current"].values()]
            if not np.isfinite(values).all():
                errors.append(f"nonfinite_formal_current:{session}:seed{seed['seed']}")
            for key in ("target_stat_normalization_control", "target_lag_oracle_test", "target_decoder_oracle", "target_f_oracle", "linear_transition_diagnostic"):
                if not seed[key].get("analysis_only"):
                    errors.append(f"oracle_flag:{session}:seed{seed['seed']}:{key}")

    formal_current = _read_csv(output / "zero_shot_current_long.csv")
    formal_future = _read_csv(output / "zero_shot_future_long.csv")
    teacher = _read_csv(output / "teacher_latent_oracle.csv")
    if any(_truth(row.get("analysis_only")) for row in (*formal_current, *formal_future)):
        errors.append("formal_long_table_contains_analysis_only_rows")
    if any(row.get("model") == "M6 teacher-latent" for row in formal_future):
        errors.append("teacher_mixed_into_formal_future_table")
    if not teacher or not all(_truth(row.get("analysis_only")) for row in teacher):
        errors.append("teacher_oracle_flag")
    for name in ("target_norm_control.csv", "target_lag_oracle.csv", "target_decoder_oracle.csv", "target_f_oracle.csv", "linear_operator_drift.csv"):
        if not all(_truth(row.get("analysis_only")) for row in _read_csv(output / name)):
            errors.append(f"analysis_only_flag:{name}")

    session_summary = _read_csv(output / "phaseB_session_level_summary.csv")
    columns = set(session_summary[0]) if session_summary else set()
    if len(session_summary) != len(manifest):
        errors.append("session_summary_row_count")
    if missing := sorted(SUMMARY_COLUMNS - columns):
        errors.append(f"session_summary_columns:{missing}")
    statistics = _read_json(output / "phaseB_statistics.json")
    if statistics.get("statistical_unit") != "session after averaging three source seeds":
        errors.append("statistical_unit_not_session")
    compatibility = _read_json(output / "source_checkpoint_compatibility.json")
    if not compatibility.get("registry_exactly_matches_source_checkpoint_order"):
        errors.append("source_registry_incompatible")
    if not (output / "smoke_verification.json").is_file() or not _read_json(output / "smoke_verification.json").get("passed"):
        errors.append("smoke_not_verified")
    bundle_manifest = _read_json(output / "canonical_bundles" / "manifest.json")
    if len(bundle_manifest.get("bundles", [])) != 6:
        errors.append("canonical_bundle_count")
    for model in ("M3", "M6"):
        for seed in range(3):
            validation = output / "canonical_bundles" / model / f"seed{seed}" / "validation.json"
            if not validation.is_file() or not _read_json(validation).get("ok"):
                errors.append(f"canonical_bundle_validation:{model}:seed{seed}")
    audit = {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "sessions_found": len(manifest),
        "usable_sessions": len(usable),
        "source_session": source,
        "formal_training_scope": "source only",
        "statistical_unit": "session after seed averaging",
        "negative_R2_allowed": True,
    }
    write_json(output / "phaseB_requirement_audit.json", audit)
    if errors:
        raise RuntimeError(audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
