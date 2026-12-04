"""Independent structural and numerical audit for the F-timescale artifacts."""

from __future__ import annotations

import csv

from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import write_json  # noqa: E402


ROOT = PROJECT_ROOT / "outputs/reaching/f_diagnostics"
SOURCE = "indy_20160411_02"
HORIZONS = [1, 4, 8, 16, 32, 48, 64, 96]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    required = [
        "source_multihorizon_transition.csv",
        "multihorizon_transition_by_seed.csv",
        "representative_session_transition.csv",
        "phaseB_F_context_features.csv",
        "F_context_behavior_correlations.csv",
        "optimal_transition_scale.csv",
        "transition_increment_psd_bands.csv",
        "diagnostic_summary.json",
        "REACHING_F_TIMESCALE_AND_BEHAVIOR_DIAGNOSTIC_REPORT.md",
        *[f"D{index}_{name}.png" for index, name in enumerate(
            [
                "step_ratio_vs_horizon",
                "transition_cosine_vs_horizon",
                "behavior_vs_full_cosine",
                "relative_F_utility_vs_horizon",
                "source_near_medium_far_transition",
                "F_context_vs_behavior_F_gain",
                "transition_increment_psd",
                "optimal_transition_scale",
            ],
            start=1,
        )],
    ]
    for name in required:
        require((ROOT / name).exists(), f"Missing required artifact: {name}")

    paths = sorted((ROOT / "raw").glob("*/*/seed*/result.json"))
    require(len(paths) == 114, f"Expected 114 raw results, found {len(paths)}")
    sessions: set[str] = set()
    source_matches = []
    checkpoints: dict[tuple[str, int], str] = {}
    for path in paths:
        value = _read_json(path)
        metrics = value["metrics"]
        require([row["horizon_steps"] for row in metrics] == HORIZONS, f"Horizon mismatch: {path}")
        require(value["encoder_f_decoder_frozen"] is True, f"Frozen flag missing: {path}")
        require(value["source_normalization_frozen"] is True, f"Normalization flag missing: {path}")
        require(value["f_features_require_target_labels"] is False, f"Label flag invalid: {path}")
        if value["region"] == "M1":
            sessions.add(value["session_id"])
        else:
            require(value["session_id"] == SOURCE, "M1+S1 must be source-only")
        key = (value["region"], int(value["seed"]))
        checkpoints.setdefault(key, value["checkpoint_sha256"])
        require(checkpoints[key] == value["checkpoint_sha256"], f"Checkpoint changed across sessions: {key}")
        for row in metrics:
            numeric = [float(row[name]) for name in (
                "step_ratio", "cosine_mean", "behavior_step_ratio", "behavior_cosine_mean",
                "f_rmse", "identity_rmse", "relative_error_ratio", "normalized_f_gain",
            )]
            require(np.isfinite(numeric).all(), f"Nonfinite metric: {path}")
            require(np.isclose(row["normalized_f_gain"], 1.0 - row["relative_error_ratio"], atol=1e-10), f"Gain identity failed: {path}")
        if value["source_session"]:
            source_matches.append(value["formal_source_index_audit"].get("exact_match"))
            reference_path = Path(value["formal_source_index_audit"]["reference"])
            with np.load(reference_path, allow_pickle=False) as reference:
                expected_ratio = float(
                    reference["learned_step_norm"].mean()
                    / reference["true_step_norm"].mean()
                )
                expected_cosine = float(reference["step_cosine"].mean())
            require(
                np.isclose(metrics[0]["step_ratio"], expected_ratio, atol=1e-7),
                f"One-step StepRatio differs from prior arrays: {path}",
            )
            require(
                np.isclose(metrics[0]["cosine_mean"], expected_cosine, atol=1e-7),
                f"One-step cosine differs from prior arrays: {path}",
            )
            require(len(value["scale_diagnostic"]) == 4, f"Missing scale diagnostic: {path}")
            for row in value["scale_diagnostic"]:
                require(row["selection_split"] == "validation", "Scale not validation-selected")
                require(row["evaluation_split"] == "test", "Scale not test-evaluated")
                require(row["scale_application"] == "z_t + a_h * (F^h(z_t) - z_t)", "Wrong scale formula")
        else:
            require(value["scale_diagnostic"] == [], "Target unexpectedly fit a scale")
    require(len(sessions) == 37, f"Expected 37 M1 sessions, found {len(sessions)}")
    require(all(source_matches) and len(source_matches) == 6, "Source test indices do not all match")

    flat = _read_csv(ROOT / "multihorizon_transition_by_seed.csv")
    features = _read_csv(ROOT / "phaseB_F_context_features.csv")
    require(len(flat) == 114 * 8, "Unexpected by-seed row count")
    require(len(features) == 37 * 3 * 8, "Unexpected Phase-B feature row count")
    existing_gain_rows = _read_csv(
        PROJECT_ROOT / "outputs/reaching/phaseB/m6_f_gain_by_session.csv"
    )
    existing_gain = {
        (row["session_id"], int(row["seed"]), int(row["horizon_steps"])): float(
            row["PureFGain"]
        )
        for row in existing_gain_rows
    }
    for row in features:
        step = int(row["horizon_steps"])
        if step in (32, 64):
            key = (row["session_id"], int(row["seed"]), step)
            require(
                np.isclose(float(row["behavior_pure_f_gain"]), existing_gain[key]),
                f"Behavior PureFGain was not reused exactly: {key}",
            )
    source = _read_csv(ROOT / "source_multihorizon_transition.csv")
    require(len(source) == 2 * 8, "Unexpected source summary row count")

    correlations = _read_csv(ROOT / "F_context_behavior_correlations.csv")
    require(len(correlations) == 2 * 2 * 6, "Unexpected correlation row count")
    require(
        all(
            0.0 <= float(row[key]) <= 1.0
            for row in correlations
            for key in ("spearman_q_bh", "pearson_q_bh")
        ),
        "Invalid BH-adjusted correlation q value",
    )
    require({int(row["n_sessions"]) for row in correlations if row["scope"] == "all_37_sessions_primary"} == {37}, "Primary correlations are not n=37")
    require({int(row["n_sessions"]) for row in correlations if row["scope"] == "target_36_sessions_sensitivity"} == {36}, "Sensitivity correlations are not n=36")

    report = (ROOT / "REACHING_F_TIMESCALE_AND_BEHAVIOR_DIAGNOSTIC_REPORT.md").read_text(encoding="utf-8")
    for index in range(1, 21):
        require(f"{index}. **" in report, f"Direct answer {index} absent")
    require("不是 explained variance" in report, "StepRatio interpretation limit absent")
    require("不是真实神经生理行为子空间" in report, "Decoder-subspace limit absent")
    require("没有训练或修改 M6" in report, "No-training statement absent")

    image_sizes = {}
    for name in required:
        if name.endswith(".png"):
            with Image.open(ROOT / name) as image:
                image.verify()
            with Image.open(ROOT / name) as image:
                require(image.width >= 600 and image.height >= 350, f"Figure too small: {name}")
                image_sizes[name] = [image.width, image.height]

    audit = {
        "complete": True,
        "raw_result_count": len(paths),
        "m1_session_count": len(sessions),
        "source_region_seed_index_matches": len(source_matches),
        "all_source_test_indices_match_prior_attribution": True,
        "by_seed_rows": len(flat),
        "phaseB_feature_rows": len(features),
        "correlation_rows": len(correlations),
        "required_artifacts": required,
        "image_sizes": image_sizes,
        "checks": {
            "frozen_model_flags": True,
            "checkpoint_hash_constant_across_sessions": True,
            "normalized_gain_formula": True,
            "behavior_pure_f_gain_reused_exactly": True,
            "scale_selected_on_validation_evaluated_on_test": True,
            "scale_is_cumulative_displacement_not_recursive": True,
            "twenty_direct_answers_present": True,
            "interpretation_limits_present": True,
        },
    }
    write_json(ROOT / "audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
