"""Completion, leakage, and artifact audit for the Pre-Phase-C F study."""

from __future__ import annotations

import argparse
import csv

from collections import Counter
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json  # noqa: E402


REQUIRED = [
    "session_panel.csv",
    "F_STRUCTURAL_SESSION_PANEL.csv",
    "deterministic_reference.csv",
    "timescale_models.csv",
    "markov_order_models.csv",
    "residual_statistics.csv",
    "stochastic_models.csv",
    "structured_models.csv",
    "F_function_space_svd.csv",
    "F_lowrank_reconstruction.csv",
    "noise_robustness.csv",
    "jacobian_stability.csv",
    "model_adequacy_matrix.csv",
    "phaseC_F_recommendation.json",
    "REACHING_F_STRUCTURAL_STOCHASTIC_CHARACTERIZATION_REPORT.md",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_structural_characterization.yaml")
    return parser.parse_args()


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    config, _ = load_config(args.config)
    root = absolute_path(config["outputs"]["f_structural_root"])
    errors: list[str] = []
    checks: dict[str, Any] = {}

    def require(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    for name in REQUIRED:
        require((root / name).exists(), f"missing required artifact: {name}")
    panel = _csv(root / "session_panel.csv")
    checks["panel_rows"] = len(panel)
    require(len(panel) == 12, f"panel rows={len(panel)}, expected 12")
    strata = Counter(row["stratum"] for row in panel)
    require(strata == {"early": 3, "middle": 3, "late": 3, "far": 3}, f"strata={strata}")
    require(all(row["selection_used_performance"].lower() == "false" for row in panel), "panel used performance selection")
    require(sum(row["source_session"].lower() == "true" for row in panel) == 1, "source marker count is not one")

    expected_counts = {
        "F0 markers": (root / "checkpoints/F0_deterministic", "*/seed*/complete.json", 28),
        "reference results": (root / "raw/reference", "*/seed*/result.json", 28),
        "timescale results": (root / "raw/timescale", "*/*/seed0/result.json", 60),
        "markov results": (root / "raw/markov", "*/*/seed0/result.json", 24),
        "residual results": (root / "raw/residual", "*/seed*/result.json", 28),
        "stochastic results": (root / "raw/stochastic", "*/*/seed0/result.json", 24),
        "structured results": (root / "raw/structured", "*/*/seed0/result.json", 72),
        "function oracles": (root / "function_space", "*/targets/*/complete.json", 111),
        "cross-session results": (root / "raw/cross_session", "*/*/seed0/result.json", 192),
        "robustness results": (root / "raw/robustness", "*/*/seed0/result.json", 60),
        "controlled results": (root / "raw/controlled", "*/seed0/result.json", 12),
    }
    for label, (directory, pattern, expected) in expected_counts.items():
        count = len(list(directory.glob(pattern)))
        checks[label] = count
        require(count == expected, f"{label}={count}, expected {expected}")

    row_counts = {
        "residual_statistics.csv": 140,
        "F_function_space_svd.csv": 111,
        "F_lowrank_reconstruction.csv": 888,
        "cross_session_transfer.csv": 924,
        "noise_robustness.csv": 1200,
        "jacobian_stability.csv": 300,
        "controlled_models.csv": 180,
        # F0/S2/D4 each emit five horizons for three sessions; Direct-F64
        # emits only its four available multiples (64/128/256/384 ms).
        "secondary_m1s1_models.csv": 57,
        "model_adequacy_matrix.csv": 20,
    }
    for name, expected in row_counts.items():
        path = root / name
        require(path.exists(), f"missing audit table: {name}")
        if path.exists():
            count = len(_csv(path))
            checks[f"{name} rows"] = count
            require(count == expected, f"{name} rows={count}, expected {expected}")

    for path in (root / "raw/cross_session").glob("*/*/seed0/result.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        require(value.get("formal_zero_shot_uses_target_fit") is False, f"target fit in zero-shot: {path}")
        require(value.get("target_test_used_for_selection") is False, f"test selection in zero-shot: {path}")
        require(value.get("source_normalization_lag_channels_encoder_decoder_frozen") is True, f"source not fully frozen: {path}")
    for path in (root / "function_space").glob("*/targets/*/result.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        require(value.get("analysis_only") is True, f"oracle not marked analysis-only: {path}")
        require(value.get("target_test_used_for_fitting") is False, f"target test used by oracle: {path}")
    structured = _csv(root / "structured_models.csv")
    selected = [row for row in structured if row["model_name"] == "D2_lowrank_validation_selected"]
    require(selected and all(row["rank_selected_using_test"].lower() == "false" for row in selected), "low-rank selection was not validation-only")
    recommendation = json.loads((root / "phaseC_F_recommendation.json").read_text(encoding="utf-8"))
    forbidden = recommendation["forbidden_scope_confirmation"]
    require(forbidden["adapter_or_phaseC_training_executed"] is False, "Phase C training was executed")
    require(forbidden["OT_hypernetwork_LoRA_test_time_adaptation_executed"] is False, "forbidden method was executed")
    canonical = json.loads(
        (absolute_path(config["outputs"]["phaseB_root"]) / "canonical_bundles/M6/seed0/validation.json").read_text(encoding="utf-8")
    )
    require(canonical.get("ok") is True, "canonical latent bundle validation failed")
    checks["canonical_validation"] = canonical
    report = (root / "REACHING_F_STRUCTURAL_STOCHASTIC_CHARACTERIZATION_REPORT.md")
    if report.exists():
        text = report.read_text(encoding="utf-8")
        require(all(f"{index}." in text for index in range(1, 31)), "report does not contain all 30 numbered answers")
    payload = {"ok": not errors, "errors": errors, "checks": checks}
    write_json(root / "completion_audit.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
