"""Build the adequacy matrix and machine-readable Phase-C F recommendation."""

from __future__ import annotations

import argparse
import csv

from collections import defaultdict
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json  # noqa: E402


MODEL_STAGE = {
    "F0_deterministic_F4": "deterministic_reference",
    "T1_direct4": "timescale",
    "T1_direct16": "timescale",
    "T1_direct32": "timescale",
    "T1_direct64": "timescale",
    "T2_shared_multiscale": "timescale",
    "M2_second_order": "markov_order",
    "M3_history4": "markov_order",
    "S1_global_diag": "stochastic",
    "S2_state_diag": "stochastic",
    "D1_global_linear": "structured",
    "D2_lowrank_r2": "structured",
    "D2_lowrank_r4": "structured",
    "D2_lowrank_r8": "structured",
    "D2_lowrank_validation_selected": "structured",
    "D3_stable_rotation_dissipation": "structured",
    "D4_linear_small_residual": "structured",
    "C1_causal_hidden_rank2": "controlled_optional",
    "C1_causal_hidden_rank4": "controlled_optional",
    "C1_causal_hidden_rank8": "controlled_optional",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_structural_characterization.yaml")
    return parser.parse_args()


def _csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _session_values(
    rows: Sequence[Mapping[str, str]], model: str, split: str, horizon: int, metric: str
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if (
            row.get("model_name") == model
            and row.get("split") == split
            and int(row["horizon_steps"]) == horizon
            and row.get(metric, "") not in ("", None)
        ):
            grouped[row["session_id"]].append(float(row[metric]))
    return {session: float(np.mean(values)) for session, values in grouped.items()}


def _summary(values: Mapping[str, float]) -> tuple[float, float, float, float]:
    array = np.asarray(list(values.values()), dtype=float)
    if not len(array):
        return (float("nan"),) * 4
    return (
        float(np.mean(array)),
        float(np.median(array)),
        float(np.quantile(array, 0.25)),
        float(np.quantile(array, 0.75)),
    )


def _comparison(
    comparisons: Sequence[Mapping[str, str]], model: str, metric: str, horizon: int
) -> Mapping[str, str] | None:
    return next(
        (
            row
            for row in comparisons
            if row["model_name"] == model
            and row["metric"] == metric
            and int(row["horizon_steps"]) == horizon
        ),
        None,
    )


def _effect_label(row: Mapping[str, str] | None, *, lower_is_better: bool = False) -> str:
    if row is None:
        return "not_applicable"
    low, high = float(row["mean_ci_low"]), float(row["mean_ci_high"])
    if lower_is_better:
        if high < 0:
            return "supported_improvement"
        if low > 0:
            return "supported_worsening"
    else:
        if low > 0:
            return "supported_improvement"
        if high < 0:
            return "supported_worsening"
    return "inconclusive_or_mixed"


def _cross_values(rows: Sequence[Mapping[str, str]], model: str, horizon: int) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if (
            row["model_name"] == model
            and int(row["horizon_steps"]) == horizon
            and int(row["target_abs_days"]) > 0
        ):
            grouped[row["target_session"]].append(float(row["behavior_mean_r2"]))
    return {session: float(np.mean(values)) for session, values in grouped.items()}


def _paired_cross_delta(
    cross: Sequence[Mapping[str, str]], model: str, horizon: int
) -> tuple[float, float]:
    candidate = _cross_values(cross, model, horizon)
    baseline = _cross_values(cross, "F0_deterministic_F4", horizon)
    shared = sorted(set(candidate).intersection(baseline))
    if not shared:
        return float("nan"), float("nan")
    values = np.asarray([candidate[key] - baseline[key] for key in shared])
    return float(np.mean(values)), float(np.mean(values > 0))


def _validation_winner(
    rows: Sequence[Mapping[str, str]], models: Sequence[str], horizons: Sequence[int]
) -> tuple[str, dict[str, float]]:
    scores = {}
    for model in models:
        values = []
        for horizon in horizons:
            values.extend(_session_values(rows, model, "validation", horizon, "behavior_mean_r2").values())
        scores[model] = float(np.mean(values)) if values else float("-inf")
    return max(scores, key=scores.get), scores


def main() -> None:
    args = parse_args()
    config, _ = load_config(args.config)
    root = absolute_path(config["outputs"]["f_structural_root"])
    files = [
        root / "deterministic_reference.csv",
        root / "timescale_models.csv",
        root / "markov_order_models.csv",
        root / "stochastic_models.csv",
        root / "structured_models.csv",
        root / "controlled_models.csv",
    ]
    stage_rows = {path.name: _csv(path) for path in files}
    all_rows = sum(stage_rows.values(), [])
    comparisons = _csv(root / "session_level_comparisons.csv")
    calibration_comparisons = _csv(root / "stochastic_calibration_comparisons.csv")
    cross = _csv(root / "cross_session_transfer.csv")
    parameter_count = {}
    for row in all_rows:
        value = row.get("dynamics_parameter_count") or row.get("parameter_count_dynamics")
        if value not in (None, ""):
            parameter_count.setdefault(row["model_name"], int(float(value)))
    matrix = []
    for model, stage in MODEL_STAGE.items():
        row: dict[str, Any] = {
            "model_name": model,
            "stage": stage,
            "dynamics_parameter_count": parameter_count.get(model, ""),
        }
        for horizon, label in ((1, "one_step"), (32, "128ms"), (64, "256ms"), (96, "384ms")):
            for metric in ("latent_nrmse", "step_ratio", "cosine_mean", "behavior_mean_r2"):
                mean, median, q25, q75 = _summary(
                    _session_values(all_rows, model, "test", horizon, metric)
                )
                row[f"within_{label}_{metric}_mean"] = mean
                row[f"within_{label}_{metric}_median"] = median
                if metric == "behavior_mean_r2":
                    row[f"within_{label}_{metric}_q25"] = q25
                    row[f"within_{label}_{metric}_q75"] = q75
            effect = _comparison(comparisons, model, "behavior_mean_r2", horizon)
            row[f"within_{label}_behavior_vs_F0_status"] = (
                "reference" if model == "F0_deterministic_F4" else _effect_label(effect)
            )
            if effect:
                row[f"within_{label}_behavior_delta_vs_F0"] = float(effect["mean_paired_difference"])
                row[f"within_{label}_behavior_delta_ci_low"] = float(effect["mean_ci_low"])
                row[f"within_{label}_behavior_delta_ci_high"] = float(effect["mean_ci_high"])
        if model.startswith("S"):
            cal = next(
                (
                    value
                    for value in calibration_comparisons
                    if value["model_name"] == model
                    and value["metric"] == "gaussian_nll"
                    and int(value["horizon_steps"]) == 1
                ),
                None,
            )
            row["one_step_calibration_status"] = _effect_label(cal, lower_is_better=True)
            if cal:
                row["one_step_nll_delta_vs_F0_posthoc_diag"] = float(cal["mean_paired_difference"])
                row["one_step_nll_delta_ci_low"] = float(cal["mean_ci_low"])
                row["one_step_nll_delta_ci_high"] = float(cal["mean_ci_high"])
        else:
            row["one_step_calibration_status"] = "not_probabilistic"
        for horizon, label in ((32, "128ms"), (64, "256ms")):
            cross_mean, cross_median, _, _ = _summary(_cross_values(cross, model, horizon))
            delta, fraction = _paired_cross_delta(cross, model, horizon)
            row[f"cross_{label}_behavior_r2_mean"] = cross_mean
            row[f"cross_{label}_behavior_r2_median"] = cross_median
            row[f"cross_{label}_behavior_delta_vs_F0"] = delta
            row[f"cross_{label}_fraction_targets_better_than_F0"] = fraction
        matrix.append(row)
    _write_csv(root / "model_adequacy_matrix.csv", matrix)

    timescale_winner, timescale_scores = _validation_winner(
        all_rows,
        ["T1_direct4", "T1_direct16", "T1_direct32", "T1_direct64", "T2_shared_multiscale"],
        [32, 64],
    )
    markov_winner, markov_scores = _validation_winner(
        all_rows, ["M2_second_order", "M3_history4"], [1, 32, 64]
    )
    structured_winner, structured_scores = _validation_winner(
        all_rows,
        [
            "D1_global_linear",
            "D2_lowrank_validation_selected",
            "D3_stable_rotation_dissipation",
            "D4_linear_small_residual",
        ],
        [32, 64],
    )
    stochastic_winner, stochastic_scores = _validation_winner(
        all_rows, ["S1_global_diag", "S2_state_diag"], [32, 64]
    )
    svd = _csv(root / "F_function_space_svd.csv")
    ranks = {
        row["anchor_session"]: {
            "rank80": int(row["centered_rank_80"]),
            "rank90": int(row["centered_rank_90"]),
            "rank95": int(row["centered_rank_95"]),
        }
        for row in svd
        if int(row["component"]) == 1
    }
    reconstruction = _csv(root / "F_lowrank_reconstruction.csv")
    recovery = {}
    for anchor in sorted({row["anchor_session"] for row in reconstruction}):
        values = [
            float(row["oracle_recovery_fraction"])
            for row in reconstruction
            if row["anchor_session"] == anchor
            and int(row["components"]) == 4
            and int(row["horizon_steps"]) in (32, 64)
            and np.isfinite(float(row["oracle_recovery_fraction"]))
        ]
        recovery[anchor] = float(np.median(values)) if values else float("nan")
    low_rank_supported = bool(
        len(ranks) == 3
        and len(recovery) == 3
        and all(value["rank90"] <= 8 for value in ranks.values())
        and all(np.isfinite(value) and value >= 0.8 for value in recovery.values())
    )
    recommendation = {
        "selection_policy": "candidate families selected on validation summaries; test used only for final characterization",
        "validation_selected": {
            "timescale": timescale_winner,
            "markov": markov_winner,
            "stochastic_mean": stochastic_winner,
            "structured": structured_winner,
        },
        "validation_scores": {
            "timescale": timescale_scores,
            "markov": markov_scores,
            "stochastic": stochastic_scores,
            "structured": structured_scores,
        },
        "function_space": {
            "anchor_centered_ranks": ranks,
            "median_K4_oracle_recovery": recovery,
            "low_rank_adapter_directly_supported": low_rank_supported,
            "support_rule": "rank90 <= 8 for all three date-only anchors and median K4 recovery >= 0.8 for every anchor",
        },
        "controlled_gate": json.loads((root / "controlled_f_gate.json").read_text(encoding="utf-8")),
        "phase_c_provisional_parameterization": (
            "function_space_low_rank_coefficients" if low_rank_supported else structured_winner
        ),
        "phase_c_primary_recommendation": (
            "Keep the current multi-step-trained deterministic F4 predictive-flow base and, in a later separately authorized Phase C, predict K=4 function-space correction coefficients from context."
            if low_rank_supported
            else f"Use the validation-selected structured base {structured_winner}; do not force a low-rank correction adapter."
        ),
        "phase_c_secondary_recommendations": {
            "coarse_transition": "retain direct-F64 as an auxiliary 128-ms objective/control, not as the sole recursive base",
            "stability": "evaluate stable rotation/dissipation as a guardrail or regularizer because it reduced perturbation amplification and relative zero-shot collapse despite mixed within-session accuracy",
            "stochastic": "do not make the diagonal Gaussian head the main Phase-C target until correlated multi-step uncertainty is calibrated",
            "controlled": "do not switch to input-driven dynamics; causal hidden drive improved one-step direction but not useful long-horizon behavior",
        },
        "explicit_stochastic_head_recommendation": "analysis_only_until_multistep_calibration_is_fixed",
        "forbidden_scope_confirmation": {
            "adapter_or_phaseC_training_executed": False,
            "OT_hypernetwork_LoRA_test_time_adaptation_executed": False,
        },
    }
    write_json(root / "phaseC_F_recommendation.json", recommendation)
    print(json.dumps(recommendation["validation_selected"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
