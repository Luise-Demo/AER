"""Aggregate session-level F characterization results and statistical comparisons."""

from __future__ import annotations

import argparse
import csv

from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr, wilcoxon


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json  # noqa: E402


STAGE_FILES = {
    "timescale": "timescale_models.csv",
    "markov": "markov_order_models.csv",
    "stochastic": "stochastic_models.csv",
    "structured": "structured_models.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_structural_characterization.yaml")
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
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


def _result_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    common = {
        key: result.get(key)
        for key in (
            "stage",
            "model_name",
            "session_id",
            "stratum",
            "abs_days",
            "seed",
            "single_seed_exploratory",
            "multi_seed_confirmatory",
            "dynamics_parameter_count",
            "parameter_count_dynamics",
            "f0_dynamics_parameter_count",
            "behavior_lag_ms",
            "best_validation_objective",
            "selected_original_model_name",
            "selected_rank",
            "rank_selected_using_test",
        )
        if key in result
    }
    calibration = {
        int(row["horizon_steps"]): row for row in result.get("stochastic_calibration", [])
    }
    rows = []
    for split in ("validation", "test"):
        for metrics in result[split]["horizons"]:
            row = {**common, "split": split, **metrics}
            if split == "test" and int(metrics["horizon_steps"]) in calibration:
                for key, value in calibration[int(metrics["horizon_steps"])].items():
                    if key not in {"horizon_steps", "horizon_ms"}:
                        row[f"stochastic_{key}"] = value
            rows.append(row)
    return rows


def _candidate_results(root: Path, stage: str) -> list[dict[str, Any]]:
    results = []
    for path in sorted((root / "raw" / stage).glob("*/*/seed*/result.json")):
        results.append(_read_json(path))
    return results


def _selected_lowrank(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for result in results:
        if str(result["model_name"]).startswith("D2_lowrank_r"):
            grouped.setdefault((str(result["session_id"]), int(result["seed"])), []).append(result)
    selected = []
    for values in grouped.values():
        best = min(values, key=lambda value: float(value["best_validation_objective"]))
        copied = dict(best)
        copied["selected_original_model_name"] = best["model_name"]
        copied["selected_rank"] = int(str(best["model_name"]).rsplit("r", 1)[1])
        copied["model_name"] = "D2_lowrank_validation_selected"
        copied["rank_selected_using_test"] = False
        selected.append(copied)
    return selected


def _residual_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((root / "raw/residual").glob("*/seed*/result.json")):
        result = _read_json(path)
        common = {
            key: result[key]
            for key in (
                "stage",
                "session_id",
                "stratum",
                "abs_days",
                "seed",
                "checkpoint_sha256",
                "behavior_used_for_offline_state_dependence_only",
            )
        }
        if "horizons" in result:
            rows.extend([{**common, **value} for value in result["horizons"]])
        else:
            rows.append({**common, "horizon_steps": 1, "horizon_ms": 4, **result})
    return rows


def _mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    return float(np.nanmean(array)) if len(array) else float("nan")


def _session_metric(
    rows: Sequence[Mapping[str, Any]], metric: str, *, split: str = "test"
) -> dict[tuple[str, str, int], float]:
    grouped: dict[tuple[str, str, int], list[float]] = {}
    for row in rows:
        if row.get("split") != split or row.get(metric) in (None, ""):
            continue
        key = (str(row["model_name"]), str(row["session_id"]), int(row["horizon_steps"]))
        grouped.setdefault(key, []).append(float(row[metric]))
    return {key: _mean(value) for key, value in grouped.items()}


def _bootstrap_difference(
    values: np.ndarray, samples: int, seed: int
) -> dict[str, float]:
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(samples, len(values)))
    draws = values[indices]
    means = draws.mean(axis=1)
    medians = np.median(draws, axis=1)
    return {
        "mean_paired_difference": float(values.mean()),
        "median_paired_difference": float(np.median(values)),
        "mean_ci_low": float(np.quantile(means, 0.025)),
        "mean_ci_high": float(np.quantile(means, 0.975)),
        "median_ci_low": float(np.quantile(medians, 0.025)),
        "median_ci_high": float(np.quantile(medians, 0.975)),
    }


def _bh(rows: list[dict[str, Any]]) -> None:
    valid = [(index, float(row["wilcoxon_p"])) for index, row in enumerate(rows) if np.isfinite(float(row["wilcoxon_p"]))]
    ordered = sorted(valid, key=lambda item: item[1])
    adjusted = {}
    running = 1.0
    for reverse_rank in range(len(ordered) - 1, -1, -1):
        index, value = ordered[reverse_rank]
        rank = reverse_rank + 1
        running = min(running, value * len(ordered) / rank)
        adjusted[index] = min(running, 1.0)
    for index, row in enumerate(rows):
        row["wilcoxon_bh_q"] = adjusted.get(index, float("nan"))


def _comparisons(
    all_rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    output = []
    model_names = sorted({str(row["model_name"]) for row in all_rows})
    for metric in ("behavior_mean_r2", "latent_nrmse", "step_ratio", "cosine_mean"):
        raw_values = {
            (
                str(row["model_name"]),
                str(row["session_id"]),
                int(row["horizon_steps"]),
                int(row["seed"]),
            ): float(row[metric])
            for row in all_rows
            if row.get("split") == "test" and row.get(metric) not in (None, "")
        }
        for model in model_names:
            if model == "F0_deterministic_F4":
                continue
            for horizon in (1, 32, 64, 96):
                by_session: dict[str, list[tuple[float, float]]] = {}
                for candidate_key, candidate in raw_values.items():
                    candidate_model, session, candidate_horizon, seed = candidate_key
                    if candidate_model != model or candidate_horizon != horizon:
                        continue
                    baseline_key = ("F0_deterministic_F4", session, horizon, seed)
                    if baseline_key in raw_values:
                        by_session.setdefault(session, []).append(
                            (candidate, raw_values[baseline_key])
                        )
                paired = []
                better = []
                for seed_pairs in by_session.values():
                    candidate = float(np.mean([value[0] for value in seed_pairs]))
                    baseline_value = float(np.mean([value[1] for value in seed_pairs]))
                    paired.append(candidate - baseline_value)
                    if metric == "latent_nrmse":
                        better.append(candidate < baseline_value)
                    elif metric == "step_ratio":
                        better.append(abs(candidate - 1.0) < abs(baseline_value - 1.0))
                    else:
                        better.append(candidate > baseline_value)
                if not paired:
                    continue
                array = np.asarray(paired, dtype=float)
                try:
                    p = float(wilcoxon(array, alternative="two-sided").pvalue)
                except ValueError:
                    p = 1.0
                output.append(
                    {
                        "model_name": model,
                        "baseline_model": "F0_deterministic_F4",
                        "metric": metric,
                        "horizon_steps": horizon,
                        "horizon_ms": 4 * horizon,
                        "n_sessions": len(array),
                        **_bootstrap_difference(
                            array,
                            int(config["f_structural"]["session_bootstrap_samples"]),
                            int(config["f_structural"]["session_bootstrap_seed"])
                            + horizon
                            + len(output),
                        ),
                        "fraction_sessions_candidate_better": float(
                            np.mean(better)
                        ),
                        "wilcoxon_p": p,
                        "primary_statistical_unit": "session; seeds averaged within session first",
                    }
                )
    _bh(output)
    return output


def _summary_rows(all_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    metrics = ("behavior_mean_r2", "latent_nrmse", "step_ratio", "cosine_mean")
    output = []
    for metric in metrics:
        session = _session_metric(all_rows, metric)
        grouped: dict[tuple[str, int], list[float]] = {}
        for (model, _, horizon), value in session.items():
            grouped.setdefault((model, horizon), []).append(value)
        for (model, horizon), values in sorted(grouped.items()):
            array = np.asarray(values, dtype=float)
            output.append(
                {
                    "model_name": model,
                    "metric": metric,
                    "horizon_steps": horizon,
                    "horizon_ms": 4 * horizon,
                    "n_sessions": len(array),
                    "session_mean": float(np.mean(array)),
                    "session_median": float(np.median(array)),
                    "session_q25": float(np.quantile(array, 0.25)),
                    "session_q75": float(np.quantile(array, 0.75)),
                    "seed_aggregation": "mean within session before across-session summary",
                }
            )
    return output


def _stochastic_comparisons(
    stochastic_rows: Sequence[Mapping[str, Any]],
    residual_rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    baseline = {
        (str(row["session_id"]), int(row["seed"]), int(row["horizon_steps"])): row
        for row in residual_rows
    }
    output = []
    for model in sorted({str(row["model_name"]) for row in stochastic_rows}):
        for horizon in (1, 16, 32, 64):
            by_session: dict[str, list[tuple[float, float]]] = {}
            by_session_cal: dict[str, list[tuple[float, float]]] = {}
            nll_key = (
                "stochastic_analytic_gaussian_nll"
                if horizon == 1
                else "stochastic_moment_matched_gaussian_nll"
            )
            for row in stochastic_rows:
                if (
                    row.get("split") != "test"
                    or row["model_name"] != model
                    or int(row["horizon_steps"]) != horizon
                    or row.get(nll_key) in (None, "")
                ):
                    continue
                key = (str(row["session_id"]), int(row["seed"]), horizon)
                if key not in baseline:
                    continue
                base = baseline[key]
                candidate_nll = float(row[nll_key])
                baseline_nll = float(base["posthoc_train_residual_diag_gaussian_nll"])
                candidate_cal = float(
                    np.mean(
                        [
                            abs(float(row[f"stochastic_coverage_{level}"]) - level / 100.0)
                            for level in (50, 80, 95)
                        ]
                    )
                )
                baseline_cal = float(
                    np.mean(
                        [
                            abs(float(base[f"posthoc_train_residual_diag_coverage_{level}"]) - level / 100.0)
                            for level in (50, 80, 95)
                        ]
                    )
                )
                by_session.setdefault(key[0], []).append((candidate_nll, baseline_nll))
                by_session_cal.setdefault(key[0], []).append((candidate_cal, baseline_cal))
            for metric, values in (
                ("gaussian_nll", by_session),
                ("mean_absolute_coverage_error", by_session_cal),
            ):
                differences = np.asarray(
                    [
                        np.mean([value[0] - value[1] for value in seed_values])
                        for seed_values in values.values()
                    ],
                    dtype=float,
                )
                if not len(differences):
                    continue
                try:
                    p = float(wilcoxon(differences).pvalue)
                except ValueError:
                    p = 1.0
                output.append(
                    {
                        "model_name": model,
                        "baseline_model": "F0 mean + train-residual global diagonal Gaussian",
                        "metric": metric,
                        "horizon_steps": horizon,
                        "horizon_ms": 4 * horizon,
                        "n_sessions": len(differences),
                        **_bootstrap_difference(
                            differences,
                            int(config["f_structural"]["session_bootstrap_samples"]),
                            int(config["f_structural"]["session_bootstrap_seed"]) + 800 + len(output),
                        ),
                        "fraction_sessions_candidate_better": float(np.mean(differences < 0)),
                        "wilcoxon_p": p,
                        "comparison_note": (
                            "one-step is a matched global-diagonal comparator"
                            if horizon == 1
                            else "multi-step baseline uses horizon-specific train residual variance and is not a generative rollout"
                        ),
                    }
                )
    _bh(output)
    return output


def _cross_session_comparisons(
    rows: Sequence[Mapping[str, str]], config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    output = []
    models = sorted({row["model_name"] for row in rows})
    for metric in ("behavior_mean_r2", "latent_nrmse", "step_ratio", "transition_cosine"):
        for horizon in (32, 64):
            baseline = {
                row["target_session"]: float(row[metric])
                for row in rows
                if row["model_name"] == "F0_deterministic_F4"
                and int(row["horizon_steps"]) == horizon
                and int(row["target_abs_days"]) > 0
            }
            for model in models:
                if model == "F0_deterministic_F4":
                    continue
                candidate = {
                    row["target_session"]: float(row[metric])
                    for row in rows
                    if row["model_name"] == model
                    and int(row["horizon_steps"]) == horizon
                    and int(row["target_abs_days"]) > 0
                }
                shared = sorted(set(candidate).intersection(baseline))
                if not shared:
                    continue
                differences = np.asarray([candidate[key] - baseline[key] for key in shared])
                if metric == "latent_nrmse":
                    better = [candidate[key] < baseline[key] for key in shared]
                elif metric == "step_ratio":
                    better = [abs(candidate[key] - 1) < abs(baseline[key] - 1) for key in shared]
                else:
                    better = [candidate[key] > baseline[key] for key in shared]
                try:
                    p = float(wilcoxon(differences).pvalue)
                except ValueError:
                    p = 1.0
                output.append(
                    {
                        "model_name": model,
                        "baseline_model": "F0_deterministic_F4",
                        "metric": metric,
                        "horizon_steps": horizon,
                        "horizon_ms": 4 * horizon,
                        "n_target_sessions": len(shared),
                        **_bootstrap_difference(
                            differences,
                            int(config["f_structural"]["session_bootstrap_samples"]),
                            int(config["f_structural"]["session_bootstrap_seed"]) + 1600 + len(output),
                        ),
                        "fraction_targets_candidate_better": float(np.mean(better)),
                        "wilcoxon_p": p,
                        "formal_zero_shot": True,
                        "primary_statistical_unit": "target session",
                    }
                )
    _bh(output)
    return output


def _robustness_summaries(
    noise: Sequence[Mapping[str, str]],
    jacobian: Sequence[Mapping[str, str]],
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    comparisons = []
    for model in sorted({row["model_name"] for row in noise} - {"F0_deterministic_F4"}):
        for horizon in (16, 32, 64, 96):
            def indexed(selected_model: str, sigma: float, metric: str):
                return {
                    row["session_id"]: float(row[metric])
                    for row in noise
                    if row["model_name"] == selected_model
                    and int(row["horizon_steps"]) == horizon
                    and abs(float(row["sigma_standardized"]) - sigma) < 1e-9
                }

            candidate_high = indexed(model, 0.2, "sensitivity_standardized_rms")
            baseline_high = indexed("F0_deterministic_F4", 0.2, "sensitivity_standardized_rms")
            candidate_r2_high = indexed(model, 0.2, "behavior_mean_r2")
            candidate_r2_zero = indexed(model, 0.0, "behavior_mean_r2")
            baseline_r2_high = indexed("F0_deterministic_F4", 0.2, "behavior_mean_r2")
            baseline_r2_zero = indexed("F0_deterministic_F4", 0.0, "behavior_mean_r2")
            shared = sorted(set(candidate_high).intersection(baseline_high))
            for metric, values in (
                (
                    "sensitivity_standardized_rms_at_sigma_0.2",
                    np.asarray([candidate_high[key] - baseline_high[key] for key in shared]),
                ),
                (
                    "behavior_r2_noise_drop_at_sigma_0.2",
                    np.asarray(
                        [
                            (candidate_r2_high[key] - candidate_r2_zero[key])
                            - (baseline_r2_high[key] - baseline_r2_zero[key])
                            for key in shared
                        ]
                    ),
                ),
            ):
                if not len(values):
                    continue
                try:
                    p = float(wilcoxon(values).pvalue)
                except ValueError:
                    p = 1.0
                comparisons.append(
                    {
                        "model_name": model,
                        "baseline_model": "F0_deterministic_F4",
                        "metric": metric,
                        "horizon_steps": horizon,
                        "horizon_ms": 4 * horizon,
                        "n_sessions": len(values),
                        **_bootstrap_difference(
                            values,
                            int(config["f_structural"]["session_bootstrap_samples"]),
                            int(config["f_structural"]["session_bootstrap_seed"]) + 2400 + len(comparisons),
                        ),
                        "fraction_sessions_candidate_lower": float(np.mean(values < 0)),
                        "wilcoxon_p": p,
                    }
                )
    _bh(comparisons)
    associations = []
    clean = {
        (row["model_name"], row["session_id"], int(row["horizon_steps"])): row
        for row in noise
        if abs(float(row["sigma_standardized"])) < 1e-12
    }
    finite = {
        (row["model_name"], row["session_id"], int(row["horizon_steps"])): row
        for row in jacobian
        if row["diagnostic"].startswith("finite_horizon")
    }
    for model in sorted({key[0] for key in finite}):
        for horizon in (16, 32, 64, 96):
            shared = sorted(
                key for key in finite if key[0] == model and key[2] == horizon and key in clean
            )
            for metric, transform in (
                ("latent_nrmse", lambda row: float(row["latent_nrmse"])),
                ("negative_behavior_r2", lambda row: -float(row["behavior_mean_r2"])),
            ):
                x = [float(finite[key]["mean_spectral_norm"]) for key in shared]
                y = [transform(clean[key]) for key in shared]
                statistic = spearmanr(x, y) if len(set(x)) > 1 and len(set(y)) > 1 else None
                associations.append(
                    {
                        "model_name": model,
                        "horizon_steps": horizon,
                        "horizon_ms": 4 * horizon,
                        "error_metric": metric,
                        "n_sessions": len(shared),
                        "spearman_rho": float(statistic.statistic) if statistic else float("nan"),
                        "spearman_p": float(statistic.pvalue) if statistic else float("nan"),
                        "interpretation_limit": "descriptive association; finite-horizon local Jacobian, not a Lyapunov exponent",
                    }
                )
    return comparisons, associations


def main() -> None:
    args = parse_args()
    config, _ = load_config(args.config)
    root = absolute_path(config["outputs"]["f_structural_root"])
    reference_results = [
        _read_json(path) for path in sorted((root / "raw/reference").glob("*/seed*/result.json"))
    ]
    expected_reference = 28
    if len(reference_results) != expected_reference and not args.allow_incomplete:
        raise RuntimeError(f"Reference results incomplete: {len(reference_results)}/{expected_reference}")
    reference_rows = [row for result in reference_results for row in _result_rows(result)]
    _write_csv(root / "deterministic_reference.csv", reference_rows)
    all_rows = list(reference_rows)
    counts = {"reference_results": len(reference_results)}
    stage_rows: dict[str, list[dict[str, Any]]] = {}
    for stage, filename in STAGE_FILES.items():
        results = _candidate_results(root, stage)
        if stage == "structured":
            results = [*results, *_selected_lowrank(results)]
        rows = [row for result in results for row in _result_rows(result)]
        _write_csv(root / filename, rows)
        stage_rows[stage] = rows
        all_rows.extend(rows)
        counts[f"{stage}_results"] = len(results)
    controlled_path = root / "controlled_models.csv"
    if controlled_path.exists():
        with controlled_path.open(newline="", encoding="utf-8") as handle:
            controlled_rows = list(csv.DictReader(handle))
        all_rows.extend(controlled_rows)
        counts["controlled_rows"] = len(controlled_rows)
    residual = _residual_rows(root)
    _write_csv(root / "residual_statistics.csv", residual)
    counts["residual_results"] = len(residual)
    summaries = _summary_rows(all_rows)
    comparisons = _comparisons(all_rows, config)
    stochastic_comparisons = _stochastic_comparisons(
        stage_rows.get("stochastic", []), residual, config
    )
    cross_rows = []
    cross_path = root / "cross_session_transfer.csv"
    if cross_path.exists():
        with cross_path.open(newline="", encoding="utf-8") as handle:
            cross_rows = list(csv.DictReader(handle))
    cross_comparisons = _cross_session_comparisons(cross_rows, config)
    noise_rows = []
    jacobian_rows = []
    if (root / "noise_robustness.csv").exists():
        with (root / "noise_robustness.csv").open(newline="", encoding="utf-8") as handle:
            noise_rows = list(csv.DictReader(handle))
    if (root / "jacobian_stability.csv").exists():
        with (root / "jacobian_stability.csv").open(newline="", encoding="utf-8") as handle:
            jacobian_rows = list(csv.DictReader(handle))
    robustness_comparisons, jacobian_associations = _robustness_summaries(
        noise_rows, jacobian_rows, config
    )
    _write_csv(root / "model_session_summary.csv", summaries)
    _write_csv(root / "session_level_comparisons.csv", comparisons)
    _write_csv(root / "stochastic_calibration_comparisons.csv", stochastic_comparisons)
    _write_csv(root / "cross_session_comparisons.csv", cross_comparisons)
    _write_csv(root / "noise_robustness_comparisons.csv", robustness_comparisons)
    _write_csv(root / "jacobian_error_association.csv", jacobian_associations)
    write_json(
        root / "aggregation_status.json",
        {
            "complete_required": not args.allow_incomplete,
            "counts": counts,
            "primary_statistical_unit": "session",
            "seed_aggregation": "mean within session before inference",
            "bootstrap_samples": int(config["f_structural"]["session_bootstrap_samples"]),
            "wilcoxon_multiplicity": "Benjamini-Hochberg across emitted comparisons",
        },
    )
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
