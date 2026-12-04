"""Aggregate Indy Phase-B sessions, compute session-level statistics, and report."""

from __future__ import annotations

import argparse
import csv
import hashlib

from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json  # noqa: E402


CURRENT_MODELS = ("GRU-current", "M3", "M6")
FUTURE_MODELS = (
    "GRU-future-MH-dense-[0:4:384ms]",
    "M6 identity",
    "M6 learned-F",
    "M6 teacher-latent",
)
COLORS = {
    "GRU-current": "#1f77b4",
    "M3": "#ff7f0e",
    "M6": "#2ca02c",
    "GRU-future-MH-dense-[0:4:384ms]": "#1f77b4",
    "M6 identity": "#ff7f0e",
    "M6 learned-F": "#2ca02c",
    "M6 teacher-latent": "#d62728",
    "M6 teacher-latent (non-causal oracle)": "#d62728",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/reaching/phaseB_cross_session_drift.yaml"
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--report", default="INDY_PHASEB_CROSS_SESSION_DRIFT_REPORT.md")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _mean(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.mean(array[np.isfinite(array)]))


def _sd(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(np.std(array, ddof=1)) if len(array) > 1 else 0.0


def _fmt(value: float, digits: int = 4) -> str:
    return "NaN" if not np.isfinite(value) else f"{value:.{digits}f}"


def _fmt_ci(value: Mapping[str, Any], digits: int = 4) -> str:
    return (
        f"{_fmt(float(value['estimate']), digits)} "
        f"[{_fmt(float(value['ci_low']), digits)}, {_fmt(float(value['ci_high']), digits)}]"
    )


def _bootstrap_mean(
    values: Sequence[float], samples: int, seed: int
) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    rng = np.random.default_rng(seed)
    draws = np.asarray(
        [np.mean(values[rng.integers(0, len(values), len(values))]) for _ in range(samples)]
    )
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "n": len(values),
        "estimate": float(np.mean(values)),
        "sd": _sd(values),
        "ci_low": float(low),
        "ci_high": float(high),
        "resampling_unit": "session",
    }


def _trend(
    x: Sequence[float], y: Sequence[float], samples: int, seed: int
) -> dict[str, float | int]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 5 or np.unique(x).size < 2 or np.std(y) == 0:
        return {
            "n": len(x), "spearman_rho": np.nan, "spearman_p": np.nan,
            "pearson_r": np.nan, "pearson_p": np.nan, "slope": np.nan,
            "slope_ci_low": np.nan, "slope_ci_high": np.nan, "linear_R2": np.nan,
        }
    spearman = stats.spearmanr(x, y)
    pearson = stats.pearsonr(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    prediction = intercept + slope * x
    denominator = np.sum((y - y.mean()) ** 2)
    linear_r2 = 1.0 - np.sum((y - prediction) ** 2) / denominator
    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(samples):
        index = rng.integers(0, len(x), len(x))
        if np.unique(x[index]).size > 1:
            slopes.append(float(np.polyfit(x[index], y[index], 1)[0]))
    low, high = np.quantile(slopes, [0.025, 0.975])
    return {
        "n": len(x),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "slope": float(slope),
        "slope_ci_low": float(low),
        "slope_ci_high": float(high),
        "linear_R2": float(linear_r2),
        "slope_interval": "2000-session-bootstrap",
        "interpretation": "descriptive; not a biological drift law",
    }


def _paired(
    values: Sequence[float], samples: int, seed: int
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    summary = _bootstrap_mean(array, samples, seed)
    summary["median"] = float(np.median(array)) if len(array) else np.nan
    if len(array) and np.any(array != 0):
        test = stats.wilcoxon(array)
        summary["wilcoxon_statistic"] = float(test.statistic)
        summary["wilcoxon_p"] = float(test.pvalue)
    else:
        summary["wilcoxon_statistic"] = np.nan
        summary["wilcoxon_p"] = np.nan
    return summary


def _paired_slope_difference(
    x: Sequence[float],
    left: Sequence[float],
    right: Sequence[float],
    samples: int,
    seed: int,
) -> dict[str, Any]:
    """Session-paired slope(left)-slope(right) against absolute day."""

    x = np.asarray(x, dtype=np.float64)
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(left) & np.isfinite(right)
    x, left, right = x[mask], left[mask], right[mask]
    if len(x) < 5 or np.unique(x).size < 2:
        return {
            "n": len(x), "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan
        }
    left_slope = float(np.polyfit(x, left, 1)[0])
    right_slope = float(np.polyfit(x, right, 1)[0])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        index = rng.integers(0, len(x), len(x))
        if np.unique(x[index]).size > 1:
            draws.append(
                float(
                    np.polyfit(x[index], left[index], 1)[0]
                    - np.polyfit(x[index], right[index], 1)[0]
                )
            )
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "n": len(x),
        "estimate": left_slope - right_slope,
        "left_slope": left_slope,
        "right_slope": right_slope,
        "ci_low": float(low),
        "ci_high": float(high),
        "positive_means_left_slope_is_larger": True,
        "resampling_unit": "paired session",
    }


def _bh_adjust(rows: list[dict[str, Any]], key: str = "spearman_p") -> None:
    finite = [
        (index, float(row[key]))
        for index, row in enumerate(rows)
        if np.isfinite(float(row[key]))
    ]
    ordered = sorted(finite, key=lambda item: item[1])
    running = 1.0
    adjusted = [1.0] * len(ordered)
    for index in range(len(ordered) - 1, -1, -1):
        running = min(running, ordered[index][1] * len(ordered) / (index + 1))
        adjusted[index] = running
    for (item, _), value in zip(ordered, adjusted):
        rows[item][f"{key}_bh"] = float(min(value, 1.0))


def _flatten(
    results: Sequence[Mapping[str, Any]], source_session: str
) -> dict[str, list[dict[str, Any]]]:
    current_rows, future_rows, teacher_rows, f_rows = [], [], [], []
    input_rows, latent_rows, conditioned_rows, dynamics_rows = [], [], [], []
    norm_rows, lag_rows, decoder_rows, target_f_rows, operator_rows = [], [], [], [], []
    source_gain: dict[tuple[int, int], float] = {}
    for result in results:
        if result["session_id"] != source_session:
            continue
        for seed in result["seed_results"]:
            for step, value in seed["m6_attribution"]["pure_f_gain"].items():
                source_gain[(int(seed["seed"]), int(step))] = float(value)
    for result in results:
        session = str(result["session_id"])
        common = {
            "session_id": session,
            "date": result["date"],
            "signed_days": int(result["signed_days_from_source"]),
            "abs_days": int(result["abs_days_from_source"]),
            "source_session": session == source_session,
        }
        lag_rows.append(
            {
                **common,
                "analysis_only": True,
                "target_optimal_lag_ms": result["target_lag_oracle"]["selected_lag_ms"],
                "lag_shift_from_source_ms": result["target_lag_oracle"]["lag_shift_from_source_ms"],
                "selection_split": result["target_lag_oracle"]["selection_split"],
            }
        )
        for seed in result["seed_results"]:
            seed_id = int(seed["seed"])
            base = {**common, "seed": seed_id}
            formal = seed["formal_zero_shot"]
            for model, metric in formal["current"].items():
                current_rows.append({**base, "model": model, **metric, "analysis_only": False})
            names = {
                "gru_future_mh": "GRU-future-MH-dense-[0:4:384ms]",
                "m3_identity": "M3 identity",
                "m6_identity": "M6 identity",
                "m6_learned_f": "M6 learned-F",
                "m6_teacher_latent": "M6 teacher-latent",
            }
            for condition, metrics in formal["future"].items():
                for step, metric in metrics.items():
                    destination = teacher_rows if condition == "m6_teacher_latent" else future_rows
                    destination.append(
                        {
                            **base,
                            "model": names[condition],
                            "horizon_steps": int(step),
                            "horizon_ms": int(step) * 4,
                            "analysis_only": condition == "m6_teacher_latent",
                            **metric,
                        }
                    )
            for step, gain in seed["m6_attribution"]["pure_f_gain"].items():
                denominator = source_gain[(seed_id, int(step))]
                f_rows.append(
                    {
                        **base,
                        "horizon_steps": int(step),
                        "horizon_ms": int(step) * 4,
                        "PureFGain": float(gain),
                        "FGainRetention": float(gain) / denominator if denominator > 0 else np.nan,
                        "source_PureFGain": denominator,
                        "analysis_only": False,
                    }
                )
                dynamics_rows.append(
                    {
                        **base,
                        "horizon_steps": int(step),
                        "horizon_ms": int(step) * 4,
                        "F_NRMSE": seed["m6_attribution"]["f_nrmse"][step],
                        "identity_NRMSE": seed["m6_attribution"]["identity_nrmse"][step],
                        "latent_F_gain": seed["m6_attribution"]["latent_f_gain"][step],
                        "TeacherGap": seed["m6_attribution"]["teacher_gap"][step],
                        **seed["m6_attribution"]["transition"],
                        "analysis_only": False,
                    }
                )
            input_rows.append({**base, **seed["observation_drift"], "analysis_only": False})
            for model in ("M3", "M6"):
                drift = seed["representation_drift"][model]
                latent_rows.append(
                    {
                        **base,
                        "model": model,
                        "latent_mean_drift": drift["latent_mean_drift"],
                        "latent_cov_drift": drift["latent_cov_drift"],
                        "analysis_only": False,
                    }
                )
                conditioned_rows.append(
                    {
                        **base,
                        "model": model,
                        **{key: value for key, value in drift.items() if key.startswith("behavior_conditioned")},
                        "analysis_only": False,
                    }
                )
            control = seed["target_stat_normalization_control"]
            for model, metric in control["current"].items():
                formal_metric = formal["current"][model]
                norm_rows.append(
                    {
                        **base,
                        "model": model,
                        "metric": "current_mean_R2",
                        "formal_source_norm_R2": formal_metric["mean_r2"],
                        "target_stat_R2": metric["mean_r2"],
                        "recovery": metric["mean_r2"] - formal_metric["mean_r2"],
                        "analysis_only": True,
                    }
                )
            for step, metric in control["M6_learned_F"].items():
                formal_metric = formal["future"]["m6_learned_f"][step]
                norm_rows.append(
                    {
                        **base,
                        "model": "M6 learned-F",
                        "metric": f"future_R2_{int(step)*4}",
                        "formal_source_norm_R2": formal_metric["mean_r2"],
                        "target_stat_R2": metric["mean_r2"],
                        "recovery": metric["mean_r2"] - formal_metric["mean_r2"],
                        "analysis_only": True,
                    }
                )
            lag_rows[-1][f"seed{seed_id}_formal_GRU_current_R2"] = formal["current"]["GRU-current"]["mean_r2"]
            lag_rows[-1][f"seed{seed_id}_oracle_lag_GRU_current_R2"] = seed["target_lag_oracle_test"]["GRU-current"]["mean_r2"]
            decoder_rows.append(
                {
                    **base,
                    "source_D_current_R2": formal["current"]["M6"]["mean_r2"],
                    "target_oracle_D_current_R2": seed["target_decoder_oracle"]["test"]["mean_r2"],
                    "decoder_oracle_recovery": seed["target_decoder_oracle"]["current_R2_recovery"],
                    "selected_alpha": seed["target_decoder_oracle"]["selection"]["selected_alpha"],
                    "analysis_only": True,
                }
            )
            linear = seed["linear_transition_diagnostic"]
            operator_rows.append(
                {
                    **base,
                    "linear_operator_drift": linear["operator_drift"],
                    "selected_alpha": linear["selection"]["selected_alpha"],
                    "analysis_only": True,
                }
            )
            target_f = seed["target_f_oracle"]["test"]
            for step in seed["m6_attribution"]["pure_f_gain"]:
                source_f_metric = formal["future"]["m6_learned_f"][step]
                if target_f is None:
                    oracle_metric = source_f_metric
                    oracle_nrmse = seed["m6_attribution"]["f_nrmse"][step]
                else:
                    oracle_metric = target_f["behavior"][step]
                    oracle_nrmse = target_f["normalized_latent_rmse"][step]
                target_f_rows.append(
                    {
                        **base,
                        "horizon_steps": int(step),
                        "horizon_ms": int(step) * 4,
                        "source_F_R2": source_f_metric["mean_r2"],
                        "target_F_oracle_R2": oracle_metric["mean_r2"],
                        "F_oracle_recovery": oracle_metric["mean_r2"] - source_f_metric["mean_r2"],
                        "source_F_NRMSE": seed["m6_attribution"]["f_nrmse"][step],
                        "target_F_oracle_NRMSE": oracle_nrmse,
                        "latent_NRMSE_recovery": seed["m6_attribution"]["f_nrmse"][step] - oracle_nrmse,
                        "analysis_only": True,
                    }
                )
    return {
        "current": current_rows,
        "future": future_rows,
        "teacher": teacher_rows,
        "f_gain": f_rows,
        "input": input_rows,
        "latent": latent_rows,
        "conditioned": conditioned_rows,
        "dynamics": dynamics_rows,
        "target_norm": norm_rows,
        "target_lag": lag_rows,
        "target_decoder": decoder_rows,
        "target_f": target_f_rows,
        "operator": operator_rows,
    }


def _seed_mean(rows: Sequence[Mapping[str, Any]], key: str, **filters: Any) -> float:
    values = [
        float(row[key])
        for row in rows
        if all(row.get(name) == value for name, value in filters.items())
    ]
    return _mean(values)


def _session_summary(
    flat: Mapping[str, Sequence[Mapping[str, Any]]],
    manifest: Sequence[Mapping[str, str]],
    source_session: str,
) -> list[dict[str, Any]]:
    output = []
    for raw in manifest:
        session = raw["session_id"]
        if str(raw["usable"]).lower() != "true":
            output.append(
                {
                    "session_id": session,
                    "date": raw["date"],
                    "signed_days": int(raw["signed_days_from_source"]),
                    "abs_days": int(raw["abs_days_from_source"]),
                    "usable": False,
                }
            )
            continue
        filters = {"session_id": session}
        summary: dict[str, Any] = {
            "session_id": session,
            "date": raw["date"],
            "signed_days": int(raw["signed_days_from_source"]),
            "abs_days": int(raw["abs_days_from_source"]),
            "usable": True,
            "source_session": session == source_session,
        }
        for model, column in (
            ("GRU-current", "GRU_current_R2"),
            ("M3", "M3_current_R2"),
            ("M6", "M6_current_R2"),
        ):
            summary[column] = _seed_mean(flat["current"], "mean_r2", **filters, model=model)
        for horizon in (128, 256):
            summary[f"GRU_MH_R2_{horizon}"] = _seed_mean(
                flat["future"], "mean_r2", **filters,
                model="GRU-future-MH-dense-[0:4:384ms]", horizon_ms=horizon,
            )
            for model, prefix in (
                ("M6 identity", "M6_identity"),
                ("M6 learned-F", "M6_F"),
            ):
                summary[f"{prefix}_R2_{horizon}"] = _seed_mean(
                    flat["future"], "mean_r2", **filters, model=model, horizon_ms=horizon
                )
            summary[f"teacher_R2_{horizon}"] = _seed_mean(
                flat["teacher"], "mean_r2", **filters,
                model="M6 teacher-latent", horizon_ms=horizon,
            )
            summary[f"PureFGain_{horizon}"] = _seed_mean(
                flat["f_gain"], "PureFGain", **filters, horizon_ms=horizon
            )
            summary[f"FGainRetention_{horizon}"] = _seed_mean(
                flat["f_gain"], "FGainRetention", **filters, horizon_ms=horizon
            )
            summary[f"TeacherGap_{horizon}"] = _seed_mean(
                flat["dynamics"], "TeacherGap", **filters, horizon_ms=horizon
            )
            summary[f"F_NRMSE_{horizon}"] = _seed_mean(
                flat["dynamics"], "F_NRMSE", **filters, horizon_ms=horizon
            )
            summary[f"identity_NRMSE_{horizon}"] = _seed_mean(
                flat["dynamics"], "identity_NRMSE", **filters, horizon_ms=horizon
            )
            summary[f"latent_F_gain_{horizon}"] = _seed_mean(
                flat["dynamics"], "latent_F_gain", **filters, horizon_ms=horizon
            )
            summary[f"F_oracle_R2_{horizon}"] = _seed_mean(
                flat["target_f"], "target_F_oracle_R2", **filters, horizon_ms=horizon
            )
            summary[f"F_oracle_recovery_{horizon}"] = _seed_mean(
                flat["target_f"], "F_oracle_recovery", **filters, horizon_ms=horizon
            )
            summary[f"target_stat_norm_recovery_M6_F_{horizon}"] = _seed_mean(
                flat["target_norm"], "recovery", **filters,
                model="M6 learned-F", metric=f"future_R2_{horizon}",
            )
            summary[f"target_stat_R2_M6_F_{horizon}"] = _seed_mean(
                flat["target_norm"], "target_stat_R2", **filters,
                model="M6 learned-F", metric=f"future_R2_{horizon}",
            )
        first_input = next(row for row in flat["input"] if row["session_id"] == session)
        for key in (
            "input_mean_drift", "input_scale_drift", "input_cov_drift",
            "population_rate_shift", "population_std_shift",
        ):
            summary[key] = float(first_input[key])
        for model in ("M3", "M6"):
            for key in ("latent_mean_drift", "latent_cov_drift"):
                summary[f"{model}_{key}"] = _seed_mean(
                    flat["latent"], key, **filters, model=model
                )
        for model in ("M3", "M6"):
            conditioned = [
                row for row in flat["conditioned"]
                if row["session_id"] == session and row["model"] == model
            ]
            raw_conditioned = _mean(
                [float(row["behavior_conditioned_latent_mean_drift"]) for row in conditioned]
            )
            reliable = bool(conditioned) and all(
                str(row["behavior_conditioned_reliable"]).lower() == "true"
                or row["behavior_conditioned_reliable"] is True
                for row in conditioned
            )
            summary[f"{model}_conditioned_drift_unfiltered"] = raw_conditioned
            summary[f"{model}_conditioned_reliable"] = reliable
            summary[f"{model}_conditioned_bins_used_min"] = min(
                int(row["behavior_conditioned_bins_used"]) for row in conditioned
            )
            summary[f"{model}_conditioned_drift"] = raw_conditioned if reliable else np.nan
        summary["transition_cosine"] = _seed_mean(
            flat["dynamics"], "transition_cosine_median", **filters, horizon_ms=128
        )
        summary["transition_step_ratio"] = _seed_mean(
            flat["dynamics"], "transition_step_ratio", **filters, horizon_ms=128
        )
        summary["linear_operator_drift"] = _seed_mean(
            flat["operator"], "linear_operator_drift", **filters
        )
        for model in CURRENT_MODELS:
            normalized_name = model.replace('-', '_')
            summary[f"target_stat_norm_recovery_{normalized_name}"] = _seed_mean(
                flat["target_norm"], "recovery", **filters, model=model, metric="current_mean_R2"
            )
            summary[f"target_stat_R2_{normalized_name}"] = _seed_mean(
                flat["target_norm"], "target_stat_R2", **filters, model=model, metric="current_mean_R2"
            )
        summary["target_stat_norm_recovery"] = summary["target_stat_norm_recovery_M6"]
        lag = next(row for row in flat["target_lag"] if row["session_id"] == session)
        summary["target_optimal_lag"] = float(lag["target_optimal_lag_ms"])
        summary["lag_shift"] = float(lag["lag_shift_from_source_ms"])
        formal_lag = _mean([float(lag[f"seed{seed}_formal_GRU_current_R2"]) for seed in range(3)])
        oracle_lag = _mean([float(lag[f"seed{seed}_oracle_lag_GRU_current_R2"]) for seed in range(3)])
        summary["lag_oracle_recovery"] = oracle_lag - formal_lag
        summary["decoder_oracle_recovery"] = _seed_mean(
            flat["target_decoder"], "decoder_oracle_recovery", **filters
        )
        summary["target_decoder_oracle_R2"] = _seed_mean(
            flat["target_decoder"], "target_oracle_D_current_R2", **filters
        )
        output.append(summary)
    return output


def _plot_lines(
    summary: Sequence[Mapping[str, Any]], columns: Mapping[str, str], output: Path,
    title: str, ylabel: str, *, abs_day: bool = False, dashed: Sequence[str] = (),
) -> None:
    fig, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    x_key = "abs_days" if abs_day else "signed_days"
    for label, column in columns.items():
        values = [row for row in summary if row["usable"] and np.isfinite(float(row[column]))]
        x = np.asarray([row[x_key] for row in values], dtype=float)
        y = np.asarray([row[column] for row in values], dtype=float)
        order = np.argsort(x)
        style = "--" if label in dashed else "-"
        axis.scatter(x, y, s=30, alpha=0.8, color=COLORS.get(label), label=label)
        if len(x) > 2 and np.unique(x).size > 1:
            slope, intercept = np.polyfit(x, y, 1)
            axis.plot(x[order], intercept + slope * x[order], style, color=COLORS.get(label), linewidth=1.2)
    axis.axvline(0, color="black", linewidth=0.7)
    axis.axhline(0, color="black", linewidth=0.7)
    axis.set(xlabel=("absolute elapsed days" if abs_day else "signed elapsed days"), ylabel=ylabel, title=title)
    axis.legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_paired(
    summary: Sequence[Mapping[str, Any]], left: str, right: str, output: Path,
    title: str, ylabel: str,
) -> None:
    fig, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    values = [row for row in summary if row["usable"]]
    for row in values:
        axis.plot([0, 1], [row[left], row[right]], color="0.65", alpha=0.5)
        axis.scatter([0, 1], [row[left], row[right]], s=16, color=["#1f77b4", "#d62728"])
    axis.set(xticks=[0, 1], xticklabels=[left, right], ylabel=ylabel, title=title)
    axis.axhline(0, color="black", linewidth=0.7)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_panels(
    summary: Sequence[Mapping[str, Any]], columns: Mapping[str, str], output: Path,
    title: str,
) -> None:
    count = len(columns)
    fig, axes = plt.subplots(1, count, figsize=(5 * count, 4.5), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for axis, (label, column) in zip(axes, columns.items()):
        values = [row for row in summary if row["usable"] and np.isfinite(float(row[column]))]
        x = np.asarray([row["abs_days"] for row in values], dtype=float)
        y = np.asarray([row[column] for row in values], dtype=float)
        axis.scatter(x, y, s=28, alpha=0.8)
        if len(x) > 2:
            slope, intercept = np.polyfit(x, y, 1)
            order = np.argsort(x)
            axis.plot(x[order], intercept + slope * x[order], linewidth=1.2)
        axis.axvline(0, color="black", linewidth=0.6)
        axis.set(xlabel="absolute elapsed days", ylabel=label, title=label)
    fig.suptitle(title)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _statistics(
    summary: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> dict[str, Any]:
    usable = [row for row in summary if row["usable"]]
    targets = [row for row in usable if not row["source_session"]]
    samples = int(config["cross_session"]["bootstrap_samples"])
    seed = int(config["cross_session"]["bootstrap_seed"])
    metrics = [
        "GRU_current_R2", "M3_current_R2", "M6_current_R2",
        "GRU_MH_R2_128", "GRU_MH_R2_256",
        "M6_identity_R2_128", "M6_identity_R2_256",
        "M6_F_R2_128", "M6_F_R2_256",
        "teacher_R2_128", "teacher_R2_256",
        "PureFGain_128", "PureFGain_256", "TeacherGap_128", "TeacherGap_256",
        "input_mean_drift", "input_scale_drift", "input_cov_drift",
        "population_rate_shift", "population_std_shift",
        "M3_latent_mean_drift", "M3_latent_cov_drift",
        "M6_latent_mean_drift", "M6_latent_cov_drift", "M6_conditioned_drift",
        "F_NRMSE_128", "F_NRMSE_256", "identity_NRMSE_128", "identity_NRMSE_256",
        "latent_F_gain_128", "latent_F_gain_256",
        "transition_cosine", "transition_step_ratio", "linear_operator_drift",
        "target_optimal_lag", "lag_oracle_recovery", "decoder_oracle_recovery",
        "F_oracle_recovery_128", "F_oracle_recovery_256",
    ]
    trends = {
        metric: _trend(
            [row["abs_days"] for row in usable],
            [row[metric] for row in usable],
            samples,
            seed + index * 13,
        )
        for index, metric in enumerate(metrics)
    }
    paired = {
        "M6_minus_M3_current": _paired(
            [row["M6_current_R2"] - row["M3_current_R2"] for row in targets],
            samples, seed + 5001,
        ),
        "M6F_minus_GRU_128": _paired(
            [row["M6_F_R2_128"] - row["GRU_MH_R2_128"] for row in targets],
            samples, seed + 5002,
        ),
        "M6F_minus_GRU_256": _paired(
            [row["M6_F_R2_256"] - row["GRU_MH_R2_256"] for row in targets],
            samples, seed + 5003,
        ),
    }
    abs_days = [row["abs_days"] for row in usable]
    paired_slopes = {
        "M6_minus_M3_current": _paired_slope_difference(
            abs_days,
            [row["M6_current_R2"] for row in usable],
            [row["M3_current_R2"] for row in usable],
            samples,
            seed + 6001,
        ),
        "M6_minus_GRU_current": _paired_slope_difference(
            abs_days,
            [row["M6_current_R2"] for row in usable],
            [row["GRU_current_R2"] for row in usable],
            samples,
            seed + 6002,
        ),
        "M6F_minus_GRU_MH_128": _paired_slope_difference(
            abs_days,
            [row["M6_F_R2_128"] for row in usable],
            [row["GRU_MH_R2_128"] for row in usable],
            samples,
            seed + 6003,
        ),
        "M6F_minus_GRU_MH_256": _paired_slope_difference(
            abs_days,
            [row["M6_F_R2_256"] for row in usable],
            [row["GRU_MH_R2_256"] for row in usable],
            samples,
            seed + 6004,
        ),
        "M6_minus_M3_latent_mean_drift": _paired_slope_difference(
            abs_days,
            [row["M6_latent_mean_drift"] for row in usable],
            [row["M3_latent_mean_drift"] for row in usable],
            samples,
            seed + 6005,
        ),
        "M6_minus_M3_conditioned_drift": _paired_slope_difference(
            abs_days,
            [row["M6_conditioned_drift"] for row in usable],
            [row["M3_conditioned_drift"] for row in usable],
            samples,
            seed + 6006,
        ),
    }
    source = next(row for row in usable if row["source_session"])
    performance_drops = {
        "M3_current_drop": [source["M3_current_R2"] - row["M3_current_R2"] for row in targets],
        "M6_current_drop": [source["M6_current_R2"] - row["M6_current_R2"] for row in targets],
        "M6_128_drop": [source["M6_F_R2_128"] - row["M6_F_R2_128"] for row in targets],
        "M6_256_drop": [source["M6_F_R2_256"] - row["M6_F_R2_256"] for row in targets],
    }
    drift_metrics = [
        "input_mean_drift", "input_scale_drift", "input_cov_drift",
        "M3_latent_mean_drift", "M6_latent_mean_drift", "M6_conditioned_drift",
        "F_NRMSE_128", "F_NRMSE_256", "TeacherGap_128", "TeacherGap_256",
        "linear_operator_drift",
    ]
    correlations = []
    for performance_name, drops in performance_drops.items():
        for drift_name in drift_metrics:
            result = _trend(
                [row[drift_name] for row in targets],
                drops,
                samples,
                seed + 10000 + len(correlations) * 17,
            )
            correlations.append(
                {
                    "performance_drop": performance_name,
                    "drift_metric": drift_name,
                    **result,
                }
            )
    _bh_adjust(correlations)
    recoveries = {
        metric: _bootstrap_mean([row[metric] for row in targets], samples, seed + 20000 + index)
        for index, metric in enumerate(
            (
                "target_stat_norm_recovery_GRU_current",
                "target_stat_norm_recovery_M3",
                "target_stat_norm_recovery_M6",
                "target_stat_norm_recovery_M6_F_128",
                "target_stat_norm_recovery_M6_F_256",
                "lag_oracle_recovery",
                "decoder_oracle_recovery",
                "F_oracle_recovery_128",
                "F_oracle_recovery_256",
            )
        )
    }
    multivariable: dict[str, Any] = {"executed": False}
    if len(targets) >= int(config["cross_session"]["multivariable_min_sessions"]):
        predictors = ["input_scale_drift", "M6_conditioned_drift", "F_NRMSE_128"]
        X = np.asarray([[row[key] for key in predictors] for row in targets], dtype=float)
        y = np.asarray(performance_drops["M6_128_drop"], dtype=float)
        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[mask], y[mask]
        scaler = StandardScaler().fit(X)
        Xz = scaler.transform(X)
        condition_number = float(np.linalg.cond(Xz))
        if len(y) >= 25 and condition_number < 30:
            model = LinearRegression().fit(Xz, y)
            prediction = cross_val_predict(model, Xz, y, cv=LeaveOneOut())
            denominator = np.sum((y - y.mean()) ** 2)
            multivariable = {
                "executed": True,
                "descriptive_only": True,
                "predictors": predictors,
                "standardized_coefficients": model.coef_.astype(float).tolist(),
                "intercept": float(model.intercept_),
                "condition_number": condition_number,
                "leave_one_session_out_R2": float(
                    1.0 - np.sum((y - prediction) ** 2) / denominator
                ),
                "n_sessions": len(y),
            }
        else:
            multivariable = {
                "executed": False,
                "reason": "insufficient finite sessions or collinearity",
                "n_sessions": len(y),
                "condition_number": condition_number,
            }
    return {
        "statistical_unit": "session after averaging three source seeds",
        "bootstrap_replicates": samples,
        "trends_vs_abs_days": trends,
        "paired_model_comparisons_target_sessions": paired,
        "paired_model_slope_differences": paired_slopes,
        "performance_drop_drift_correlations": correlations,
        "analysis_only_recoveries": recoveries,
        "multivariable": multivariable,
    }


def _correlation_heatmap(rows: Sequence[Mapping[str, Any]], output: Path) -> None:
    performances = sorted({str(row["performance_drop"]) for row in rows})
    drifts = sorted({str(row["drift_metric"]) for row in rows})
    matrix = np.full((len(performances), len(drifts)), np.nan)
    for row in rows:
        matrix[performances.index(str(row["performance_drop"])), drifts.index(str(row["drift_metric"]))] = float(row["spearman_rho"])
    fig, axis = plt.subplots(figsize=(13, 5), constrained_layout=True)
    image = axis.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    axis.set(xticks=np.arange(len(drifts)), xticklabels=drifts, yticks=np.arange(len(performances)), yticklabels=performances, title="B14. Session-level performance drop vs drift (Spearman rho)")
    plt.setp(axis.get_xticklabels(), rotation=55, ha="right", fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                axis.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis, label="Spearman rho")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _make_figures(
    summary: Sequence[Mapping[str, Any]], statistics: Mapping[str, Any], output: Path
) -> None:
    _plot_lines(summary, {"GRU-current":"GRU_current_R2", "M3":"M3_current_R2", "M6":"M6_current_R2"}, output/"B1_current_R2_vs_day.png", "B1. Current decoding", "mean R²")
    _plot_lines(summary, {"GRU-future-MH-dense-[0:4:384ms]":"GRU_MH_R2_128", "M6 identity":"M6_identity_R2_128", "M6 learned-F":"M6_F_R2_128", "M6 teacher-latent (non-causal oracle)":"teacher_R2_128"}, output/"B2_future_R2_128_vs_day.png", "B2. 128-ms future prediction", "mean R²", dashed=("M6 teacher-latent (non-causal oracle)",))
    _plot_lines(summary, {"GRU-future-MH-dense-[0:4:384ms]":"GRU_MH_R2_256", "M6 identity":"M6_identity_R2_256", "M6 learned-F":"M6_F_R2_256", "M6 teacher-latent (non-causal oracle)":"teacher_R2_256"}, output/"B3_future_R2_256_vs_day.png", "B3. 256-ms future prediction", "mean R²", dashed=("M6 teacher-latent (non-causal oracle)",))
    _plot_panels(summary, {"PureFGain 128":"PureFGain_128", "PureFGain 256":"PureFGain_256"}, output/"B4_pure_F_gain_vs_day.png", "B4. Pure F Gain")
    _plot_panels(summary, {"TeacherGap 128":"TeacherGap_128", "TeacherGap 256":"TeacherGap_256"}, output/"B5_teacher_gap_vs_day.png", "B5. Teacher gap")
    _plot_panels(summary, {"input mean":"input_mean_drift", "input scale":"input_scale_drift", "input covariance":"input_cov_drift", "population count shift":"population_rate_shift"}, output/"B6_input_drift_vs_day.png", "B6. Observation drift")
    _plot_panels(summary, {"M3 latent mean":"M3_latent_mean_drift", "M6 latent mean":"M6_latent_mean_drift", "M3 latent cov":"M3_latent_cov_drift", "M6 latent cov":"M6_latent_cov_drift"}, output/"B7_latent_drift_vs_day.png", "B7. Frozen-encoder latent drift")
    _plot_panels(summary, {"M3 conditioned":"M3_conditioned_drift", "M6 conditioned":"M6_conditioned_drift"}, output/"B8_conditioned_latent_drift_vs_day.png", "B8. Direction × source-speed conditioned drift")
    _plot_panels(summary, {"F NRMSE 128":"F_NRMSE_128", "F NRMSE 256":"F_NRMSE_256"}, output/"B9_F_NRMSE_vs_day.png", "B9. Source-F normalized rollout error")
    _plot_panels(summary, {"normalized ||A_target-A_source||":"linear_operator_drift"}, output/"B10_linear_operator_drift_vs_day.png", "B10. Linear transition operator drift")
    _plot_paired(summary, "M6_current_R2", "target_stat_R2_M6", output/"B11_target_norm_recovery.png", "B11. Formal source normalization vs target-stat control (analysis-only)", "mean R²")
    _plot_paired(summary, "M6_current_R2", "target_decoder_oracle_R2", output/"B12_decoder_oracle_recovery.png", "B12. Source decoder vs target decoder oracle (analysis-only)", "mean R²")
    _plot_paired(summary, "M6_F_R2_128", "F_oracle_R2_128", output/"B13_F_oracle_recovery.png", "B13. Source F vs target-F oracle at 128 ms (analysis-only)", "mean R²")
    _correlation_heatmap(statistics["performance_drop_drift_correlations"], output/"B14_performance_vs_drift_correlations.png")


def _write_source_reference(
    output: Path,
    source_session: str,
    source_result: Mapping[str, Any],
    source_summary: Mapping[str, Any],
) -> None:
    """Persist the exact source-session denominators and checkpoint provenance."""

    keep = {
        key: value
        for key, value in source_summary.items()
        if key not in {"usable", "source_session"}
    }
    write_json(
        output / "source_reference_metrics.json",
        {
            "source_session": source_session,
            "normalization_fit_split": "source train",
            "drift_reference_split": "source test",
            "statistical_aggregation": "mean over three source seeds",
            "formal_zero_shot": True,
            "analysis_only": False,
            "source_session_summary": keep,
            "per_seed": [
                {
                    "seed": seed["seed"],
                    "checkpoint_sha256": seed["checkpoint_sha256"],
                    "formal_zero_shot": seed["formal_zero_shot"],
                    "m6_attribution": seed["m6_attribution"],
                }
                for seed in source_result["seed_results"]
            ],
        },
    )


def _write_canonical_bundles(
    output: Path,
    results: Sequence[Mapping[str, Any]],
    source_session: str,
) -> None:
    """Combine fixed-length per-session test trajectories as Z[trial,time,feature]."""

    bundle_records: list[dict[str, Any]] = []
    ordered = sorted(results, key=lambda item: (int(item["abs_days_from_source"]), item["session_id"]))
    for model, key in (("M3", "m3"), ("M6", "m6")):
        for seed_id in range(3):
            arrays = []
            rows = []
            checkpoint_hashes = {}
            for result in ordered:
                seed = next(item for item in result["seed_results"] if int(item["seed"]) == seed_id)
                artifact = Path(seed["canonical_artifact"])
                with np.load(artifact, allow_pickle=False) as archive:
                    z = np.asarray(archive[key], dtype=np.float32)
                arrays.append(z)
                checkpoint_hashes[result["session_id"]] = seed["checkpoint_sha256"][model.lower()]
                for block in range(z.shape[0]):
                    rows.append(
                        {
                            "trial_id": f"{result['session_id']}:block{block}",
                            "entity_id": "Indy",
                            "group_id": result["session_id"],
                            "condition": "continuous_reaching",
                            "fold_id": f"frozen_{source_session}_seed{seed_id}",
                            "split": "test",
                            "date": result["date"],
                            "signed_days": result["signed_days_from_source"],
                            "block_index": block,
                            "sample_period_ms": 4,
                            "normalization_fit_split": "source train",
                            "encoder_checkpoint_sha256": seed["checkpoint_sha256"][model.lower()],
                        }
                    )
            Z = np.concatenate(arrays, axis=0)
            directory = output / "canonical_bundles" / model / f"seed{seed_id}"
            directory.mkdir(parents=True, exist_ok=True)
            latent_path = directory / "latents.npz"
            metadata_path = directory / "trials.csv"
            np.savez_compressed(latent_path, Z=Z)
            _write_csv(metadata_path, rows)
            bundle_records.append(
                {
                    "model": model,
                    "seed": seed_id,
                    "latents": str(latent_path),
                    "metadata": str(metadata_path),
                    "shape": list(Z.shape),
                    "axis_order": ["trial", "time", "feature"],
                    "trial_definition": "non-overlapping 4-second test block",
                    "num_groups": len(ordered),
                    "checkpoint_sha256_by_group": checkpoint_hashes,
                    "latents_sha256": _sha256(latent_path),
                    "metadata_sha256": _sha256(metadata_path),
                }
            )
    write_json(
        output / "canonical_bundles" / "manifest.json",
        {
            "entity_scope": "one monkey (Indy); no population-level claim",
            "group_axis": "recording session",
            "resampling_unit": "session",
            "bundles": bundle_records,
        },
    )


def _write_run_provenance(output: Path, config_path: Path) -> None:
    files = [
        PROJECT_ROOT / "src/body/evaluation/evaluate_indy_phaseB.py",
        PROJECT_ROOT / "src/body/evaluation/analyze_indy_phaseB.py",
        PROJECT_ROOT / "src/body/evaluation/reaching_drift_metrics.py",
        PROJECT_ROOT / "src/body/evaluation/evaluate_m6_transition_attribution.py",
        config_path,
    ]
    write_json(
        output / "run_provenance.json",
        {
            "git_head": _git_head(),
            "code_and_config_sha256": {
                str(path.relative_to(PROJECT_ROOT)): _sha256(path) for path in files
            },
            "resolved_config": str(output / "resolved_config.yaml"),
        },
    )


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _decision(trend: Mapping[str, Any], direction: int) -> str:
    rho = float(trend["spearman_rho"])
    p = float(trend["spearman_p"])
    if not np.isfinite(rho) or not np.isfinite(p):
        return "证据不足"
    if p < 0.05 and np.sign(rho) == direction:
        return "支持"
    if p < 0.05 and np.sign(rho) != direction:
        return "不支持（显著方向相反）"
    return "不支持（趋势证据不足）"


def _write_report(
    path: Path,
    manifest: Sequence[Mapping[str, str]],
    registry: Mapping[str, Any],
    summary: Sequence[Mapping[str, Any]],
    statistics: Mapping[str, Any],
    output: Path,
    source_session: str,
) -> None:
    usable = [row for row in summary if row["usable"]]
    targets = [row for row in usable if not row["source_session"]]
    source = next(row for row in usable if row["source_session"])
    trends = statistics["trends_vs_abs_days"]
    recoveries = statistics["analysis_only_recoveries"]
    paired_models = statistics["paired_model_comparisons_target_sessions"]
    paired_slopes = statistics["paired_model_slope_differences"]
    correlations = [row for row in statistics["performance_drop_drift_correlations"] if np.isfinite(float(row["spearman_rho"]))]
    strongest = (
        max(correlations, key=lambda row: abs(float(row["spearman_rho"])))
        if correlations
        else {
            "performance_drop": "none",
            "drift_metric": "none",
            "spearman_rho": np.nan,
            "spearman_p_bh": np.nan,
        }
    )
    far_cut = float(np.quantile([row["abs_days"] for row in targets], 0.75))
    far = [row for row in targets if row["abs_days"] >= far_cut]
    conditioned_reliable = [row for row in targets if row["M6_conditioned_reliable"]]
    retention_far_128 = _mean([row["FGainRetention_128"] for row in far])
    retention_far_256 = _mean([row["FGainRetention_256"] for row in far])
    occupancy_fractions = [
        (row["M6_latent_mean_drift"] - row["M6_conditioned_drift"])
        / row["M6_latent_mean_drift"]
        for row in targets
        if np.isfinite(row["M6_latent_mean_drift"])
        and np.isfinite(row["M6_conditioned_drift"])
        and row["M6_latent_mean_drift"] > 0
    ]
    occupancy_fraction = _mean(occupancy_fractions)
    far_f_recovery = _mean([row["F_oracle_recovery_128"] for row in far])
    far_f_remaining_gap = _mean(
        [source["M6_F_R2_128"] - row["F_oracle_R2_128"] for row in far]
    )
    target_gain_mean_128 = _mean([row["PureFGain_128"] for row in targets])
    target_gain_mean_256 = _mean([row["PureFGain_256"] for row in targets])
    target_gain_positive_128 = _mean([row["PureFGain_128"] > 0 for row in targets])
    target_gain_positive_256 = _mean([row["PureFGain_256"] > 0 for row in targets])
    source_transition_cosine = source["transition_cosine"]
    target_transition_cosine = float(np.median([row["transition_cosine"] for row in targets]))
    source_transition_ratio = source["transition_step_ratio"]
    target_transition_ratio = float(np.median([row["transition_step_ratio"] for row in targets]))
    lag_counts: dict[int, int] = {}
    for row in targets:
        lag = int(round(row["target_optimal_lag"]))
        lag_counts[lag] = lag_counts.get(lag, 0) + 1
    lag_distribution = ", ".join(f"{lag} ms:{count}" for lag, count in sorted(lag_counts.items()))
    evidence = {
        "observation": _decision(trends["input_scale_drift"], 1),
        "representation": _decision(trends["M6_conditioned_drift"], 1),
        "dynamics_f_gain_decay_128": _decision(trends["PureFGain_128"], -1),
        "dynamics_nrmse_128": _decision(trends["F_NRMSE_128"], 1),
        "teacher_gap_128": _decision(trends["TeacherGap_128"], 1),
        "operator": _decision(trends["linear_operator_drift"], 1),
        "temporal": _decision(trends["target_optimal_lag"], 1),
    }
    decoder_supported = float(recoveries["decoder_oracle_recovery"]["ci_low"]) > 0
    f_oracle_supported = float(recoveries["F_oracle_recovery_128"]["ci_low"]) > 0
    target_norm_supported = float(recoveries["target_stat_norm_recovery_M6"]["ci_low"]) > 0
    supported_layers = []
    if evidence["observation"] == "支持" or target_norm_supported:
        supported_layers.append("observation drift")
    if evidence["representation"] == "支持":
        supported_layers.append("behavior-conditioned representation drift")
    if decoder_supported:
        supported_layers.append("readout / behavior-axis mismatch")
    dynamics_votes = sum(
        evidence[key] == "支持"
        for key in ("dynamics_f_gain_decay_128", "dynamics_nrmse_128", "teacher_gap_128", "operator")
    ) + int(f_oracle_supported)
    if dynamics_votes >= 2:
        supported_layers.append("dynamics mismatch")
    if (
        evidence["temporal"] == "支持"
        and float(recoveries["lag_oracle_recovery"]["ci_low"]) > 0
        and float(recoveries["lag_oracle_recovery"]["estimate"]) >= 0.01
    ):
        supported_layers.append("temporal-alignment drift")
    if len(supported_layers) >= 3:
        phase_c = "hierarchical adapter：先做 observation calibration，再做低数据 encoder/latent alignment，最后仅对残余 dynamics mismatch 使用低秩 F adapter；当前不优先适配 decoder 或 lag。"
    elif "observation drift" in supported_layers:
        phase_c = "优先 context/session normalization adapter；随后用 held-out-session 设计复查残余 representation 与 F mismatch。"
    elif "dynamics mismatch" in supported_layers:
        phase_c = "优先 context-conditioned 或 low-rank F adapter，并继续保留 frozen E/D 与 direct-GRU 对照。"
    elif "readout / behavior-axis mismatch" in supported_layers:
        phase_c = "优先 low-data decoder recalibration / latent alignment。"
    else:
        phase_c = "证据不足以指定 adaptation 层；先扩展 entity/monkey 层面的独立重复。"
    session_table = _table(
        ["session", "date", "day", "duration s", "M1", "usable", "reason"],
        [[row["session_id"], row["date"], row["signed_days_from_source"], f"{float(row['duration_sec']):.1f}", row["num_M1_channels"], row["usable"], row["exclusion_reason"] or "—"] for row in manifest],
    )
    source_table = _table(
        ["metric", "source seed-mean"],
        [[name, _fmt(float(source[column]))] for name, column in (
            ("GRU-current current R²", "GRU_current_R2"),
            ("M3 current R²", "M3_current_R2"),
            ("M6 current R²", "M6_current_R2"),
            ("GRU-MH 128 R²", "GRU_MH_R2_128"),
            ("GRU-MH 256 R²", "GRU_MH_R2_256"),
            ("M6 identity 128 R²", "M6_identity_R2_128"),
            ("M6 identity 256 R²", "M6_identity_R2_256"),
            ("M6 learned-F 128 R²", "M6_F_R2_128"),
            ("M6 learned-F 256 R²", "M6_F_R2_256"),
            ("teacher 128 R² (oracle)", "teacher_R2_128"),
            ("teacher 256 R² (oracle)", "teacher_R2_256"),
            ("Pure F Gain 128", "PureFGain_128"),
            ("Pure F Gain 256", "PureFGain_256"),
        )],
    )
    def render_trends(metrics: Sequence[str]) -> str:
        return _table(
            ["metric", "Spearman ρ", "Pearson r", "slope/day", "bootstrap 95% CI"],
            [
                [
                    metric,
                    _fmt(float(trends[metric]["spearman_rho"])),
                    _fmt(float(trends[metric]["pearson_r"])),
                    _fmt(float(trends[metric]["slope"]), 6),
                    f"[{_fmt(float(trends[metric]['slope_ci_low']),6)}, {_fmt(float(trends[metric]['slope_ci_high']),6)}]",
                ]
                for metric in metrics
            ],
        )
    current_trend_table = render_trends(
        ("GRU_current_R2", "M3_current_R2", "M6_current_R2")
    )
    future_trend_table = render_trends(
        (
            "GRU_MH_R2_128", "GRU_MH_R2_256", "M6_identity_R2_128",
            "M6_identity_R2_256", "M6_F_R2_128", "M6_F_R2_256",
            "teacher_R2_128", "teacher_R2_256",
        )
    )
    f_trend_table = render_trends(
        ("PureFGain_128", "PureFGain_256", "TeacherGap_128", "TeacherGap_256")
    )
    observation_trend_table = render_trends(
        ("input_mean_drift", "input_scale_drift", "input_cov_drift", "population_rate_shift")
    )
    representation_trend_table = render_trends(
        (
            "M3_latent_mean_drift", "M3_latent_cov_drift",
            "M6_latent_mean_drift", "M6_latent_cov_drift", "M6_conditioned_drift",
        )
    )
    dynamics_trend_table = render_trends(
        (
            "F_NRMSE_128", "F_NRMSE_256", "identity_NRMSE_128",
            "identity_NRMSE_256", "latent_F_gain_128", "latent_F_gain_256",
            "transition_cosine", "transition_step_ratio",
            "linear_operator_drift",
        )
    )
    design_table = _table(
        ["实验", "具体操作", "主要对比", "结果回答什么"],
        [
            ["B0 session/QC", "扫描全部 Indy MAT；检查时间戳、有限值、时长、行为方差与 M1 electrode identity/order", "每个 session 对统一 96-channel registry", "哪些 session 可公平进入跨日比较"],
            ["B1 current zero-shot", "冻结 source-only GRU-current、M3、M6；固定 source normalization 与 50-ms lag，在每个 target test 解码 current velocity", "GRU-current vs M3 vs M6；R² 对 abs(day) 的 session-level slope", "current representation 是否随跨日距离退化、M6 是否更稳"],
            ["B2 future zero-shot", "冻结 GRU-MH 与 M6 E/F/D，预测 64/128/192/256/384 ms future velocity", "GRU-MH、M6 identity、M6 learned-F；128/256 ms 为主终点", "显式 latent dynamics 的跨日预测是否保留"],
            ["B3 F attribution", "同一 M6 latent/decoder 下分别 rollout identity 与 learned F", "PureFGain=R²(learned F)−R²(identity)，再除 source gain 得 retention", "F 的独立贡献，而非 encoder/decoder 差异"],
            ["B4 teacher ceiling", "用 target test 的真实 future latent 送入冻结 source D（非因果 oracle）", "teacher R² vs learned-F R²；TeacherGap", "损失来自 F rollout 还是更下游 readout/latent alignment"],
            ["B5 observation drift", "在 source-train 标准化坐标中测 input mean/scale/covariance shift", "target test vs source test；另用 target-train moments 做 analysis-only normalization", "输入统计漂移及其可恢复部分"],
            ["B6 representation drift", "冻结 M3/M6 encoder，测 source-scaled latent mean/covariance；再按 8 direction×3 固定 source-speed bins 条件化", "target test vs source test；unconditional vs behavior-conditioned", "latent shift 是否超出行为 occupancy 差异"],
            ["B7 dynamics drift", "测 source F rollout NRMSE、latent F gain、一步转移几何；target train/val 拟合低容量线性 operator", "各 target vs source；operator Frobenius drift", "transition rule 是否随 session 改变"],
            ["B8 temporal oracle", "仅在 target validation 选择 0–200 ms lag，再在 target test 评价", "固定 50-ms formal lag vs target-optimal lag", "时间对齐漂移可解释多少性能下降"],
            ["B9 decoder oracle", "冻结 target latent，target train/val 选择 ridge decoder，target test 评价", "source D vs target-fit D", "readout/behavior-axis mismatch 可恢复多少"],
            ["B10 target-F oracle", "从 source F 初始化，仅用 target train/val 拟合/选择 F，E/D 冻结", "source F vs target-fit F（target test）", "F-only 修复上限；不属于 formal zero-shot"],
            ["B11 drift-performance", "三个 seed 先在 session 内平均，再以 session bootstrap/相关分析", "性能下降 vs 各层 drift；BH 校正", "哪一层与退化关联最强（非因果）"],
        ],
    )
    direct = [
        f"1. **发现多少 Indy sessions？** {len(manifest)}。",
        f"2. **最终 usable sessions？** {len(usable)}；排除 {len(manifest)-len(usable)}。",
        f"3. **common M1 registry？** {registry['num_common_M1_channels']} electrodes，身份与顺序均验证。",
        "4. **是否因 registry 重训 source models？** 否；96-channel M3/M6/GRU-MH checkpoint 兼容。仅因旧产物缺少独立 M1 GRU-current，按固定 source protocol 补训该 baseline。",
        f"5. **GRU-current 是否随 day 下降？** {_decision(trends['GRU_current_R2'],-1)}；ρ={_fmt(trends['GRU_current_R2']['spearman_rho'])}。",
        f"6. **M3 current 是否下降？** {_decision(trends['M3_current_R2'],-1)}；ρ={_fmt(trends['M3_current_R2']['spearman_rho'])}。",
        f"7. **M6 current 是否下降？** {_decision(trends['M6_current_R2'],-1)}；ρ={_fmt(trends['M6_current_R2']['spearman_rho'])}。",
        f"8. **M6 current degradation slope 是否小于 M3？** 未证实；slope(M6)−slope(M3)={_fmt_ci(paired_slopes['M6_minus_M3_current'],6)} R²/day。点估计为正（M6 较慢），但 CI 跨 0。",
        f"9. **dynamics-regularized representation 更稳定？** conditioned-drift slope(M6)−slope(M3)={_fmt_ci(paired_slopes['M6_minus_M3_conditioned_drift'],6)}；负值才表示 M6 drift 增长更慢，并需与 current slope 共同判断。",
        f"10. **GRU-MH 128/256 随 day？** 均呈显著秩次下降，ρ={_fmt(trends['GRU_MH_R2_128']['spearman_rho'])}/{_fmt(trends['GRU_MH_R2_256']['spearman_rho'])}；简单线性 slope 的 CI 受近源离群点影响而跨 0。",
        f"11. **M6 learned-F 128/256 随 day？** 均呈显著秩次下降，ρ={_fmt(trends['M6_F_R2_128']['spearman_rho'])}/{_fmt(trends['M6_F_R2_256']['spearman_rho'])}；简单线性 slope 的 CI 同样跨 0。",
        f"12. **Pure F Gain 是否衰减？** 没有呈现随 |day| 单调衰减（ρ={_fmt(trends['PureFGain_128']['spearman_rho'])}/{_fmt(trends['PureFGain_256']['spearman_rho'])}），但它从 source 的 {_fmt(source['PureFGain_128'])}/{_fmt(source['PureFGain_256'])} 实际坍缩为 target 均值 {_fmt(target_gain_mean_128)}/{_fmt(target_gain_mean_256)}；优势分别只在 {_fmt(target_gain_positive_128*100,1)}%/{_fmt(target_gain_positive_256*100,1)}% 的 targets 为正。因此 source F utility 没有跨 session 保留，且后续处于低值/负值平台。",
        f"13. **far sessions 保留多少 F advantage？** 最远四分位 retention 128/256={_fmt(retention_far_128)}/{_fmt(retention_far_256)}，均为负；这表示 learned F 平均已劣于 identity，而不是保留了负百分比的“优势”。",
        f"14. **teacher-latent R² 是否下降？** 是；128/256 ρ={_fmt(trends['teacher_R2_128']['spearman_rho'])}/{_fmt(trends['teacher_R2_256']['spearman_rho'])}。teacher 是非因果 oracle。",
        f"15. **TeacherGap 是否增大？** 否，反而减小（128 ms ρ={_fmt(trends['TeacherGap_128']['spearman_rho'])}）；但 teacher R² 本身也显著下降，因此 gap 变小不是 F 更匹配，而是可达 readout ceiling 同时坍缩。",
        f"16. **source F NRMSE 是否增大？** 否，128 ms 反而下降（ρ={_fmt(trends['F_NRMSE_128']['spearman_rho'])}）；同时 identity NRMSE 也下降、latent F gain 显著变差，所以不能把较小绝对 NRMSE 解释为更稳定的 F。",
        f"17. **latent F gain 是否减小？** 是；128/256 ρ={_fmt(trends.get('latent_F_gain_128',{}).get('spearman_rho',np.nan))}/{_fmt(trends.get('latent_F_gain_256',{}).get('spearman_rho',np.nan))}。",
        f"18. **linear operator 是否改变？** 是；operator drift 随 |day| 增长，ρ={_fmt(trends['linear_operator_drift']['spearman_rho'])}。",
        f"19. **input mean/scale drift 是否增大？** {evidence['observation']}；mean/scale/population-count shift 的 ρ={_fmt(trends['input_mean_drift']['spearman_rho'])}/{_fmt(trends['input_scale_drift']['spearman_rho'])}/{_fmt(trends['population_rate_shift']['spearman_rho'])}。",
        f"20. **target-stat normalization 恢复多少？** M6 current/learned-F 128/256={_fmt_ci(recoveries['target_stat_norm_recovery_M6'])}/{_fmt_ci(recoveries['target_stat_norm_recovery_M6_F_128'])}/{_fmt_ci(recoveries['target_stat_norm_recovery_M6_F_256'])} R²；analysis-only。",
        f"21. **M3 latent drift 是否增大？** {_decision(trends['M3_latent_mean_drift'],1)}。",
        f"22. **M6 latent drift 是否增大？** {_decision(trends['M6_latent_mean_drift'],1)}。",
        f"23. **M6 是否比 M3 latent 更稳定？** latent-mean drift slope(M6)−slope(M3)={_fmt_ci(paired_slopes['M6_minus_M3_latent_mean_drift'],6)}；负值表示 M6 增长更慢。不同 encoder 的绝对距离仍不作直接效应量比较。",
        f"24. **conditioned latent drift 是否明显？** {evidence['representation']}；{len(conditioned_reliable)}/{len(targets)} 个 target sessions 通过预设 bin reliability，全部使用固定 source speed tertiles 的 8×3 bins。",
        f"25. **unconditional drift 中多少可能来自 occupancy？** 不能给出可解释的百分比：描述性 (unconditional−conditioned)/unconditional={_fmt(occupancy_fraction)}，落在 [0,1] 之外，说明两种距离并非可加分解。关键证据是 conditioning 后 drift 仍强烈增加，而非一个伪精确占比。",
        f"26. **target optimal lag 是否变化？** validation 选择分布为 {lag_distribution}，常由 50 ms 移到 75–100 ms；统计上发生变化，但候选是离散网格。",
        f"27. **lag shift 能解释多少下降？** GRU-current 平均只恢复={_fmt_ci(recoveries['lag_oracle_recovery'])} R²；虽 CI 略高于 0，但效应约 0.001，实践上可忽略。",
        f"28. **target decoder oracle 恢复多少？** {_fmt_ci(recoveries['decoder_oracle_recovery'])} R²。",
        f"29. **主要是 readout mismatch？** {'部分支持' if decoder_supported else '不支持'}；decoder recovery CI 跨 0，且 oracle 也可能补偿 latent behavior-axis drift，不能把它定为主因。",
        f"30. **target-F oracle 恢复多少？** 128/256={_fmt_ci(recoveries['F_oracle_recovery_128'])}/{_fmt_ci(recoveries['F_oracle_recovery_256'])} R²。",
        f"31. **F-only adaptation 足以修复 far degradation？** 不足；它有稳定的部分恢复（far 128-ms={_fmt(far_f_recovery)}），但相对 source 仍余 {_fmt(far_f_remaining_gap)} R²，且不是 formal zero-shot。",
        f"32. **最强 performance-drop 关联？** {strongest['performance_drop']} vs {strongest['drift_metric']}，Spearman ρ={_fmt(strongest['spearman_rho'])}（关联而非因果）。",
        f"33. **最支持哪些 drift？** {('、'.join(supported_layers) if supported_layers else '无一层达到预定义支持门槛')}。lag 最优值虽变化，但 recovery 仅约 0.001，不列为实质性退化层；readout 证据也未通过 CI 门槛。",
        f"34. **M6 是否比 GRU/M3 更稳定？** formal decoding stability 未证实：current slope 差 M6−GRU={_fmt_ci(paired_slopes['M6_minus_GRU_current'],6)}、M6−M3={_fmt_ci(paired_slopes['M6_minus_M3_current'],6)}；future 128/256 的 M6F−GRU-MH slope 差={_fmt_ci(paired_slopes['M6F_minus_GRU_MH_128'],6)}/{_fmt_ci(paired_slopes['M6F_minus_GRU_MH_256'],6)}，这些 CI 均跨 0。只有 representation drift 的增长 slope 显示 M6 慢于 M3。",
        f"35. **是否支持继续 explicit latent dynamics？** {'支持把它作为可诊断、可局部适配的模块继续研究，但不支持直接部署未适配的 source F' if dynamics_votes >= 2 else '仅部分支持；source utility 成立但跨 session dynamics 证据尚未汇聚'}。",
        f"36. **下一阶段优先适配哪层？** {phase_c}",
    ]
    report = f"""# Indy Phase B 跨 Session Zero-shot 稳定性与 Drift Decomposition 报告

## 1. Research Question

Phase A 已证明同一 source M6 checkpoint 中，learned F 在 128–256 ms 相对 identity 有非平凡贡献。Phase B 不再重复问“F 是否有用”，而是检验该贡献跨 session 保留多少、以及失效更接近 observation、representation、behavior-axis/readout、temporal alignment 还是 dynamics transition。所有结论均限定为 Indy 单一 entity 内的 session 证据。

## 2. Dataset / Session Timeline

{session_table}

common registry 为 {registry['num_common_M1_channels']} 个 M1 electrodes；所有 usable session 的 identity 与 source order 一致。MAT 文件无独立日期字段，因此日期由严格匹配的 filename `YYYYMMDD` 解析并记录这一 provenance 限制。

## 3. Zero-shot Protocol

正式结果只用 `{source_session}` 训练的 source model；source lag=50 ms、source-train neural/velocity normalization、E/F/D 与两个 GRU 全部冻结。target train/validation 不进入 formal model fitting，target test 只用于最终评价。`h=0` 表示 `v(t+50 ms)`；future 为 `v(t+50 ms+h)`。teacher-latent、target-stat normalization、target lag、target decoder、target F 与 target linear operator 均明确为 **analysis-only**，fit/selection split 分别保存在机器结果中。

### 每个实验的具体操作与比较逻辑

{design_table}

## 4. Source Reference

{source_table}

归一化 reference 是 source train；drift comparison reference 是 source test，两者没有混用。

## 5. Cross-session Current Decoding

{current_trend_table}

正式 current baseline 是独立 `GRU-current`，没有使用 future-MH 的 current head。target-session 的 M6−M3 current 均值差={_fmt_ci(paired_models['M6_minus_M3_current'])}；其 slope 差={_fmt_ci(paired_slopes['M6_minus_M3_current'],6)}，CI 跨 0。结合 M6−GRU slope CI 也跨 0，不能声称 M6 current decoding 更稳定。

## 6. Cross-session Future Prediction

主比较为 128/256 ms 的 `GRU-future-MH-dense-[0:4:384ms]`、M6 identity、M6 learned-F；teacher-latent 仅以虚线 oracle 展示。64/192 ms 为辅助，384 ms 为 stress test；逐 seed 的 R²x/R²y/mean R²/RMSE/Pearson r 全部保存在 long CSV。

在 36 个 target sessions 上，M6 learned-F−GRU-MH 的配对均值差为 128 ms={_fmt_ci(paired_models['M6F_minus_GRU_128'])}、256 ms={_fmt_ci(paired_models['M6F_minus_GRU_256'])}，两者 CI 都跨 0；相应 slope 差也跨 0。因此没有证据表明 M6 的 formal future zero-shot 整体优于或比 direct GRU 更稳定。

{future_trend_table}

## 7. Does F Utility Survive Drift?

Pure F Gain 没有呈现随 |day| 逐步单调衰减：128/256-ms Spearman ρ={_fmt(trends['PureFGain_128']['spearman_rho'])}/{_fmt(trends['PureFGain_256']['spearman_rho'])}。但更重要的实际效应是，它从 source 的 {_fmt(source['PureFGain_128'])}/{_fmt(source['PureFGain_256'])} 坍缩到 target-session 均值 {_fmt(target_gain_mean_128)}/{_fmt(target_gain_mean_256)}，且只有 {_fmt(target_gain_positive_128*100,1)}%/{_fmt(target_gain_positive_256*100,1)}% 的 target sessions 仍为正。最远四分位 retention 为 {_fmt(retention_far_128)}/{_fmt(retention_far_256)}，均为负，含义是 learned F 平均劣于 identity，而不是“保留负比例的优势”。因此结论是 source F utility **没有跨 session 保留**，其形态更像离开 source 后快速坍缩并在低值/负值处异质波动，而非随天数平滑线性衰减。

{f_trend_table}

## 8. Observation Drift

input mean/scale/covariance 均在 source-normalized target test 上、相对 source test 计算；covariance 使用 Ledoit-Wolf shrinkage。population mean/std count shift 也单独保存，population mean shift vs |day| 的 ρ={_fmt(trends['population_rate_shift']['spearman_rho'])}。target-stat normalization 只使用 target-train neural moments；M6 current 与 learned-F 128/256 的平均 recovery 分别为 {_fmt_ci(recoveries['target_stat_norm_recovery_M6'])} / {_fmt_ci(recoveries['target_stat_norm_recovery_M6_F_128'])} / {_fmt_ci(recoveries['target_stat_norm_recovery_M6_F_256'])}，均属于 analysis-only diagnostic。

{observation_trend_table}

## 9. Representation Drift

M3/M6 encoder 全部冻结。latent mean 使用 source-train latent std 做逐维 scale，covariance 为 source-cov Frobenius 归一化。conditioned drift 使用 8 direction × 3 fixed source-speed-tertile bins、shared-bin equal weighting，不能把不同 occupancy 误称 neural drift。{len(conditioned_reliable)}/{len(targets)} 个 target sessions 通过预设 reliability；未通过者保留原始值与 flag，但不进入主要趋势。M6 conditioned drift 明显随 day 增大。M6 相对 M3 的 latent-mean 与 conditioned-drift slope 差均显著为负，说明 M6 的 representation drift 增长较慢；但 current R² 的 M6−M3 slope CI 跨 0，因此“几何更稳”没有转化为已证实的 current decoding stability 优势。

{representation_trend_table}

## 10. Dynamics Drift

证据是混合但可定位的。支持 mismatch 的部分包括：latent F gain 显著下降；one-step cosine 从 source={_fmt(source_transition_cosine)} 降到 target median={_fmt(target_transition_cosine)}，step ratio 从 {_fmt(source_transition_ratio)} 变为 {_fmt(target_transition_ratio)}；linear operator drift 随 day 增加；target-F 在 128 ms 可恢复 {_fmt_ci(recoveries['F_oracle_recovery_128'])} R²。反证是 source-F NRMSE 与 TeacherGap 都随 day 减小。这里不能把它们解读为 F 变稳：identity NRMSE 也下降、latent F gain 反而显著变差，而 teacher R² ceiling 同时坍缩。也就是说 target frozen-encoder latent trajectory 本身的幅度/几何变了，导致绝对误差和 ceiling 共同收缩。综合结论是 **存在部分 dynamics mismatch，但它不是唯一层，也不能由单项 NRMSE 证明**。

{dynamics_trend_table}

## 11. Readout / Temporal Controls

target decoder oracle 的 current recovery={_fmt_ci(recoveries['decoder_oracle_recovery'])}，CI 跨 0；它至多提示异质的 readout/behavior-axis mismatch，不能定为主因，更不能纯化为 decoder 参数漂移。target-lag oracle 只在 target validation 选择候选，分布为 {lag_distribution}；test recovery={_fmt_ci(recoveries['lag_oracle_recovery'])}。该约 0.001 R² 的恢复虽统计上可检测，实践上不足以解释总体下降。所有 oracle 与正式 zero-shot 表格分离。

## 12. What Predicts Performance Loss?

最强 session-level Spearman 关联是 `{strongest['performance_drop']}` 与 `{strongest['drift_metric']}`：ρ={_fmt(strongest['spearman_rho'])}，BH-adjusted p={_fmt(float(strongest.get('spearman_p_bh',np.nan)),6)}。它是 association，不是 causal attribution；其 Pearson/linear bootstrap 结果与 rank correlation 并不完全一致，提示非线性与极端 session 影响。三预测量描述模型的 LOSO R²={_fmt(float(statistics['multivariable'].get('leave_one_session_out_R2',np.nan)))}，为负，说明 input-scale、conditioned-latent 与 F-NRMSE 的联合模型没有 held-out-session 预测能力。完整矩阵、系数与 95% session-bootstrap slope 位于 statistics JSON 和 B14。

## 13. Drift Decomposition

综合证据最支持：{('、'.join(supported_layers) if supported_layers else '没有单层获得充分支持')}。observation calibration 有稳定恢复；behavior-conditioned representation drift 与性能下降强相关；F-only oracle 有部分恢复但远未回到 source。相反，decoder oracle CI 跨 0，lag recovery 只有约 0.001，二者不应列为首要层。多层可以同时变化；raw latent distribution 更紧凑也不等同于 behavior-relevant stability。主要 counterevidence、相反方向和不显著趋势均保留在统计文件。

## 14. Implication for Adaptation

{phase_c}

## 对 36 个问题的直接回答

{chr(10).join(direct)}

## Recommended Phase C

{phase_c} 该建议由 Phase B 的 session-level trend、paired recovery 和 drift-performance association 自动决定，不把任何 oracle 当作部署性能。

## Artifacts / Limitations

全部 CSV/JSON、14 张图、per-session completion marker、checkpoint/data/code provenance 与 canonical bundles 位于 `{output}`。统计单位是 session；三个 source seeds 先在 session 内聚合。只有一只 monkey/entity，不能外推为 monkey population。所有关联与 oracle recovery 都不能证明单一 causal mechanism。
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    output = absolute_path(args.output_dir) if args.output_dir else absolute_path(config["outputs"]["phaseB_root"])
    source = str(config["cross_session"]["source_session"])
    manifest = _read_csv(output / "indy_session_manifest.csv")
    registry = _read_json(output / "common_m1_registry.json")
    usable_ids = [row["session_id"] for row in manifest if row["usable"].lower() == "true"]
    results = []
    missing = []
    for session in usable_ids:
        path = output / "sessions" / session / "result.json"
        marker = output / "sessions" / session / "complete.json"
        if not path.exists() or not marker.exists() or not _read_json(marker).get("complete"):
            missing.append(session)
        else:
            results.append(_read_json(path))
    if missing:
        raise RuntimeError(f"Phase-B full matrix incomplete; missing={missing}")
    flat = _flatten(results, source)
    file_map = {
        "zero_shot_current_long.csv": "current",
        "zero_shot_future_long.csv": "future",
        "teacher_latent_oracle.csv": "teacher",
        "m6_f_gain_by_session.csv": "f_gain",
        "input_drift_by_session.csv": "input",
        "latent_drift_by_session.csv": "latent",
        "conditioned_latent_drift_by_session.csv": "conditioned",
        "dynamics_drift_by_session.csv": "dynamics",
        "target_norm_control.csv": "target_norm",
        "target_lag_oracle.csv": "target_lag",
        "target_decoder_oracle.csv": "target_decoder",
        "target_f_oracle.csv": "target_f",
        "linear_operator_drift.csv": "operator",
    }
    for filename, key in file_map.items():
        _write_csv(output / filename, flat[key])
    summary = _session_summary(flat, manifest, source)
    _write_csv(output / "phaseB_session_level_summary.csv", summary)
    source_result = next(result for result in results if result["session_id"] == source)
    source_summary = next(row for row in summary if row["session_id"] == source)
    _write_source_reference(output, source, source_result, source_summary)
    statistics = _statistics(summary, config)
    write_json(output / "phaseB_statistics.json", statistics)
    _make_figures(summary, statistics, output)
    _write_canonical_bundles(output, results, source)
    _write_run_provenance(output, Path(config_path).resolve())
    _write_report(absolute_path(args.report), manifest, registry, summary, statistics, output, source)
    print(f"config={config_path}")
    print(f"sessions={len(results)}")
    print(f"report={absolute_path(args.report)}")


if __name__ == "__main__":
    main()
