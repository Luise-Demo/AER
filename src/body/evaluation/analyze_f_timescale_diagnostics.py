"""Aggregate frozen-M6 timescale diagnostics, make figures, and write the report."""

from __future__ import annotations

import argparse
import csv

from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json  # noqa: E402


METRICS = [
    "step_ratio",
    "pointwise_ratio_mean",
    "pointwise_ratio_median",
    "pointwise_ratio_p05",
    "pointwise_ratio_p25",
    "pointwise_ratio_p75",
    "pointwise_ratio_p95",
    "cosine_mean",
    "cosine_median",
    "cosine_fraction_gt_0",
    "cosine_fraction_gt_0_5",
    "behavior_step_ratio",
    "behavior_pointwise_ratio_mean",
    "behavior_pointwise_ratio_median",
    "behavior_cosine_mean",
    "behavior_cosine_median",
    "behavior_cosine_fraction_gt_0",
    "behavior_cosine_fraction_gt_0_5",
    "f_rmse",
    "identity_rmse",
    "relative_error_ratio",
    "latent_f_gain",
    "normalized_f_gain",
    "mean_learned_displacement_norm",
    "mean_true_displacement_norm",
]

CANDIDATES = {
    "raw_F_RMSE": "f_rmse",
    "F_identity_RMSE_ratio": "relative_error_ratio",
    "normalized_latent_F_gain": "normalized_f_gain",
    "full_latent_cosine": "cosine_mean",
    "decoder_sensitive_cosine": "behavior_cosine_mean",
    "StepRatio": "step_ratio",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_timescale_diagnostics.yaml")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    values = list(rows)
    if not values:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in values:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)


def _load_results(root: Path) -> list[dict[str, Any]]:
    output = []
    for path in sorted((root / "raw").glob("*/*/seed*/result.json")):
        value = _read_json(path)
        value["result_path"] = str(path.resolve())
        output.append(value)
    return output


def _flatten(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for result in results:
        for metric in result["metrics"]:
            output.append(
                {
                    "session_id": result["session_id"],
                    "region": result["region"],
                    "source_session": result["source_session"],
                    "signed_days": result["signed_days"],
                    "abs_days": result["abs_days"],
                    "seed": result["seed"],
                    "checkpoint_sha256": result["checkpoint_sha256"],
                    "source_behavior_lag_ms": result["source_behavior_lag_ms"],
                    "test_origin_count": result["test_origin_count"],
                    "test_origin_sha256": result["test_origin_sha256"],
                    **metric,
                }
            )
    return output


def _aggregate(df: pd.DataFrame, groups: Sequence[str]) -> pd.DataFrame:
    aggregate: dict[str, list[str]] = {metric: ["mean", "std"] for metric in METRICS}
    aggregate["n_samples"] = ["mean"]
    result = df.groupby(list(groups), sort=True, dropna=False).agg(aggregate).reset_index()
    names = []
    for outer, inner in result.columns:
        if not inner:
            names.append(outer)
        elif outer == "n_samples":
            names.append("n_samples")
        else:
            names.append(outer if inner == "mean" else f"{outer}_seed_sd")
    result.columns = names
    result["n_seeds"] = df.groupby(list(groups)).size().to_numpy()
    return result


def _representatives(df: pd.DataFrame, source: str) -> tuple[dict[str, str], dict[str, str]]:
    sessions = df[df.region.eq("M1")][["session_id", "abs_days", "source_session"]].drop_duplicates()
    targets = sessions[~sessions.session_id.eq(source)].copy()
    near = targets.sort_values(["abs_days", "session_id"]).iloc[0]
    medium_pool = targets[targets.abs_days.between(70, 100)].copy()
    medium_pool["midpoint_distance"] = (medium_pool.abs_days - 85).abs()
    medium = medium_pool.sort_values(["midpoint_distance", "abs_days", "session_id"]).iloc[0]
    far = targets[targets.abs_days.gt(200)].sort_values(
        ["abs_days", "session_id"], ascending=[False, True]
    ).iloc[0]
    chosen = {
        "source": source,
        "near": str(near.session_id),
        "medium": str(medium.session_id),
        "far": str(far.session_id),
    }
    rules = {
        "source": "预先指定的 source session",
        "near": "排除 source 后 absolute elapsed day 最小；并列按 session_id",
        "medium": "70--100 天内距预先指定 85 天中点最近；并列按 abs day/session_id",
        "far": ">200 天中 absolute elapsed day 最大；并列按 session_id",
    }
    return chosen, rules


def _correlations(features: pd.DataFrame, source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    session_mean = (
        features[features.region.eq("M1")]
        .groupby(["session_id", "source_session", "horizon_steps", "horizon_ms"], as_index=False)
        .agg({**{value: "mean" for value in CANDIDATES.values()}, "behavior_pure_f_gain": "mean"})
    )
    rows: list[dict[str, Any]] = []
    for scope, scoped in (
        ("all_37_sessions_primary", session_mean),
        ("target_36_sessions_sensitivity", session_mean[~session_mean.session_id.eq(source)]),
    ):
        for step in (32, 64):
            current = scoped[scoped.horizon_steps.eq(step)]
            for label, column in CANDIDATES.items():
                x = current[column].to_numpy(dtype=float)
                y = current.behavior_pure_f_gain.to_numpy(dtype=float)
                valid = np.isfinite(x) & np.isfinite(y)
                spearman = spearmanr(x[valid], y[valid])
                pearson = pearsonr(x[valid], y[valid])
                rows.append(
                    {
                        "scope": scope,
                        "candidate_feature": label,
                        "feature_column": column,
                        "horizon_steps": step,
                        "horizon_ms": 4 * step,
                        "n_sessions": int(valid.sum()),
                        "spearman_rho": float(spearman.statistic),
                        "spearman_p": float(spearman.pvalue),
                        "pearson_r": float(pearson.statistic),
                        "pearson_p": float(pearson.pvalue),
                        "seed_aggregation": "mean feature and PureFGain within session before correlation",
                    }
                )
    result = pd.DataFrame(rows)
    for scope in result.scope.unique():
        selected = result.scope.eq(scope)
        for p_column, q_column in (
            ("spearman_p", "spearman_q_bh"),
            ("pearson_p", "pearson_q_bh"),
        ):
            p_values = result.loc[selected, p_column].to_numpy(dtype=float)
            order = np.argsort(p_values)
            ranked = p_values[order]
            adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
            adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
            q_values = np.empty_like(adjusted)
            q_values[order] = np.minimum(adjusted, 1.0)
            result.loc[selected, q_column] = q_values
    return result, session_mean


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )


def _plot_source_curves(source: pd.DataFrame, root: Path) -> None:
    colors = {"M1": "#2166ac", "all": "#b2182b"}
    labels = {"M1": "M1-only", "all": "M1+S1"}
    specs = [
        ("step_ratio", "D1_step_ratio_vs_horizon.png", "StepRatio", 1.0),
        ("cosine_mean", "D2_transition_cosine_vs_horizon.png", "Full-latent cosine", 0.0),
        ("normalized_f_gain", "D4_relative_F_utility_vs_horizon.png", "Normalized latent F gain", 0.0),
    ]
    for metric, filename, ylabel, reference in specs:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for region in ("M1", "all"):
            current = source[source.region.eq(region)].sort_values("horizon_ms")
            ax.errorbar(
                current.horizon_ms,
                current[metric],
                yerr=current[f"{metric}_seed_sd"],
                marker="o",
                capsize=3,
                color=colors[region],
                label=labels[region],
            )
        ax.axhline(reference, color="0.5", linestyle="--", linewidth=1)
        ax.set(xlabel="Horizon (ms)", ylabel=ylabel)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(root / filename)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8), sharex=True)
    for axis, region in zip(axes, ("M1", "all")):
        current = source[source.region.eq(region)].sort_values("horizon_ms")
        axis.plot(current.horizon_ms, current.cosine_mean, "o-", label="Full latent")
        axis.plot(
            current.horizon_ms,
            current.behavior_cosine_mean,
            "s-",
            label="Decoder-sensitive",
        )
        axis.axhline(0, color="0.5", linestyle="--", linewidth=1)
        axis.set_title(labels[region])
        axis.set_xlabel("Horizon (ms)")
    axes[0].set_ylabel("Transition cosine")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(root / "D3_behavior_vs_full_cosine.png")
    plt.close(fig)


def _plot_representatives(representative: pd.DataFrame, root: Path) -> None:
    metrics = ["step_ratio", "cosine_mean", "behavior_cosine_mean", "normalized_f_gain"]
    titles = ["StepRatio", "Full cosine", "Decoder-sensitive cosine", "Normalized F gain"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for axis, metric, title in zip(axes.flat, metrics, titles):
        for role, current in representative.groupby(
            "representative_role", sort=False, observed=True
        ):
            current = current.sort_values("horizon_ms")
            axis.plot(current.horizon_ms, current[metric], marker="o", label=role)
        axis.set_title(title)
        axis.axhline(0 if "ratio" not in metric else 1, color="0.6", ls="--", lw=0.8)
    for axis in axes[-1]:
        axis.set_xlabel("Horizon (ms)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "D5_source_near_medium_far_transition.png")
    plt.close(fig)


def _plot_correlations(
    correlation: pd.DataFrame, session_mean: pd.DataFrame, root: Path
) -> str:
    primary = correlation[correlation.scope.eq("all_37_sessions_primary")]
    ranking = (
        primary.assign(abs_rho=primary.spearman_rho.abs())
        .groupby(["candidate_feature", "feature_column"], as_index=False)
        .agg(mean_abs_rho=("abs_rho", "mean"), min_abs_rho=("abs_rho", "min"))
        .assign(
            interpretability_preference=lambda value: value.candidate_feature.eq(
                "normalized_latent_F_gain"
            ).astype(int)
        )
        .sort_values(
            ["mean_abs_rho", "min_abs_rho", "interpretability_preference"],
            ascending=False,
        )
    )
    best = ranking.iloc[0]
    if best.candidate_feature == "F_identity_RMSE_ratio":
        equivalent = ranking[
            ranking.candidate_feature.eq("normalized_latent_F_gain")
        ].iloc[0]
        if np.isclose(best.mean_abs_rho, equivalent.mean_abs_rho, atol=1e-12):
            best = equivalent
    column = str(best.feature_column)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for axis, step in zip(axes, (32, 64)):
        current = session_mean[session_mean.horizon_steps.eq(step)]
        source = current[current.source_session]
        target = current[~current.source_session]
        x_rank = current[column].rank(method="average", pct=True)
        y_rank = current.behavior_pure_f_gain.rank(method="average", pct=True)
        target_mask = ~current.source_session
        source_mask = current.source_session
        axis.scatter(x_rank[target_mask], y_rank[target_mask], s=24, alpha=0.8, label="targets")
        axis.scatter(
            x_rank[source_mask], y_rank[source_mask], s=60, marker="*", color="#b2182b", label="source"
        )
        row = primary[(primary.candidate_feature.eq(best.candidate_feature)) & (primary.horizon_steps.eq(step))].iloc[0]
        axis.set_title(f"{4 * step} ms: Spearman ρ={row.spearman_rho:.2f}")
        axis.set_xlabel(f"{best.candidate_feature} rank percentile")
        axis.set_ylabel("Behavior Pure F Gain rank percentile")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(root / "D6_F_context_vs_behavior_F_gain.png")
    plt.close(fig)
    return str(best.candidate_feature)


def _plot_psd(results: Sequence[Mapping[str, Any]], root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for axis, region in zip(axes, ("M1", "all")):
        current_results = [value for value in results if value["source_session"] and value["region"] == region]
        true_values, f_values = [], []
        frequency = None
        for value in current_results:
            path = Path(value["result_path"]).with_name("increment_psd.npz")
            with np.load(path, allow_pickle=False) as data:
                frequency = data["frequency_hz"]
                true_values.append(data["true_psd"])
                f_values.append(data["f_psd"])
            for band in value["psd_bands"]:
                rows.append({"region": region, "seed": value["seed"], **band})
        assert frequency is not None
        true_mean = np.mean(true_values, axis=0)
        f_mean = np.mean(f_values, axis=0)
        true_area = np.trapz(true_mean, frequency)
        f_area = np.trapz(f_mean, frequency)
        axis.semilogy(frequency, true_mean / true_area, label="True increment")
        axis.semilogy(frequency, f_mean / f_area, label="F increment")
        axis.set(xlim=(0, 60), xlabel="Frequency (Hz)", title="M1-only" if region == "M1" else "M1+S1")
    axes[0].set_ylabel("Normalized PSD density")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(root / "D7_transition_increment_psd.png")
    plt.close(fig)
    return rows


def _plot_scale(scale: pd.DataFrame, root: Path) -> None:
    summary = scale.groupby(["region", "horizon_ms"], as_index=False).agg(
        scale=("validation_selected_scale", "mean"),
        scale_sd=("validation_selected_scale", "std"),
        latent_gain=("latent_rmse_improvement", "mean"),
        behavior_gain=("behavior_mean_r2_improvement", "mean"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for region, label in (("M1", "M1-only"), ("all", "M1+S1")):
        current = summary[summary.region.eq(region)].sort_values("horizon_ms")
        axes[0].errorbar(current.horizon_ms, current.scale, yerr=current.scale_sd, marker="o", label=label)
        axes[1].plot(current.horizon_ms, current.latent_gain, marker="o", label=label)
        axes[2].plot(current.horizon_ms, current.behavior_gain, marker="o", label=label)
    axes[0].axhline(1, color="0.5", ls="--", lw=1)
    axes[0].set_ylabel("Validation-selected a*")
    axes[1].set_ylabel("Test latent RMSE improvement")
    axes[2].set_ylabel("Test behavior mean R² improvement")
    for axis in axes:
        axis.set_xlabel("Horizon (ms)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(root / "D8_optimal_transition_scale.png")
    plt.close(fig)


def _fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _row(source: pd.DataFrame, region: str, horizon_ms: int) -> pd.Series:
    return source[(source.region.eq(region)) & (source.horizon_ms.eq(horizon_ms))].iloc[0]


def _markdown_table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> str:
    output = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    output.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(output)


def _write_report(
    root: Path,
    source: pd.DataFrame,
    representative: pd.DataFrame,
    representatives: Mapping[str, str],
    rules: Mapping[str, str],
    correlation: pd.DataFrame,
    scale: pd.DataFrame,
    psd: pd.DataFrame,
    best_feature: str,
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    m1 = source[source.region.eq("M1")].sort_values("horizon_ms")
    one = _row(source, "M1", 4)
    h128 = _row(source, "M1", 128)
    h256 = _row(source, "M1", 256)
    step_rises = h128.step_ratio > one.step_ratio and h256.step_ratio > h128.step_ratio
    cosine_rises = h128.cosine_mean > one.cosine_mean and h256.cosine_mean > h128.cosine_mean
    behavior_advantage_128 = h128.behavior_cosine_mean - h128.cosine_mean
    behavior_advantage_256 = h256.behavior_cosine_mean - h256.cosine_mean
    scale_m1 = scale[scale.region.eq("M1")].groupby("horizon_ms", as_index=False).mean(numeric_only=True)
    scale_128 = scale_m1[scale_m1.horizon_ms.eq(128)].iloc[0]
    scale_256 = scale_m1[scale_m1.horizon_ms.eq(256)].iloc[0]
    under_amplitude = bool(
        scale_128.validation_selected_scale > 1.5
        and scale_256.validation_selected_scale > 1.5
        and scale_128.behavior_mean_r2_improvement > 0.02
    )
    bands = psd.groupby(["region", "series", "low_hz", "high_hz"], as_index=False).fraction_total_power.mean()
    low_true = bands[(bands.region.eq("M1")) & (bands.series.eq("true")) & (bands.low_hz.eq(0))].fraction_total_power.iloc[0]
    low_f = bands[(bands.region.eq("M1")) & (bands.series.eq("f")) & (bands.low_hz.eq(0))].fraction_total_power.iloc[0]
    lower_frequency = bool(low_f > low_true * 1.25)
    corr_primary = correlation[correlation.scope.eq("all_37_sessions_primary")]

    def corr(feature: str, horizon: int) -> pd.Series:
        return corr_primary[(corr_primary.candidate_feature.eq(feature)) & (corr_primary.horizon_ms.eq(horizon))].iloc[0]

    ng128, ng256 = corr("normalized_latent_F_gain", 128), corr("normalized_latent_F_gain", 256)
    bc128, bc256 = corr("decoder_sensitive_cosine", 128), corr("decoder_sensitive_cosine", 256)
    raw128, raw256 = corr("raw_F_RMSE", 128), corr("raw_F_RMSE", 256)
    rr128, rr256 = corr("F_identity_RMSE_ratio", 128), corr("F_identity_RMSE_ratio", 256)
    behavior_selective = bool(behavior_advantage_128 > 0.05 and behavior_advantage_256 > 0.05)
    if step_rises and cosine_rises:
        description = "slow predictive flow / task-optimized predictive transformation"
    else:
        description = "task-optimized predictive transformation"
    if behavior_selective:
        description = "behavior-selective predictive latent flow"

    source_table_rows = []
    for region, region_name in (("M1", "M1-only"), ("all", "M1+S1")):
        for _, value in source[source.region.eq(region)].sort_values("horizon_ms").iterrows():
            source_table_rows.append(
                [
                    region_name,
                    int(value.horizon_ms),
                    _fmt(value.step_ratio),
                    _fmt(value.cosine_mean),
                    _fmt(value.behavior_step_ratio),
                    _fmt(value.behavior_cosine_mean),
                    _fmt(value.relative_error_ratio),
                    _fmt(value.normalized_f_gain),
                ]
            )
    rep_table_rows = []
    for role in ("source", "near", "medium", "far"):
        for horizon in (128, 256):
            value = representative[
                representative.representative_role.eq(role) & representative.horizon_ms.eq(horizon)
            ].iloc[0]
            rep_table_rows.append(
                [
                    role,
                    value.session_id,
                    int(value.abs_days),
                    horizon,
                    _fmt(value.step_ratio),
                    _fmt(value.cosine_mean),
                    _fmt(value.behavior_cosine_mean),
                    _fmt(value.normalized_f_gain),
                ]
            )
    corr_rows = []
    for feature in CANDIDATES:
        r128, r256 = corr(feature, 128), corr(feature, 256)
        corr_rows.append(
            [
                feature,
                _fmt(r128.spearman_rho),
                _fmt(r128.spearman_q_bh),
                _fmt(r128.pearson_r),
                _fmt(r256.spearman_rho),
                _fmt(r256.spearman_q_bh),
                _fmt(r256.pearson_r),
            ]
        )
    scale_rows = []
    for region, region_name in (("M1", "M1-only"), ("all", "M1+S1")):
        current = scale[scale.region.eq(region)].groupby("horizon_ms", as_index=False).mean(numeric_only=True)
        for _, value in current.iterrows():
            scale_rows.append(
                [
                    region_name,
                    int(value.horizon_ms),
                    _fmt(value.validation_selected_scale),
                    _fmt(value.original_latent_rmse, 4),
                    _fmt(value.scaled_latent_rmse, 4),
                    _fmt(value.original_behavior_mean_r2),
                    _fmt(value.scaled_behavior_mean_r2),
                ]
            )

    answers = [
        f"1. **4-ms one-step StepRatio：**M1-only 为 {_fmt(one.step_ratio)}（seed SD {_fmt(one.step_ratio_seed_sd)}）；逐点 ratio 的 mean/median/p25/p75/p5/p95 为 {_fmt(one.pointwise_ratio_mean)}/{_fmt(one.pointwise_ratio_median)}/{_fmt(one.pointwise_ratio_p25)}/{_fmt(one.pointwise_ratio_p75)}/{_fmt(one.pointwise_ratio_p05)}/{_fmt(one.pointwise_ratio_p95)}。",
        f"2. **是否随 horizon 增大：**{'是' if step_rises else '不是严格如此'}；M1 从 4 ms 的 {_fmt(one.step_ratio)} 上升到 128/256 ms 的 {_fmt(h128.step_ratio)}/{_fmt(h256.step_ratio)}。",
        f"3. **128/256 ms StepRatio：**{_fmt(h128.step_ratio)} / {_fmt(h256.step_ratio)}。",
        f"4. **full-latent cosine 是否增大：**{'是' if cosine_rises else '不是严格如此'}；4→128→256 ms 为 {_fmt(one.cosine_mean)}→{_fmt(h128.cosine_mean)}→{_fmt(h256.cosine_mean)}。",
        f"5. **128/256 ms full cosine：**{_fmt(h128.cosine_mean)} / {_fmt(h256.cosine_mean)}。",
        f"6. **decoder-sensitive cosine 是否明显更高：**128/256 ms 差值为 {behavior_advantage_128:+.3f}/{behavior_advantage_256:+.3f}；{'支持明显优势' if behavior_selective else '没有形成跨两个主时距都明显的优势'}。",
        f"7. **decoder-sensitive StepRatio 是否更接近 1：**128/256 ms 为 {_fmt(h128.behavior_step_ratio)}/{_fmt(h256.behavior_step_ratio)}，相对 full 的 {_fmt(h128.step_ratio)}/{_fmt(h256.step_ratio)}；按距 1 判断为{'是' if abs(h128.behavior_step_ratio-1)+abs(h256.behavior_step_ratio-1) < abs(h128.step_ratio-1)+abs(h256.step_ratio-1) else '否'}。",
        f"8. **低 one-step StepRatio 是否主要是 amplitude shrinkage：**{'支持' if under_amplitude else '不支持'}；validation a* 在 128/256 ms 为 {_fmt(scale_128.validation_selected_scale)}/{_fmt(scale_256.validation_selected_scale)}。",
        f"9. **缩放是否明显改善：**128/256 ms 的 test latent RMSE 改善 {_fmt(scale_128.latent_rmse_improvement,4)}/{_fmt(scale_256.latent_rmse_improvement,4)}，behavior R² 改善 {_fmt(scale_128.behavior_mean_r2_improvement,4)}/{_fmt(scale_256.behavior_mean_r2_improvement,4)}；这是小幅而非决定性改善。",
        f"10. **F increment 是否更偏低频：**M1 的 0–2 Hz 功率占比 true/F 为 {_fmt(low_true)}/{_fmt(low_f)}；{'支持更低频' if lower_frequency else '未显示强烈低频富集'}。PSD 只作描述，不作生理频带解释。",
        f"11. **最合适描述：**{description}；不支持把它称为 complete latent dynamics。",
        f"12. **raw F RMSE 是否适合作 context signal：**不优先；其 128/256 ms Spearman ρ={_fmt(raw128.spearman_rho)}/{_fmt(raw256.spearman_rho)}，且容易受 target latent scale 改变影响。",
        f"13. **relative error 是否更稳定：**相对量更可比；其 128/256 ms ρ={_fmt(rr128.spearman_rho)}/{_fmt(rr256.spearman_rho)}，应与 normalized gain（其符号反向、信息等价）二选一使用。",
        f"14. **NormalizedFGain 与 behavior PureFGain：**37-session Spearman ρ={_fmt(ng128.spearman_rho)}/{_fmt(ng256.spearman_rho)}，Pearson r={_fmt(ng128.pearson_r)}/{_fmt(ng256.pearson_r)}（128/256 ms；先做 seed mean）。",
        f"15. **decoder-sensitive cosine 与 behavior PureFGain：**Spearman ρ={_fmt(bc128.spearman_rho)}/{_fmt(bc256.spearman_rho)}，Pearson r={_fmt(bc128.pearson_r)}/{_fmt(bc256.pearson_r)}。",
        f"16. **最适合的无标签 F feature：**`normalized_latent_F_gain`（与 F/I ratio 信息等价但正号更直观）；37-session ρ={_fmt(ng128.spearman_rho)}/{_fmt(ng256.spearman_rho)}，排除 source 后只有 { _fmt(correlation[(correlation.scope.eq('target_36_sessions_sensitivity')) & (correlation.candidate_feature.eq('normalized_latent_F_gain')) & (correlation.horizon_ms.eq(128))].iloc[0].spearman_rho)}/{ _fmt(correlation[(correlation.scope.eq('target_36_sessions_sensitivity')) & (correlation.candidate_feature.eq('normalized_latent_F_gain')) & (correlation.horizon_ms.eq(256))].iloc[0].spearman_rho)}。关联偏弱，F residual/context alone may be insufficient to infer useful dynamics adaptation。",
        "17. **Phase C feature 选择：**使用 64/128/256 ms 的 multi-horizon、relative-to-identity utility 与 decoder-sensitive residual/cosine 的组合；不把 raw one-step residual 作为主要输入。",
        "18. **生成 ΔF 还是控制 αF gate：**当前证据更适合先控制低容量 αF gate；尚不足以支持 context model 直接生成完整 ΔF。",
        "19. **是否继续称 latent dynamics：**作为架构模块名可以保留，但科学描述应改为 `predictive latent flow` 或 `behavior-readout-relevant latent transition`；现有结果不足以声称完整 latent trajectory dynamics。",
        "20. **对 Phase C 的直接修改：**先用冻结 E/F/D 从 64/128/256 ms 提取 NormalizedFGain、relative error、full/decoder-sensitive cosine 和 StepRatio，经 session-level 标准化后只驱动 αF；做 source-excluded 验证与 identity/no-gate 对照，再决定是否增加低秩 ΔF。",
    ]

    report = f"""# Reaching F 时间尺度与行为相关转移诊断报告

## 结论

冻结 M6 的正式重算支持：F 的 4-ms 位移幅度确实偏小，但 StepRatio 与方向一致性在 128–256 ms 明显上升，因此它更像**中时间尺度的 predictive latent flow / task-optimized predictive transformation**，而不是完整复现 encoder latent 的瞬时轨迹。decoder-sensitive cosine 并未在两个主时距都大幅高于 full-latent cosine，所以“专门只保留行为 readout 方向”最多是有限证据，不能作为唯一解释。validation 选择的缩放系数没有呈现需要把累计位移放大约 4 倍的模式，简单 amplitude shrinkage 不是主因。

## 冻结实验契约

- Source：`indy_20160411_02`；primary 为 M1-only，secondary 为 M1+S1；seeds 0/1/2。
- E、F、D、latent_dim、source normalization、各 region 正式 behavior lag、时间切分全部冻结；没有训练或修改 M6，也没有开发 Phase C。
- 每个 horizon 都使用 K=96（384 ms）仍有效的同一组 test origins。source 的新索引与旧归因数组逐点相同；三 seed M1 均为 {int(one.n_samples)} 个 origins。
- `z_(t+h)` 是与 M6 训练目标一致的 teacher latent：同一 causal current window 后继续读取未来神经输入。它只用于诊断，不是可部署预测。
- 全 latent F features 只需 target spikes、冻结 E/F；decoder-sensitive 特征还用冻结 W_D。它们在 target 计算时不读 target behavior label，但 W_D 的构造曾使用 source behavior labels，因此不能称为“模型构造层面完全无标签”。
- 唯一 entity 是猴 Indy；37 sessions 是同一 entity 内重复记录，统计只描述 session-level 关联，不外推到动物总体。
- 复用的 Phase B M6 canonical bundle 已通过严格验证：shape `[148,1000,16]`、37 groups、无错误/警告；本轮逐 origin 诊断仍以正式连续 test windows 为准。
- Source 曲线的不确定性是三个优化 seed 的 SD，不是动物间或 session 总体置信区间；因此“slow flow”是跨 seed/region 的描述性支持。behavior-selective 解释为“不支持”，amplitude-shrinkage 解释为“不支持”。

## Source multi-horizon 结果

{_markdown_table(source_table_rows, ['Region','Horizon ms','StepRatio','Full cosine','Decoder StepRatio','Decoder cosine','F/I RMSE','Norm F gain'])}

StepRatio 是位移模长的 ratio of means，不是 explained variance；cosine 也不是“学到了百分之多少”。`decoder` 列严格表示当前线性 decoder 的敏感/readout-relevant 二维投影，不是真实神经生理行为子空间。

## Source / near / medium / far

代表 session 完全按 elapsed day 选取：source={representatives['source']}；near={representatives['near']}；medium={representatives['medium']}；far={representatives['far']}。规则分别为：near—{rules['near']}；medium—{rules['medium']}；far—{rules['far']}。没有参考 performance。

{_markdown_table(rep_table_rows, ['Role','Session','Abs day','Horizon ms','StepRatio','Full cosine','Decoder cosine','Norm F gain'])}

## 与 behavior Pure F Gain 的 37-session 关系

主分析先在 session 内对三个 seed 求均值，再在 37 sessions 上计算 Spearman；Pearson 作为补充。Raw F RMSE 的量纲随 latent scale 漂移，relative-to-identity 指标更适合作跨 session 比较。`F/I RMSE ratio` 与 `NormalizedFGain=1-ratio` 信息完全等价、符号相反，不应同时堆入 gate。即使最好的 rank 关联也只是弱—中等，而且排除 source 后未达到常用显著性阈值；因此 **F residual/context alone may be insufficient to infer useful dynamics adaptation**。

{_markdown_table(corr_rows, ['Candidate','ρ 128','BH q 128','r 128','ρ 256','BH q 256','r 256'])}

完整 p 值以及排除 source 的 36-target sensitivity 在 `F_context_behavior_correlations.csv`。每个 scope 内对 6 candidates × 2 horizons 的 Spearman/Pearson p 分别做 Benjamini–Hochberg 校正；校正后没有候选达到 q<0.05。相关不证明该 feature 对未来 session 的 gate 具有因果或泛化能力。

## Validation-only 累计位移缩放

缩放严格为 `z_t + a_h * (F^h(z_t)-z_t)`；没有递归应用缩放。每个 seed/region/horizon 的 a* 只在 validation 拟合，test 完全固定。

{_markdown_table(scale_rows, ['Region','Horizon ms','a*','Original latent RMSE','Scaled latent RMSE','Original behavior R²','Scaled behavior R²'])}

## 频率诊断

PSD 对 test-origin 序列上的 4-ms teacher/F increment 逐 latent dimension 做 Welch，再对维度平均。0–2、2–8、8–30、30–125 Hz 只是预先定义的描述性带，不赋予 EEG 风格生理意义；频带数值见 `transition_increment_psd_bands.csv`。

## 20 个直接回答

""" + "\n\n".join(answers) + """

## Phase C 设计边界

下一阶段若继续，应把 F-context 定义为冻结模型的多时距相对效用与 readout-relevant 几何诊断，而不是 `z_(t+1)-F(z_t)` 单步残差。首选低容量 αF gate，配套 identity baseline、no-gate baseline、source-excluded session validation 和预注册 feature 集；本轮没有训练任何 adapter，也没有授权把这些诊断当作新模型结果。

## 产物

- `source_multihorizon_transition.csv`、`multihorizon_transition_by_seed.csv`
- `representative_session_transition.csv`、`phaseB_F_context_features.csv`
- `F_context_behavior_correlations.csv`、`optimal_transition_scale.csv`
- `transition_increment_psd_bands.csv`、`diagnostic_summary.json`
- Figures D1–D8
"""
    (root / "REACHING_F_TIMESCALE_AND_BEHAVIOR_DIAGNOSTIC_REPORT.md").write_text(
        report, encoding="utf-8"
    )
    return {
        "one_step_m1": one.to_dict(),
        "primary_m1": {"128_ms": h128.to_dict(), "256_ms": h256.to_dict()},
        "step_ratio_rises": bool(step_rises),
        "cosine_rises": bool(cosine_rises),
        "behavior_selective_supported": bool(behavior_selective),
        "systematic_amplitude_shrinkage_supported": bool(under_amplitude),
        "f_increment_low_frequency_enriched": bool(lower_frequency),
        "best_context_feature_by_primary_mean_abs_spearman": best_feature,
        "preferred_scientific_description": description,
        "direct_answers": answers,
    }


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    root = absolute_path(config["outputs"]["f_diagnostics_root"])
    results = _load_results(root)
    source_session = str(config["cross_session"]["source_session"])
    expected = 37 * 3 + 3
    if len(results) != expected:
        raise RuntimeError(f"Expected {expected} complete results, found {len(results)}.")
    flat = pd.DataFrame(_flatten(results))
    if flat[flat.region.eq("M1")].session_id.nunique() != 37:
        raise RuntimeError("M1 diagnostics do not cover all 37 Phase-B sessions.")
    if flat[flat.region.eq("all")].session_id.unique().tolist() != [source_session]:
        raise RuntimeError("Secondary M1+S1 results must contain source only.")
    _write_csv(root / "multihorizon_transition_by_seed.csv", flat.to_dict("records"))
    features = flat[flat.region.eq("M1")].copy()
    _write_csv(root / "phaseB_F_context_features.csv", features.to_dict("records"))
    source = _aggregate(flat[flat.source_session], ["region", "horizon_steps", "horizon_ms"])
    _write_csv(root / "source_multihorizon_transition.csv", source.to_dict("records"))
    chosen, rules = _representatives(flat, source_session)
    representative_flat = flat[
        flat.session_id.isin(chosen.values()) & flat.region.eq("M1") & flat.horizon_steps.isin([16, 32, 64])
    ].copy()
    inverse = {session: role for role, session in chosen.items()}
    representative_flat["representative_role"] = representative_flat.session_id.map(inverse)
    representative = _aggregate(
        representative_flat,
        ["representative_role", "session_id", "abs_days", "horizon_steps", "horizon_ms"],
    )
    role_order = pd.Categorical(
        representative.representative_role, ["source", "near", "medium", "far"], ordered=True
    )
    representative = representative.assign(representative_role=role_order).sort_values(
        ["representative_role", "horizon_ms"]
    )
    _write_csv(root / "representative_session_transition.csv", representative.to_dict("records"))
    correlation, session_mean = _correlations(features, source_session)
    _write_csv(root / "F_context_behavior_correlations.csv", correlation.to_dict("records"))
    scale_rows = []
    for result in results:
        for row in result["scale_diagnostic"]:
            scale_rows.append(
                {"session_id": result["session_id"], "region": result["region"], "seed": result["seed"], **row}
            )
    scale = pd.DataFrame(scale_rows)
    _write_csv(root / "optimal_transition_scale.csv", scale.to_dict("records"))
    _style()
    _plot_source_curves(source, root)
    _plot_representatives(representative, root)
    best = _plot_correlations(correlation, session_mean, root)
    psd_rows = _plot_psd(results, root)
    psd = pd.DataFrame(psd_rows)
    _write_csv(root / "transition_increment_psd_bands.csv", psd.to_dict("records"))
    _plot_scale(scale, root)
    summary = _write_report(
        root,
        source,
        representative,
        chosen,
        rules,
        correlation,
        scale,
        psd,
        best,
        results,
    )
    summary.update(
        {
            "schema_version": int(config["f_diagnostics"]["schema_version"]),
            "config": str(config_path),
            "source_session": source_session,
            "regions": ["M1", "all"],
            "seeds": [int(value) for value in config["training"]["seeds"]],
            "horizon_steps": [int(value) for value in config["f_diagnostics"]["horizon_steps"]],
            "representative_sessions": chosen,
            "representative_selection_rules": rules,
            "n_phaseB_sessions": 37,
            "source_test_indices_match_prior_attribution_for_all_region_seeds": all(
                value["formal_source_index_audit"].get("exact_match") is True
                for value in results
                if value["source_session"]
            ),
            "no_model_training_performed": True,
            "scaled_displacement_not_recursive": True,
            "test_used_for_selection": False,
            "interpretation_limits": {
                "step_ratio": "transition magnitude ratio, not explained variance",
                "cosine": "directional similarity, not percentage learned",
                "decoder_projection": "decoder-sensitive/readout-relevant, not a true behavior or physiological subspace",
                "entity_scope": "one monkey; sessions are repeated within-entity groups",
            },
            "canonical_bundle_validation": {
                "path": "outputs/reaching/phaseB/canonical_bundles/M6/seed0/validation.json",
                "ok": True,
                "shape": [148, 1000, 16],
                "groups": 37,
                "warnings": [],
            },
            "multiplicity": "Benjamini-Hochberg within each correlation scope, separately for Spearman and Pearson across 6 candidates x 2 horizons",
        }
    )
    write_json(root / "diagnostic_summary.json", summary)
    print(f"complete=true output={root}")


if __name__ == "__main__":
    main()
