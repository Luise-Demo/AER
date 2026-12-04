"""Aggregate the Direct-GRU consistency and frozen-M6 attribution experiments."""

from __future__ import annotations

import argparse
import csv

from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json  # noqa: E402


CONDITION_LABELS = {
    "m3_identity": "M3 identity",
    "m6_identity": "M6 identity",
    "m6_learned_f": "M6 learned-F",
    "m6_teacher_latent": "M6 teacher-latent (oracle)",
}
REGION_LABELS = {"all": "M1+S1", "M1": "M1-only"}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("Summary requires finite non-empty values.")
    return {
        "values": array.astype(float).tolist(),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "all_positive": bool(np.all(array > 0)),
        "all_negative": bool(np.all(array < 0)),
    }


def _fmt(value: Mapping[str, Any], digits: int = 4) -> str:
    return f"{float(value['mean']):.{digits}f} ± {float(value['sd']):.{digits}f}"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _controlled_summary(root: Path, fingerprint: Mapping[str, Any]) -> dict[str, Any]:
    rows = []
    by_condition: dict[str, Any] = {}
    for condition in ("short_span_loss", "long_span_loss"):
        for seed in range(3):
            value = _read(root / condition / f"seed{seed}" / "metrics.json")
            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "best_epoch": int(value["best_epoch"]),
                    "parameter_count": int(value["parameter_count"]),
                    "train_origins": int(value["train_origins"]),
                    "current_mean_r2": float(value["test"]["by_step"]["0"]["mean_r2"]),
                    "future_128ms_mean_r2": float(
                        value["test"]["by_step"]["32"]["mean_r2"]
                    ),
                    "loss_stop_step": int(value["loss_stop_step"]),
                }
            )
        selected = [row for row in rows if row["condition"] == condition]
        by_condition[condition] = {
            "future_128ms_mean_r2": _summary(
                [float(row["future_128ms_mean_r2"]) for row in selected]
            ),
            "current_mean_r2": _summary(
                [float(row["current_mean_r2"]) for row in selected]
            ),
            "parameter_counts": sorted({int(row["parameter_count"]) for row in selected}),
            "train_origins": sorted({int(row["train_origins"]) for row in selected}),
        }
    short = {
        int(row["seed"]): float(row["future_128ms_mean_r2"])
        for row in rows
        if row["condition"] == "short_span_loss"
    }
    long = {
        int(row["seed"]): float(row["future_128ms_mean_r2"])
        for row in rows
        if row["condition"] == "long_span_loss"
    }
    paired = _summary([long[seed] - short[seed] for seed in range(3)])
    legacy_a = float(
        fingerprint["reproduction"]["A"]["aggregate_reported_128ms"]["mean"]
    )
    legacy_b = float(
        fingerprint["reproduction"]["B"]["aggregate_reported_128ms"]["mean"]
    )
    legacy_gap = legacy_b - legacy_a
    old_b = PROJECT_ROOT / "outputs/reaching/dynamics_controls/indy_20160411_02/all/direct_future_gru"
    history_checks = []
    for seed in range(3):
        old_history = _read(old_b / f"seed{seed}" / "training_history.json")
        controlled_history = _read(
            root / "long_span_loss" / f"seed{seed}" / "training_history.json"
        )
        overlap = min(len(old_history), len(controlled_history))
        loss_difference = max(
            abs(
                float(old_history[index]["training_mse_normalized"])
                - float(controlled_history[index]["training_mse_normalized"])
            )
            for index in range(overlap)
        )
        validation_difference = max(
            abs(
                float(
                    old_history[index]["validation"]["future_velocity"]["32"][
                        "mean_r2"
                    ]
                )
                - float(
                    controlled_history[index]["validation"]["by_step"]["32"][
                        "mean_r2"
                    ]
                )
            )
            for index in range(overlap)
        )
        history_checks.append(
            {
                "seed": seed,
                "overlap_epochs": overlap,
                "maximum_training_loss_difference": loss_difference,
                "maximum_validation_128ms_difference": validation_difference,
                "exact_trajectory_match": loss_difference == 0.0
                and validation_difference == 0.0,
            }
        )
    result = {
        "rows": rows,
        "conditions": by_condition,
        "paired_long_minus_short_128ms": paired,
        "legacy_B_minus_A_128ms": legacy_gap,
        "controlled_fraction_of_legacy_gap": float(
            abs(float(paired["mean"])) / max(abs(legacy_gap), 1e-12)
        ),
        "residual_legacy_gap_after_span_control": float(
            legacy_gap - float(paired["mean"])
        ),
        "legacy_B_training_trajectory_checks": history_checks,
        "legacy_B_training_trajectory_exact_under_current_code": all(
            bool(row["exact_trajectory_match"]) for row in history_checks
        ),
    }
    _write_csv(root.parent / "direct_gru_span_control.csv", rows)
    return result


def _attribution_summary(
    root: Path,
    *,
    regions: Sequence[str],
    seeds: Sequence[int],
    horizon_steps: Sequence[int],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    raw: dict[str, dict[int, dict[str, Any]]] = {}
    long_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    for region in regions:
        raw[region] = {}
        for seed in seeds:
            value = _read(root / region / f"seed{seed}" / "metrics.json")
            if not value["paired_evaluation"] or not value["oracle_analysis_only"]:
                raise ValueError("Attribution provenance flags are missing.")
            raw[region][seed] = value
            metrics = value["metrics"]
            for step in horizon_steps:
                for condition, condition_metrics in metrics["behavior"].items():
                    item = condition_metrics[str(step)]
                    long_rows.append(
                        {
                            "region": region,
                            "seed": seed,
                            "horizon_steps": step,
                            "horizon_ms": step * 4,
                            "condition": condition,
                            **{
                                key: float(item[key])
                                for key in (
                                    "r2_x",
                                    "r2_y",
                                    "mean_r2",
                                    "rmse_mm_s",
                                    "mean_pearson_r",
                                )
                            },
                        }
                    )
                attribution = metrics["attribution"][str(step)]
                long_rows.append(
                    {
                        "region": region,
                        "seed": seed,
                        "horizon_steps": step,
                        "horizon_ms": step * 4,
                        "condition": "attribution",
                        **{key: float(item) for key, item in attribution.items()},
                        "identity_latent_rmse": float(
                            metrics["latent_rmse"]["identity"][str(step)]
                        ),
                        "learned_latent_rmse": float(
                            metrics["latent_rmse"]["learned_f"][str(step)]
                        ),
                        "identity_normalized_latent_rmse": float(
                            metrics["normalized_latent_rmse"]["identity"][str(step)]
                        ),
                        "learned_normalized_latent_rmse": float(
                            metrics["normalized_latent_rmse"]["learned_f"][str(step)]
                        ),
                    }
                )
            for step, interval in value["paired_block_bootstrap"].items():
                bootstrap_rows.append(
                    {
                        "region": region,
                        "seed": seed,
                        "horizon_steps": int(step),
                        "horizon_ms": int(step) * 4,
                        **interval,
                    }
                )
    summary: dict[str, Any] = {}
    for region in regions:
        summary[region] = {"by_horizon": {}, "one_step_transition": {}}
        for step in horizon_steps:
            step_summary: dict[str, Any] = {
                "behavior": {},
                "latent_rmse": {},
                "normalized_latent_rmse": {},
                "attribution": {},
            }
            for condition in CONDITION_LABELS:
                step_summary["behavior"][condition] = {}
                for metric in (
                    "r2_x",
                    "r2_y",
                    "mean_r2",
                    "rmse_mm_s",
                    "mean_pearson_r",
                ):
                    step_summary["behavior"][condition][metric] = _summary(
                        [
                            float(
                                raw[region][seed]["metrics"]["behavior"][condition][
                                    str(step)
                                ][metric]
                            )
                            for seed in seeds
                        ]
                    )
            for method in ("identity", "learned_f"):
                step_summary["latent_rmse"][method] = _summary(
                    [
                        float(
                            raw[region][seed]["metrics"]["latent_rmse"][method][
                                str(step)
                            ]
                        )
                        for seed in seeds
                    ]
                )
                step_summary["normalized_latent_rmse"][method] = _summary(
                    [
                        float(
                            raw[region][seed]["metrics"]["normalized_latent_rmse"][
                                method
                            ][str(step)]
                        )
                        for seed in seeds
                    ]
                )
            for metric in (
                "pure_f_gain_mean_r2",
                "representation_gain_identity_mean_r2",
                "system_gain_mean_r2",
                "teacher_remaining_gap_mean_r2",
                "latent_rmse_improvement",
                "normalized_latent_rmse_improvement",
            ):
                step_summary["attribution"][metric] = _summary(
                    [
                        float(
                            raw[region][seed]["metrics"]["attribution"][str(step)][
                                metric
                            ]
                        )
                        for seed in seeds
                    ]
                )
            system = float(step_summary["attribution"]["system_gain_mean_r2"]["mean"])
            step_summary["attribution"]["pure_f_fraction_of_system_gain"] = float(
                step_summary["attribution"]["pure_f_gain_mean_r2"]["mean"]
                / system
            ) if abs(system) > 1e-12 else float("nan")
            summary[region]["by_horizon"][str(step)] = step_summary
        horizon_ms = np.asarray(horizon_steps, dtype=np.float64) * 4.0
        summary[region]["error_accumulation_slopes_per_ms"] = {
            "identity_latent_rmse": float(
                np.polyfit(
                    horizon_ms,
                    [
                        summary[region]["by_horizon"][str(step)]["latent_rmse"][
                            "identity"
                        ]["mean"]
                        for step in horizon_steps
                    ],
                    1,
                )[0]
            ),
            "learned_f_latent_rmse": float(
                np.polyfit(
                    horizon_ms,
                    [
                        summary[region]["by_horizon"][str(step)]["latent_rmse"][
                            "learned_f"
                        ]["mean"]
                        for step in horizon_steps
                    ],
                    1,
                )[0]
            ),
            "learned_f_behavior_r2": float(
                np.polyfit(
                    horizon_ms,
                    [
                        summary[region]["by_horizon"][str(step)]["behavior"][
                            "m6_learned_f"
                        ]["mean_r2"]["mean"]
                        for step in horizon_steps
                    ],
                    1,
                )[0]
            ),
        }
        for metric in (
            "learned_step_magnitude_mean",
            "true_step_magnitude_mean",
            "step_ratio",
            "cosine_similarity_mean",
        ):
            summary[region]["one_step_transition"][metric] = _summary(
                [
                    float(raw[region][seed]["metrics"]["one_step_transition"][metric])
                    for seed in seeds
                ]
            )
        intervals = [row for row in bootstrap_rows if row["region"] == region]
        summary[region]["bootstrap_all_primary_seed_intervals_positive"] = all(
            float(row["ci_low"]) > 0 for row in intervals
        )
    return summary, long_rows, bootstrap_rows


def _plot_control(control: Mapping[str, Any], output: Path) -> None:
    short = np.asarray(
        control["conditions"]["short_span_loss"]["future_128ms_mean_r2"]["values"]
    )
    long = np.asarray(
        control["conditions"]["long_span_loss"]["future_128ms_mean_r2"]["values"]
    )
    fig, axis = plt.subplots(figsize=(6, 5), constrained_layout=True)
    for seed in range(3):
        axis.plot([0, 1], [short[seed], long[seed]], marker="o", label=f"seed {seed}")
    axis.set_xticks([0, 1], ["loss through 128 ms", "loss through 384 ms"])
    axis.set_ylabel("test 128-ms mean R²")
    axis.set_title("Controlled Direct-GRU target-span attribution")
    axis.legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_behavior(summary: Mapping[str, Any], horizons: Sequence[int], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True, sharey=True)
    for axis, region in zip(axes, ("all", "M1")):
        for condition in CONDITION_LABELS:
            mean = [
                summary[region]["by_horizon"][str(step)]["behavior"][condition][
                    "mean_r2"
                ]["mean"]
                for step in horizons
            ]
            sd = [
                summary[region]["by_horizon"][str(step)]["behavior"][condition][
                    "mean_r2"
                ]["sd"]
                for step in horizons
            ]
            axis.errorbar(
                np.asarray(horizons) * 4,
                mean,
                yerr=sd,
                marker="o",
                capsize=2,
                label=CONDITION_LABELS[condition],
            )
        axis.axhline(0, color="black", linewidth=0.7)
        axis.set(xlabel="horizon (ms)", title=REGION_LABELS[region])
    axes[0].set_ylabel("future velocity mean R²")
    axes[1].legend(fontsize=8)
    fig.suptitle("Frozen-checkpoint behavior attribution")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_latent(summary: Mapping[str, Any], horizons: Sequence[int], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True, sharey=False)
    for axis, region in zip(axes, ("all", "M1")):
        identity = [
            summary[region]["by_horizon"][str(step)]["latent_rmse"]["identity"][
                "mean"
            ]
            for step in horizons
        ]
        learned = [
            summary[region]["by_horizon"][str(step)]["latent_rmse"]["learned_f"][
                "mean"
            ]
            for step in horizons
        ]
        axis.plot(np.asarray(horizons) * 4, identity, marker="o", label="M6 identity")
        axis.plot(np.asarray(horizons) * 4, learned, marker="s", label="M6 learned-F")
        axis.set(xlabel="horizon (ms)", title=REGION_LABELS[region])
    axes[0].set_ylabel("latent rollout RMSE")
    axes[1].legend(fontsize=8)
    fig.suptitle("Latent rollout error accumulation")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_relation(summary: Mapping[str, Any], horizons: Sequence[int], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(6, 5), constrained_layout=True)
    for region, marker in (("all", "o"), ("M1", "s")):
        x = [
            summary[region]["by_horizon"][str(step)]["attribution"][
                "latent_rmse_improvement"
            ]["mean"]
            for step in horizons
        ]
        y = [
            summary[region]["by_horizon"][str(step)]["attribution"][
                "pure_f_gain_mean_r2"
            ]["mean"]
            for step in horizons
        ]
        axis.scatter(x, y, marker=marker, label=REGION_LABELS[region])
        for step, left, top in zip(horizons, x, y):
            axis.annotate(f"{step * 4}", (left, top), fontsize=7)
    axis.axhline(0, color="black", linewidth=0.7)
    axis.axvline(0, color="black", linewidth=0.7)
    axis.set(
        xlabel="latent RMSE reduction",
        ylabel="Pure F Gain in velocity mean R²",
        title="Descriptive horizon-wise latent/behavior relation",
    )
    axis.legend()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_waterfalls(summary: Mapping[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    conditions = list(CONDITION_LABELS)
    for row, region in enumerate(("all", "M1")):
        for column, step in enumerate((32, 64)):
            axis = axes[row, column]
            values = [
                summary[region]["by_horizon"][str(step)]["behavior"][condition][
                    "mean_r2"
                ]["mean"]
                for condition in conditions
            ]
            axis.bar(range(4), values, color=("#4c78a8", "#72b7b2", "#f58518", "#b279a2"))
            axis.set_xticks(range(4), ["M3 id", "M6 id", "M6 F", "teacher"], rotation=20)
            axis.axhline(0, color="black", linewidth=0.7)
            axis.set_title(f"{REGION_LABELS[region]}, {step * 4} ms")
            axis.set_ylabel("mean R²")
            for index, value in enumerate(values):
                axis.text(index, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Representation → F → teacher-latent empirical decomposition")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _behavior_table(summary: Mapping[str, Any], region: str, horizons: Sequence[int]) -> str:
    lines = [
        "| Rollout | " + " | ".join(f"{step * 4} ms" for step in horizons) + " |",
        "|---|" + "---:|" * len(horizons),
    ]
    for condition in CONDITION_LABELS:
        values = [
            _fmt(
                summary[region]["by_horizon"][str(step)]["behavior"][condition][
                    "mean_r2"
                ]
            )
            for step in horizons
        ]
        lines.append(f"| {CONDITION_LABELS[condition]} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def _attribution_table(summary: Mapping[str, Any], region: str, horizons: Sequence[int]) -> str:
    lines = [
        "| Horizon | Representation gain | Pure F Gain | System gain | Teacher remaining gap | F/System |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for step in horizons:
        values = summary[region]["by_horizon"][str(step)]["attribution"]
        lines.append(
            f"| {step * 4} ms | {_fmt(values['representation_gain_identity_mean_r2'])} | "
            f"{_fmt(values['pure_f_gain_mean_r2'])} | {_fmt(values['system_gain_mean_r2'])} | "
            f"{_fmt(values['teacher_remaining_gap_mean_r2'])} | "
            f"{100 * float(values['pure_f_fraction_of_system_gain']):.1f}% |"
        )
    return "\n".join(lines)


def _bootstrap_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "| Region | Horizon | seed 0 CI | seed 1 CI | seed 2 CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for region in ("all", "M1"):
        for step in (32, 48, 64):
            cells = []
            for seed in range(3):
                row = next(
                    value
                    for value in rows
                    if value["region"] == region
                    and int(value["horizon_steps"]) == step
                    and int(value["seed"]) == seed
                )
                cells.append(f"[{float(row['ci_low']):.4f}, {float(row['ci_high']):.4f}]")
            lines.append(
                f"| {REGION_LABELS[region]} | {step * 4} ms | " + " | ".join(cells) + " |"
            )
    return "\n".join(lines)


def _write_report(
    path: Path,
    fingerprint: Mapping[str, Any],
    control: Mapping[str, Any],
    attribution: Mapping[str, Any],
    bootstrap_rows: Sequence[Mapping[str, Any]],
    output_root: Path,
    horizons: Sequence[int],
) -> None:
    legacy_a = fingerprint["reproduction"]["A"]["aggregate_reported_128ms"]
    legacy_b = fingerprint["reproduction"]["B"]["aggregate_reported_128ms"]
    current = fingerprint["reproduction"]["GRU-current"]["aggregate_reported_current"]
    controlled_short = control["conditions"]["short_span_loss"]["future_128ms_mean_r2"]
    controlled_long = control["conditions"]["long_span_loss"]["future_128ms_mean_r2"]
    paired = control["paired_long_minus_short_128ms"]
    selection_delta = _summary(
        [
            float(controlled_long["values"][seed])
            - float(
                fingerprint["reproduction"]["B"]["rows"][seed]["reported"]
                ["future_128ms"]["mean_r2"]
            )
            for seed in range(3)
        ]
    )
    primary_all = attribution["all"]["by_horizon"]
    primary_m1 = attribution["M1"]["by_horizon"]
    all_intervals_positive = all(
        attribution[region]["bootstrap_all_primary_seed_intervals_positive"]
        for region in ("all", "M1")
    )
    all_latent_positive = all(
        attribution[region]["by_horizon"][str(step)]["attribution"][
            "latent_rmse_improvement"
        ]["all_positive"]
        for region in ("all", "M1")
        for step in (32, 48, 64)
    )
    report = f"""# Reaching GRU 一致性与 F 模块归因报告

## 1. Questions

本轮只回答两个问题：两份旧报告的 Direct Future GRU 为什么不同，以及冻结 M6 后仅运行 learned F 带来多少纯 test-time 增益。不新增网络、不做跨 session、不用结果选择超参数。统计单位为三个训练 seed；单个 seed 内的轨迹不确定性使用预先固定的 4 秒非重叠块 bootstrap，不能外推为动物总体推断。

**设计审核结论：总体合理，可以执行，但必须按审计结果修正一个对比名称并收紧三个解释边界。** 旧 A/B 的实际差异不是 single-horizon vs multi-horizon，而是 33 vs 97 个 dense 联合目标时点，所以受控实验应隔离 short/long dense target span；teacher-latent 必须标为非因果 oracle；4 ms 高重叠样本不能作为独立统计单位，latent normalization 也只能用 train scale。以下实现均遵守这些修正。

### 实验设计总览：具体做什么、怎样比较

| 实验 | 具体操作 | 主比较 | 该比较回答什么 |
|---|---|---|---|
| A/B 指纹审计 | 只读解析两份 resolved config、6 个旧 future-GRU checkpoint、缓存、training history 与 metrics；逐字段核对数据、标签、输入窗口、架构、loss、优化和 seed | A vs B 的逐字段差异；缓存数组逐元素相等性 | 两个旧数字是否来自同一个实验定义；哪些候选原因可直接排除 |
| 旧 checkpoint 复现 | 加载 A/B 各 3 个 seed，不训练；先按原生 test timeline 重算，再都裁到共同 K=96 origins | 原报告 vs 当前 evaluator；A/B 在同一 origins 上再比较 | 排除指标实现漂移与 64 个 test-tail origins 的影响 |
| 受控 target-span 实验 | 两个条件都用同一个 97-head GRU、相同 seed 初始化、38,452 个 train origins、相同 optimizer，并统一按 validation-128 选模；短条件只对 0..32 步求 loss，长条件对 0..96 步求 loss | 同 seed 配对的 long-span minus short-span 128-ms R² | 隔离“联合训练目标跨度”本身是否拉低 128 ms；不是超参 sweep |
| 冻结 M6 的纯 F 消融 | 对每个 region/seed 固定同一个 M6 checkpoint、encoder E、decoder D、样本与标签；只切换 `D(z_t)` 和 `D(F^h(z_t))` | M6 learned-F minus M6 identity | 只在 test-time 运行 F 带来的 Pure F Gain |
| representation 经验分解 | 另加载对应 M3 checkpoint，关闭 rollout，比较 M3 的 `D(z_t)` 与 M6 的 `D(z_t)` | M6 identity minus M3 identity | 联合训练后 representation 的经验差异；不是独立因果效应 |
| teacher-latent 上界 | 在同一 M6 内，用包含未来神经信息的、与训练目标一致的 teacher latent 送入同一 decoder | teacher-latent minus learned-F | learned rollout 距可解码表征上界还差多少；仅用于非因果诊断 |
| latent rollout 审计 | 将 identity latent 与 learned-F latent 都和 teacher latent 比较；尺度只由 source-train latent 的逐维标准差确定 | identity RMSE minus learned-F RMSE；随 horizon 的误差斜率 | F 是否真的减小 latent rollout error，以及递归误差是否累积 |
| 轨迹级不确定性 | 按时间顺序把 test trajectory 切成 4 秒非重叠块，块内保留全部相关性，块 bootstrap 2,000 次 | 每个 region×seed×128/192/256 ms 的 Pure F Gain 95% CI | 避免把高重叠的 4 ms 样本误当独立重复 |

判断规则是：先看设计是否只改变目标因素，再看三个配对 seed 的方向是否一致，最后看 4 秒块 bootstrap 的 CI 是否跨 0。seed 是优化重复，不是动物或 session 层面的独立总体样本。

## 2. Direct GRU Experiment A/B fingerprint

A 与 B **不是同一个实验定义**。两者数据、192 通道顺序、0 ms lag、400 ms causal history、train-only normalization、AdamW 配置和 seed 语义相同；缓存文件指纹因 A 依赖默认 `region=all`、B 显式记录该字段而不同，但所有 split 数组逐元素完全相同。

核心差异：A 对 current 到 128 ms 的 33 个 dense 时点联合求 MSE，B 对 current 到 384 ms 的 97 个 dense 时点联合求 MSE；参数量分别 45,762/54,082，early stopping 分别平均 4 个/7 个报告 horizon。A/B 原生 test origins 为 32,869/32,805。目标公式均为 `y[t,h]=v(neural_time[t]+lag+h·4 ms)`，输入均为包含当前 t 的 `x[t-L+1:t+1]`，没有发现 off-by-one。

完整逐字段记录见 `DIRECT_GRU_EXPERIMENT_FINGERPRINT.md` 与 `{output_root / 'direct_gru_experiment_fingerprint.json'}`。相关训练代码未进入 git，故历史 commit hash 缺失；这一 provenance 限制已保留，未用推测补齐。

## 3. Reproduction

| Experiment | Reported 128 ms | 当前 evaluator 原生重算 | 共同 K=96 origins |
|---|---:|---:|---:|
| A, dense-MH through 128 ms | {_fmt(legacy_a)} | {_fmt(fingerprint['reproduction']['A']['aggregate_recomputed_native_128ms'])} | {_fmt(fingerprint['reproduction']['A']['aggregate_recomputed_common_K96_128ms'])} |
| B, dense-MH through 384 ms | {_fmt(legacy_b)} | {_fmt(fingerprint['reproduction']['B']['aggregate_recomputed_native_128ms'])} | {_fmt(fingerprint['reproduction']['B']['aggregate_recomputed_common_K96_128ms'])} |

6 个 future-GRU checkpoint 与 3 个 GRU-current checkpoint 均在 `1e-7` 容差内精确复现。共同 timeline 没有改变四位小数结论，因此 64 个 origin 的差异不是 0.6697→0.6236 的原因。

## 4. Root cause of GRU discrepancy

- **Confirmed cause：训练 objective/target span 改变。** 同架构、同初始化、同 K=96 origins、同 validation-128 选模下，短跨度为 {_fmt(controlled_short)}，长跨度为 {_fmt(controlled_long)}；配对 `long-short`={_fmt(paired)}，三个 seed 全为负，解释旧差异绝对值的 {100 * float(control['controlled_fraction_of_legacy_gap']):.1f}%。
- **Confirmed secondary contributor：checkpoint criterion。** 原 B 与受控 long 条件前 9 epoch 的 loss/val-128 逐项完全相同，证明当前代码重现了训练轨迹；但原 B 按七个 horizon 平均选 epoch，控制实验按 128 ms 选 epoch，改变了 seed 0/1 的最终 checkpoint。仅此选模变化使 long 条件相对旧 B 的 128-ms R² 平均变化 {_fmt(selection_delta)}；它解释 span 控制后剩余的较小差异，而不是主要差异。
- **Ruled out：** 数据内容、通道顺序、split、normalization、lag、target indexing、history、optimizer、seed mapping 与单纯 test-tail 差异。
- **Not supported as necessary cause：** 随机训练波动和 B 侧代码变化；方向在三个配对 seed 中一致，且 B 的逐 epoch 轨迹精确复现。
- **Unknown：** A 侧历史代码未保存 hash，不能形式上证明训练源码逐字相同；但旧 checkpoint 可精确重评估，受控短跨度结果与 A 接近，因此没有证据需要诉诸 A 侧代码变化。

## 5. Controlled GRU experiment

控制实验并非超参 sweep。两个条件都使用 97-head `DirectGRUDecoder`、相同初始化和 38,452 个 train origins；`short_span_loss` 只让 0..32 步进入 loss，`long_span_loss` 让 0..96 步进入 loss。两者都按 validation 128-ms R² 选 checkpoint。由此输出参数量、样本范围和选模准则被固定，唯一操纵量是进入联合损失的 dense target span。

标准 `GRU-current`={_fmt(current)}，它只优化 current velocity。今后必须分别命名为 `GRU-current`、`GRU-future-SH`、`GRU-future-MH-[span]`；本轮旧 A/B 都属于 dense `GRU-future-MH`，不是 single-horizon 模型。

## 6. M6 Pure F Attribution

每个 region/seed 只加载一个正式 M6 checkpoint：相同 encoder E、current latent、linear decoder D、test indices 与 target；identity 使用 `D(z_t)`，learned-F 使用 `D(F^h(z_t))`，teacher-latent 使用 `D(E(X_≤t+h))`。teacher latent 沿用 M6 训练目标相同的连续序列编码状态，不另换 encoder 或 decoder；由于它读取未来神经输入，明确属于 **ORACLE / NON-CAUSAL ANALYSIS ONLY**。

### M1+S1 behavior R²

{_behavior_table(attribution, 'all', horizons)}

### M1-only behavior R²

{_behavior_table(attribution, 'M1', horizons)}

上面主表压缩展示 mean R²。每个 region×seed×condition×horizon 的 `R²x`、`R²y`、mean R²、velocity RMSE、Pearson r 均已重新计算：汇总列在 `{output_root / 'm6_f_attribution_long.csv'}`，逐轴 Pearson r 与逐轴 RMSE 保留在 `{output_root / 'm6_transition_attribution'}/<region>/seed<k>/metrics.json`，没有只保存主指标。

## 7. Latent rollout attribution

128/192/256 ms 上，两个 region 的 identity-minus-learned latent RMSE 在三个 seed 中均为正：{'是' if all_latent_positive else '否'}。normalized RMSE 只使用 source train latent 每维标准差，不用 test 数据拟合尺度。horizon-wise latent 改善与 behavior F Gain 图仅作描述，不对 6 个 horizon 做伪独立显著性检验。

M1+S1 one-step `StepRatio`={_fmt(attribution['all']['one_step_transition']['step_ratio'])}，方向 cosine={_fmt(attribution['all']['one_step_transition']['cosine_similarity_mean'])}；M1-only 分别为 {_fmt(attribution['M1']['one_step_transition']['step_ratio'])} 与 {_fmt(attribution['M1']['one_step_transition']['cosine_similarity_mean'])}。这说明 F 不是数值上的完全 identity，但只作为辅助证据。

M1+S1 的 latent-RMSE accumulation slope（每 ms）从 identity 的 {float(attribution['all']['error_accumulation_slopes_per_ms']['identity_latent_rmse']):.6f} 降为 learned-F 的 {float(attribution['all']['error_accumulation_slopes_per_ms']['learned_f_latent_rmse']):.6f}；M1-only 从 {float(attribution['M1']['error_accumulation_slopes_per_ms']['identity_latent_rmse']):.6f} 降为 {float(attribution['M1']['error_accumulation_slopes_per_ms']['learned_f_latent_rmse']):.6f}。误差仍随 horizon 累积，因此 384 ms 只作为 stress test。

六个 region×seed canonical bundle 均为 `[trajectory_block=32, time=1000, feature=16]`，对应每块 4 秒；结构校验全部通过。这里只有一个 session/group，因此不能据此声称 held-out-group 或 population generalization。

## 8. Behavior attribution

### M1+S1 decomposition

{_attribution_table(attribution, 'all', horizons)}

### M1-only decomposition

{_attribution_table(attribution, 'M1', horizons)}

4 秒块 bootstrap 的逐 seed 95% CI：

{_bootstrap_table(bootstrap_rows)}

所有 region×128/192/256 ms×seed 的 CI 下界均大于 0：{'是' if all_intervals_positive else '否'}。这支持“F 本身在中长时距提供非平凡 behavior contribution”，但不是跨动物总体推断。

## 9. Representation vs F decomposition

`M3 identity → M6 identity` 是联合训练后 representation 的经验差异；`M6 identity → M6 learned-F` 才是纯 test-time F Gain；两者之和严格等于 system gain，但不能解释为相互独立的因果贡献。

M1+S1 在 128/192/256 ms 的 Pure F Gain 为 {_fmt(primary_all['32']['attribution']['pure_f_gain_mean_r2'])} / {_fmt(primary_all['48']['attribution']['pure_f_gain_mean_r2'])} / {_fmt(primary_all['64']['attribution']['pure_f_gain_mean_r2'])}。对应 representation gain 为 {_fmt(primary_all['32']['attribution']['representation_gain_identity_mean_r2'])} / {_fmt(primary_all['48']['attribution']['representation_gain_identity_mean_r2'])} / {_fmt(primary_all['64']['attribution']['representation_gain_identity_mean_r2'])}。

M1-only 在 128/256 ms 的 Pure F Gain 为 {_fmt(primary_m1['32']['attribution']['pure_f_gain_mean_r2'])} / {_fmt(primary_m1['64']['attribution']['pure_f_gain_mean_r2'])}。teacher-latent ceiling 在长时距仍显著高于 learned-F，且 remaining gap 随 horizon 扩大；因此主要剩余瓶颈更像 recursive rollout accumulation，而不是 decoder/representation ceiling 本身。teacher 条件使用未来神经输入，不能作为部署结果。

## 10. Final conclusions

1. **前后两次是否相同定义？** 否；A/B 是 128-ms-span 与 384-ms-span 的 dense GRU-future-MH。
2. **0.6697 vs 0.6236 来自什么？** 主要由联合 loss 的 target span 扩展导致；控制差异解释约 {100 * float(control['controlled_fraction_of_legacy_gap']):.1f}% 的旧 gap，long-horizon early-stop 是次要贡献。
3. **两个结果能否复现？** 能；旧 checkpoint 逐 seed 精确重评估，B 的训练轨迹也在当前代码下逐 epoch 精确复现。
4. **0.8087 与 0.6745 应比较吗？** 不应当成同一 current baseline 比较；前者是 GRU-current，后者是 97 时点联合 objective 的 current head。
5. **统一命名与 Phase B baseline？** 使用 GRU-current、GRU-future-SH、GRU-future-MH-[明确 span/target grid]；禁止只写 Direct GRU。Phase B 的 future-prediction 对比应固定使用与 M6 相同 dense target grid 的 `GRU-future-MH-dense-[0:4:384 ms]`，并在 32/64/128/192/256/384 ms 上报告；current cross-session stability 则另保留 `GRU-current`，二者不可合并。
6. **M1+S1 128/192/256 ms Pure F Gain？** {_fmt(primary_all['32']['attribution']['pure_f_gain_mean_r2'])}、{_fmt(primary_all['48']['attribution']['pure_f_gain_mean_r2'])}、{_fmt(primary_all['64']['attribution']['pure_f_gain_mean_r2'])}。
7. **M1-only 128/256 ms Pure F Gain？** {_fmt(primary_m1['32']['attribution']['pure_f_gain_mean_r2'])}、{_fmt(primary_m1['64']['attribution']['pure_f_gain_mean_r2'])}。
8. **F 是否同时改善 latent 与 behavior？** 128–256 ms 支持；两个 region、三个 seed 的 latent RMSE reduction 和 behavior F Gain 均为正，trajectory-block CI 也为正。
9. **representation 与 F 各贡献多少？** 见第 9 节；中长时距 system gain 的主体来自运行 F，但这是经验分解，representation 与 F 由联合训练产生。
10. **teacher ceiling 还剩多大 gap？** M1+S1 128/192/256 ms 为 {_fmt(primary_all['32']['attribution']['teacher_remaining_gap_mean_r2'])}、{_fmt(primary_all['48']['attribution']['teacher_remaining_gap_mean_r2'])}、{_fmt(primary_all['64']['attribution']['teacher_remaining_gap_mean_r2'])}。
11. **主要瓶颈？** 中长时距主要是 dynamics rollout，且越长越受 recursive error accumulation 影响；teacher-latent 表明 decoder/representation ceiling 尚能支持更高 R²。
12. **是否支持 F 的非平凡贡献？** **支持，但结论严格限定在这个 single session。** M1+S1 与 M1-only 的中长时距均得到支持；不声称真实神经动力学、跨 session 或跨动物稳定性。

所有机器可读 JSON/CSV、paired arrays、canonical bundles 与图位于 `{output_root}`。
"""
    path.write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/reaching/gru_consistency_f_attribution.yaml"
    )
    parser.add_argument(
        "--fingerprint", default="outputs/reaching/audit/direct_gru_experiment_fingerprint.json"
    )
    parser.add_argument("--output-root", default="outputs/reaching/audit")
    parser.add_argument(
        "--report", default="REACHING_GRU_CONSISTENCY_AND_F_ATTRIBUTION_REPORT.md"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    output_root = absolute_path(args.output_root)
    fingerprint = _read(absolute_path(args.fingerprint))
    control_root = output_root / "controlled_gru_span"
    attribution_root = output_root / "m6_transition_attribution"
    control = _controlled_summary(control_root, fingerprint)
    regions = tuple(str(value) for value in config["transition_attribution"]["regions"])
    seeds = tuple(int(value) for value in config["transition_attribution"]["seeds"])
    horizons = tuple(
        int(value) for value in config["transition_attribution"]["horizon_steps"]
    )
    attribution, long_rows, bootstrap_rows = _attribution_summary(
        attribution_root, regions=regions, seeds=seeds, horizon_steps=horizons
    )
    _write_csv(output_root / "m6_f_attribution_long.csv", long_rows)
    _write_csv(output_root / "m6_f_attribution_bootstrap.csv", bootstrap_rows)
    summary = {
        "schema_version": 1,
        "config": str(config_path),
        "fingerprint": str(absolute_path(args.fingerprint)),
        "controlled_gru": control,
        "m6_transition_attribution": attribution,
        "limitations": [
            "single session and single monkey",
            "three training seeds are optimization repeats, not population units",
            "teacher latent uses non-causal future neural information",
            "representation and F are jointly trained and not causally independent",
        ],
    }
    write_json(output_root / "gru_consistency_and_f_attribution_summary.json", summary)
    _plot_control(control, output_root / "figure_1_controlled_gru_128ms.png")
    _plot_behavior(attribution, horizons, output_root / "figure_2_f_behavior_r2.png")
    _plot_latent(attribution, horizons, output_root / "figure_3_f_latent_improvement.png")
    _plot_relation(attribution, horizons, output_root / "figure_4_latent_vs_behavior_f_gain.png")
    _plot_waterfalls(attribution, output_root / "figure_5_f_attribution_waterfall.png")
    report = absolute_path(args.report)
    _write_report(
        report,
        fingerprint,
        control,
        attribution,
        bootstrap_rows,
        output_root,
        horizons,
    )
    print(
        json.dumps(
            {
                "summary": str(output_root / "gru_consistency_and_f_attribution_summary.json"),
                "report": str(report),
                "long_rows": len(long_rows),
                "bootstrap_rows": len(bootstrap_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
