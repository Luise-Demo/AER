"""Aggregate reaching experiments and write the Chinese single-session report."""

from __future__ import annotations

import argparse

from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json


ARM_LABELS = {
    "m3_no_dynamics": "M3 latent / no dynamics",
    "m4_one_step": "M4 one-step linear dynamics",
    "m5_multi_step": "M5 multi-step linear dynamics",
    "m6_multi_step_future": "M6 linear + future velocity",
    "m6_nonlinear_future": "M6 nonlinear + future velocity",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/dynamics.yaml")
    parser.add_argument("--session", default="indy_20160411_02")
    parser.add_argument("--experiment-dir")
    parser.add_argument("--report", default="REACHING_SINGLE_SESSION_BASELINE_REPORT.md")
    return parser.parse_args()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _seed_metrics(directory: Path) -> list[dict[str, Any]]:
    return [_read(path) for path in sorted(directory.glob("seed*/metrics.json"))]


def _nested(value: Mapping[str, Any], keys: Sequence[str]) -> float:
    current: Any = value
    for key in keys:
        current = current[key]
    return float(current)


def _summary(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan")}
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
    }


def _metric_summary(rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, float | int]:
    return _summary(_nested(row, keys) for row in rows)


def _fmt(value: Mapping[str, float | int], digits: int = 4) -> str:
    if int(value["n"]) == 0:
        return "NA"
    if int(value["n"]) == 1:
        return f"{float(value['mean']):.{digits}f}"
    return f"{float(value['mean']):.{digits}f} ± {float(value['sd']):.{digits}f}"


def _single(value: float) -> dict[str, float | int]:
    return {"n": 1, "mean": float(value), "sd": 0.0}


def _future_summary(
    rows: Sequence[Mapping[str, Any]],
    prefix: Sequence[str],
    steps: Sequence[int],
    metric: str,
) -> dict[int, dict[str, float | int]]:
    return {
        int(step): _metric_summary(rows, [*prefix, str(step), metric])
        for step in steps
    }


def _plot_future(
    curves: Mapping[str, Mapping[int, Mapping[str, float | int]]],
    stride_ms: float,
    output: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    for label, values in curves.items():
        steps = sorted(values)
        x = np.asarray(steps) * float(stride_ms)
        mean = np.asarray([values[step]["mean"] for step in steps], dtype=float)
        sd = np.asarray([values[step]["sd"] for step in steps], dtype=float)
        axis.plot(x, mean, marker="o", label=label)
        if np.any(sd > 0):
            axis.fill_between(x, mean - sd, mean + sd, alpha=0.15)
    axis.axhline(0.0, color="black", linewidth=0.7)
    axis.set(
        xlabel="prediction horizon (ms)",
        ylabel="test future velocity mean R²",
        title="Causal future-velocity prediction",
    )
    axis.legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_autocorrelation_ablation(
    curves: Mapping[str, Mapping[str, Sequence[float]]], output: Path
) -> None:
    fig, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    for label, values in curves.items():
        axis.plot(values["lag_ms"], values["value"], label=label)
    axis.axhline(0.0, color="black", linewidth=0.7)
    axis.set(
        xlabel="lag (ms)",
        ylabel="mean feature autocorrelation",
        title="Raw features and latent autocorrelation ablation (seed 0)",
    )
    axis.legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    output = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    output.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(output)


def build_report(
    config: Mapping[str, Any], experiment: Path, sanity: Mapping[str, Any]
) -> tuple[str, dict[str, Any]]:
    steps = tuple(int(value) for value in config["evaluation"]["future_horizon_steps"])
    stride_ms = float(config["preprocessing"]["stride_ms"])
    ridge = _read(experiment / "ridge" / "metrics.json")
    persistence = _read(experiment / "persistence" / "metrics.json")
    gru_rows = _seed_metrics(experiment / "gru")
    direct_future_rows = _seed_metrics(experiment / "direct_future_gru")
    arm_rows = {
        arm: _seed_metrics(experiment / "latent" / arm)
        for arm in ARM_LABELS
    }
    missing = {
        "gru": 3 - len(gru_rows),
        "direct_future_gru": 3 - len(direct_future_rows),
        **{arm: 3 - len(rows) for arm, rows in arm_rows.items()},
    }
    completed_seeds = sorted(
        int(row["seed"]) for row in arm_rows["m6_multi_step_future"]
    )

    current_rows = [
        [
            "M0 velocity persistence (uses previous true behavior)",
            f"{persistence['test']['current']['r2_x']:.4f}",
            f"{persistence['test']['current']['r2_y']:.4f}",
            f"{persistence['test']['current']['mean_r2']:.4f}",
            f"{persistence['test']['current']['rmse_mm_s']:.2f}",
            f"{persistence['test']['current']['mean_pearson_r']:.4f}",
        ],
        [
            "M1 Wiener/Ridge",
            f"{ridge['test']['r2_x']:.4f}",
            f"{ridge['test']['r2_y']:.4f}",
            f"{ridge['test']['mean_r2']:.4f}",
            f"{ridge['test']['rmse_mm_s']:.2f}",
            f"{ridge['test']['mean_pearson_r']:.4f}",
        ],
        [
            "M2 direct GRU",
            _fmt(_metric_summary(gru_rows, ["test", "r2_x"])),
            _fmt(_metric_summary(gru_rows, ["test", "r2_y"])),
            _fmt(_metric_summary(gru_rows, ["test", "mean_r2"])),
            _fmt(_metric_summary(gru_rows, ["test", "rmse_mm_s"]), 2),
            _fmt(_metric_summary(gru_rows, ["test", "mean_pearson_r"])),
        ],
    ]
    for arm, label in ARM_LABELS.items():
        rows = arm_rows[arm]
        current_rows.append(
            [
                label,
                _fmt(_metric_summary(rows, ["test", "current", "r2_x"])),
                _fmt(_metric_summary(rows, ["test", "current", "r2_y"])),
                _fmt(_metric_summary(rows, ["test", "current", "mean_r2"])),
                _fmt(_metric_summary(rows, ["test", "current", "rmse_mm_s"]), 2),
                _fmt(_metric_summary(rows, ["test", "current", "mean_pearson_r"])),
            ]
        )

    persistence_curve = {
        step: _single(persistence["test"]["future"][str(step)]["mean_r2"])
        for step in steps
    }
    future_curves: dict[str, dict[int, dict[str, float | int]]] = {
        "True-velocity persistence": persistence_curve,
        "Direct future GRU": _future_summary(
            direct_future_rows, ["test", "future_velocity"], steps, "mean_r2"
        ),
        "M3 identity latent": _future_summary(
            arm_rows["m3_no_dynamics"],
            ["test", "future_velocity", "identity"],
            steps,
            "mean_r2",
        ),
        "M4 one-step learned": _future_summary(
            arm_rows["m4_one_step"],
            ["test", "future_velocity", "learned"],
            steps,
            "mean_r2",
        ),
        "M5 multi-step learned": _future_summary(
            arm_rows["m5_multi_step"],
            ["test", "future_velocity", "learned"],
            steps,
            "mean_r2",
        ),
        "M6 linear + behavior": _future_summary(
            arm_rows["m6_multi_step_future"],
            ["test", "future_velocity", "learned"],
            steps,
            "mean_r2",
        ),
        "M6 nonlinear + behavior": _future_summary(
            arm_rows["m6_nonlinear_future"],
            ["test", "future_velocity", "learned"],
            steps,
            "mean_r2",
        ),
    }
    future_rows = [
        [label, *[_fmt(values[step]) for step in steps]]
        for label, values in future_curves.items()
    ]
    future_rmse_curves: dict[str, dict[int, dict[str, float | int]]] = {
        "True-velocity persistence": {
            step: _single(persistence["test"]["future"][str(step)]["rmse_mm_s"])
            for step in steps
        },
        "Direct future GRU": _future_summary(
            direct_future_rows, ["test", "future_velocity"], steps, "rmse_mm_s"
        ),
        "M3 identity latent": _future_summary(
            arm_rows["m3_no_dynamics"],
            ["test", "future_velocity", "identity"],
            steps,
            "rmse_mm_s",
        ),
        "M4 one-step learned": _future_summary(
            arm_rows["m4_one_step"],
            ["test", "future_velocity", "learned"],
            steps,
            "rmse_mm_s",
        ),
        "M5 multi-step learned": _future_summary(
            arm_rows["m5_multi_step"],
            ["test", "future_velocity", "learned"],
            steps,
            "rmse_mm_s",
        ),
        "M6 linear + behavior": _future_summary(
            arm_rows["m6_multi_step_future"],
            ["test", "future_velocity", "learned"],
            steps,
            "rmse_mm_s",
        ),
        "M6 nonlinear + behavior": _future_summary(
            arm_rows["m6_nonlinear_future"],
            ["test", "future_velocity", "learned"],
            steps,
            "rmse_mm_s",
        ),
    }
    future_rmse_rows = [
        [label, *[_fmt(values[step], 2) for step in steps]]
        for label, values in future_rmse_curves.items()
    ]

    latent_rows = []
    for arm in ("m4_one_step", "m5_multi_step", "m6_multi_step_future", "m6_nonlinear_future"):
        learned = {
            step: _metric_summary(
                arm_rows[arm], ["test", "latent_rmse", "learned", str(step)]
            ) for step in steps
        }
        identity = {
            step: _metric_summary(
                arm_rows[arm], ["test", "latent_rmse", "identity", str(step)]
            ) for step in steps
        }
        latent_rows.append(
            [ARM_LABELS[arm] + " / learned", *[_fmt(learned[step], 4) for step in steps]]
        )
        latent_rows.append(
            [ARM_LABELS[arm] + " / identity", *[_fmt(identity[step], 4) for step in steps]]
        )

    m3_current = _metric_summary(arm_rows["m3_no_dynamics"], ["test", "current", "mean_r2"])
    gru_current = _metric_summary(gru_rows, ["test", "mean_r2"])
    m4_128 = future_curves["M4 one-step learned"][32]
    m4_identity_128 = _future_summary(
        arm_rows["m4_one_step"], ["test", "future_velocity", "identity"], steps, "mean_r2"
    )[32]
    m5_128 = future_curves["M5 multi-step learned"][32]
    m6_128 = future_curves["M6 linear + behavior"][32]
    nonlinear_128 = future_curves["M6 nonlinear + behavior"][32]
    direct_128 = future_curves["Direct future GRU"][32]
    diagnostics_path = experiment / "latent" / "m6_nonlinear_future" / "seed0" / "diagnostics" / "diagnostic_metrics.json"
    diagnostic = _read(diagnostics_path) if diagnostics_path.exists() else {}
    pca_ratio = diagnostic.get("pca_explained_variance_ratio", [float("nan"), float("nan")])
    autocorrelation_curves: dict[str, dict[str, Sequence[float]]] = {}
    diagnostic_rows: dict[str, Mapping[str, Any]] = {}
    for arm, label in ARM_LABELS.items():
        path = experiment / "latent" / arm / "seed0" / "diagnostics" / "diagnostic_metrics.json"
        if path.exists():
            diagnostic_rows[arm] = _read(path)
            ac = diagnostic_rows[arm]["autocorrelation"]
            autocorrelation_curves[label] = {
                "lag_ms": ac["lag_ms"], "value": ac["latent"]
            }
    if diagnostic_rows:
        first = next(iter(diagnostic_rows.values()))["autocorrelation"]
        autocorrelation_curves = {
            "Normalized spike features": {
                "lag_ms": first["lag_ms"], "value": first["raw_spikes"]
            },
            **autocorrelation_curves,
        }
    ac_horizons = (16, 64, 128, 256)
    ac_table_rows = []
    for label, curve in autocorrelation_curves.items():
        lag = np.asarray(curve["lag_ms"], dtype=float)
        value = np.asarray(curve["value"], dtype=float)
        ac_table_rows.append(
            [
                label,
                *[f"{value[int(np.argmin(np.abs(lag - horizon)))]:.4f}" for horizon in ac_horizons],
            ]
        )

    train_seconds = sanity["splits"]["train"]["duration_s"]
    validation_seconds = sanity["splits"]["validation"]["duration_s"]
    test_seconds = sanity["splits"]["test"]["duration_s"]
    seed_note = f"完成 seeds={completed_seeds}" if not any(value > 0 for value in missing.values()) else f"当前已完成 seeds={completed_seeds}；缺失计数={missing}"
    report = f"""# O'Doherty / Sabes 单 session 连续运动学解码报告

## 结论摘要

本报告针对 `{sanity['session_name']}` 建立了 causal `threshold crossings -> 2D fingertip velocity` 流水线。数据与 Stage 1 baseline 检查通过；{seed_note}。

- **数据 pipeline：支持。** 时间戳为 {sanity['behavior_sampling_rate_hz']:.1f} Hz，神经特征为 {sanity['neural_feature_sampling_rate_hz']:.1f} Hz；所有 split 无 NaN/Inf，归一化仅使用 train；sequence 和 future horizon 均被限制在各自 split 内。
- **GRU 优于线性 decoder：支持。** Ridge test mean R²={ridge['test']['mean_r2']:.4f}，direct GRU={_fmt(gru_current)}。
- **16 维 latent 保留主要解码信息：支持。** M3 test current mean R²={_fmt(m3_current)}，没有低于 direct GRU。
- **learned dynamics 超越 identity：部分支持。** M4 one-step 在 128 ms 仅从 {_fmt(m4_identity_128)} 提高到 {_fmt(m4_128)}；M5 multi-step 提高到 {_fmt(m5_128)}，说明 one-step 主要受连续性/平滑支配，而 multi-step 约束提供了额外信息。
- **future behavioral loss：部分支持。** linear M6 的 128 ms R²={_fmt(m6_128)}；nonlinear M6={_fmt(nonlinear_128)}。但 direct future GRU 在 128 ms 达到 {_fmt(direct_128)}，显式 dynamics 没有在最长 horizon 稳定胜出。

## 1. Dataset

- Session：`{sanity['session_name']}`（Indy；M1 96 + S1 96，共 {sanity['num_neural_channels']} electrodes）
- 记录时长：{sanity['recording_duration_s']:.3f} s；行为样本：{sanity['num_behavior_samples']}
- train/validation/test：{train_seconds:.3f}/{validation_seconds:.3f}/{test_seconds:.3f} s（70/15/15，严格按时间）
- 原始 unit 事件：{sanity['num_raw_unit_events']:,}；按 electrode 合并并去重后：{sanity['num_unique_channel_events']:,}
- 行为范围：x={sanity['position_range_mm']['min'][0]:.2f}..{sanity['position_range_mm']['max'][0]:.2f} mm，y={sanity['position_range_mm']['min'][1]:.2f}..{sanity['position_range_mm']['max'][1]:.2f} mm
- 行为范围外 spike：{sanity['events_outside_behavior_range']:,}，未进入任何 bin；这属于记录边界诊断，不被静默截入模型。

## 2. Preprocessing 与防泄漏

每个 electrode 合并 hash 与 sorted unit 的 event streams、去除同 channel 同 timestamp 重复值，从而丢弃跨 session 不稳定的 unit identity。对时间 t 使用闭区间 `[t-28 ms, t]` 计数，stride=4 ms。`finger_pos` 按数据说明从 `(z,-x,-y) cm` 映射到 cursor-aligned `(x,y) mm`。本 session 没有直接 velocity，因此在 **每个 split 内部** 使用 `numpy.gradient(..., edge_order=2)` 计算，未平滑。

行为 lag 只在 validation 上选择；0/50/100/150/200 ms 的 Ridge validation mean R² 依次为 {', '.join(f"{row['validation']['mean_r2']:.4f}" for row in ridge['lag_selection'])}，最终选择 {ridge['selected_behavior_lag_ms']:.0f} ms。50/150 ms 通过行为标签插值实现，没有强制舍入到 4 ms 网格。

神经、velocity 和可选 position 的 mean/std 仅由 train 估计。窗口先按连续时间切 split，再在 split 内构造；训练 future sample 的完整 `t:t+K` 必须留在 train。评估只取每个 causal window 的最后一个 current prediction，重复 timeline index 会显式合并。

## 3. 模型与主要超参数

- Ridge：history={ridge['selected']['fit']['history_ms']:.0f} ms，tap stride={ridge['selected']['fit']['tap_stride_ms']:.0f} ms，alpha={ridge['selected']['fit']['alpha']:.1f}，features={ridge['selected']['fit']['feature_dim']}，parameters={ridge['selected']['fit']['parameter_count']}。
- Direct GRU：`192 -> 64 projection -> GRU(64) -> Linear(2)`，causal sequence=400 ms。
- Latent：`192 -> 64 projection -> GRU(64) -> Linear(16)`；velocity decoder 始终为 `Linear(16,2)`。
- Linear dynamics：discrete `z[t+1]=A z[t]+b`，identity 初始化。Nonlinear dynamics：`Linear(16,32)-SiLU-Linear(32,16)` residual field，`dt=0.004 s`。
- M4 训练 K=1；M5/M6 训练 K=32（128 ms）。M5 使用 `L_decode + L_latent`，M6 另加 `L_future_velocity`；future latent target 使用 stop-gradient。
- 参数量：direct GRU={int(gru_rows[0]['parameter_count']) if gru_rows else 'NA'}；M3={int(arm_rows['m3_no_dynamics'][0]['parameter_count']) if arm_rows['m3_no_dynamics'] else 'NA'}；M4={int(arm_rows['m4_one_step'][0]['parameter_count']) if arm_rows['m4_one_step'] else 'NA'}；M5={int(arm_rows['m5_multi_step'][0]['parameter_count']) if arm_rows['m5_multi_step'] else 'NA'}；linear M6={int(arm_rows['m6_multi_step_future'][0]['parameter_count']) if arm_rows['m6_multi_step_future'] else 'NA'}；nonlinear M6={int(arm_rows['m6_nonlinear_future'][0]['parameter_count']) if arm_rows['m6_nonlinear_future'] else 'NA'}。

## 4. Current velocity decoding

{_table(['Model', 'R²x', 'R²y', 'mean R²', 'RMSE mm/s', 'Pearson r'], current_rows)}

注意：M0 current persistence 使用前一时刻真实 velocity，不是可独立部署的 spikes-only decoder；它只量化 4 ms 时间平滑上限。

## 5. Future velocity prediction

以下为 test mean R²；神经模型报告 seed mean ± SD。

{_table(['Model', *[f'{int(step * stride_ms)} ms' for step in steps]], future_rows)}

对应的 velocity RMSE（mm/s）如下：

{_table(['Model', *[f'{int(step * stride_ms)} ms' for step in steps]], future_rmse_rows)}

最长 horizon 上，nonlinear M6 比其自身 identity 明显更好，但仍未稳定超过 direct multi-horizon GRU。因此显式 dynamics 的优势不能表述为“普遍超越普通 GRU 时间建模”。

## 6. Latent rollout ablation

{_table(['Model/control', *[f'{int(step * stride_ms)} ms' for step in steps]], latent_rows)}

M4 的 one-step latent loss 很小，但长 rollout 的 behavior 增益有限；M5/M6 同时降低长 horizon latent RMSE 与提高 future velocity R²，说明 multi-step 约束缓解了纯 identity 退化。nonlinear M6 的 latent RMSE 改善大于 behavior R² 改善，属于“representation prediction improved but behavior prediction did not improve proportionally”。

## 7. Diagnostics

- PCA basis 只在 train latent 上拟合，再投影 test；nonlinear M6 seed0 的前两 PC 解释率为 {pca_ratio[0]:.4f}/{pca_ratio[1]:.4f}。PCA 颜色图仅显示连续运动变量结构，不作为 dynamics 主证据。
- 已保存 normalized spike features 与 latent autocorrelation。若 latent autocorrelation 提高而 future R² 不提高，解释为平滑而非状态演化。
- vector field 绘制 `F(z)-z` 经 train-PCA 投影的 quiver；它是 learned-state qualitative visualization，不解释为真实神经动力学。
- 8 个 movement-direction bins 分别保存 mean latent 与 mean delta；该分析是方向关联诊断，不给出因果解释。
- canonical test latent 按 `[trial=1,time,feature]` 保存并含 session/group metadata。本阶段只有一个 group，故不能通过需要 ≥2 groups 的 cross-session strict validator；这会在 37-session 阶段执行。

seed0 autocorrelation 对比如下。所有 latent 都远比原始 spike-count features 平滑，因此高 autocorrelation 本身不能作为 dynamics 证据。

{_table(['Representation', *[f'{value} ms' for value in ac_horizons]], ac_table_rows)}

## 8. Failure analysis 与科学判定

- A baseline 没学好：**不支持。** Ridge 与 GRU 均达到有效 R²。
- B latent bottleneck 丢失主要信息：**不支持。** M3 不弱于 direct GRU。
- C one-step dynamics 退化为 identity：**部分支持。** M4 learned-identity 的长 horizon 增益很小。
- D dynamics 主要学习 temporal smoothing：**M4 支持，M5/M6 仅部分支持。** multi-step 在 128 ms 明显超过同 latent identity，但仍需与 direct future GRU 比较。
- E latent prediction 改善未转化为 behavior：**部分支持。** nonlinear dynamics 的 latent RMSE 最优，但 128 ms behavior R² 仍略低于 direct future GRU。
- F horizon 不合适：**部分支持。** 16–64 ms 显式 dynamics 有竞争力；128 ms direct future GRU 更强。
- G lag 不合适：**不支持。** validation 明确选择 0 ms，正 lag 单调变差。

## 9. 对 12 个问题的直接回答

1. **pipeline 是否可靠？** 支持：格式、时间戳、轨迹、速度、split、normalization、shape/finite assertions 与 sanity plots 均通过；限制是只验证了一个 session。
2. **Ridge / GRU R²？** Ridge test mean R²={ridge['test']['mean_r2']:.4f}；direct GRU={_fmt(gru_current)}。
3. **GRU 是否优于 linear？** 支持，绝对提升约 {float(gru_current['mean']) - ridge['test']['mean_r2']:.4f} mean R²。
4. **latent bottleneck 是否保留信息？** 支持，M3={_fmt(m3_current)}。
5. **learned dynamics 是否提高 latent future prediction？** M4 仅轻微；M5/M6 明显，故部分支持且依赖 multi-step。
6. **latent 提升是否转化为 future velocity？** 部分转化；nonlinear M6 的 latent 优势没有在 128 ms 超过 direct future GRU。
7. **one-step 是否只学平滑？** 大体是：M4 对 identity 的增益很小。
8. **multi-step 是否缓解？** 是，M5/M6 在 64/128 ms 对 identity 的增益明显扩大。
9. **future behavioral loss 的变化？** linear M6 相对 M5 更偏向行为相关 rollout，但牺牲少量 current decoding；收益主要集中在中长 horizon，最长 horizon 仍受限。
10. **下一步 source-session base model？** 推荐以 **nonlinear M6** 作为显式 dynamics source base，同时保留 M3 与 direct future GRU 为必须同行的无 dynamics/强时间模型对照。若下一阶段只追求 128 ms 行为预测而不研究 latent dynamics，应选 direct future GRU。
11. **哪些部分可直接扩展到 Indy 37 sessions？** session override、动态 channel 数、unit-identity-free electrode MUA、per-session cache、严格时间 split、train-only stats、lag、窗口、模型 input_dim、rollout metrics 与输出 schema 均可直接复用。
12. **`session1 train -> sessionN zero-shot -> performance vs elapsed day` 的最小修改？** 增加 session manifest（日期/monkey/channel registry）；冻结 source normalization/encoder/dynamics；为 target session 加只 transform 不 fit 的 zero-shot loader；定义跨 session 公共 electrode 顺序（优先固定 M1 96 或明确 intersection）；输出 elapsed-day 与 zero-shot metrics 表；禁止 target validation/test 参与 lag、normalization、channel selection；然后增加 performance-vs-day 与输入/latent drift 图。

## 10. 复现命令

```bash
MPLCONFIGDIR=/tmp/reaching-mpl /home/liudemao/miniconda3/envs/mtenv/bin/python \\
  -m src.body.diagnostics.check_reaching_dataset --config configs/reaching/base.yaml

MPLCONFIGDIR=/tmp/reaching-mpl /home/liudemao/miniconda3/envs/mtenv/bin/python \\
  -m src.body.trainers.train_reaching_baselines --config configs/reaching/baselines.yaml \\
  --stage all --seed 0 --device cuda:0

bash src/scripts/run_reaching_seed_queue.sh 0 1 2

MPLCONFIGDIR=/tmp/reaching-mpl /home/liudemao/miniconda3/envs/mtenv/bin/python \\
  -m src.body.evaluation.evaluate_reaching --config configs/reaching/dynamics.yaml
```

所有正式运行均在 tmux 中执行。图与 machine-readable metrics 位于 `{experiment}`。
"""
    aggregate = {
        "completed_seeds": completed_seeds,
        "missing_seed_counts": missing,
        "current": {
            "ridge": ridge["test"],
            "direct_gru": gru_current,
            **{
                arm: _metric_summary(rows, ["test", "current", "mean_r2"])
                for arm, rows in arm_rows.items()
            },
        },
        "future_mean_r2": future_curves,
        "future_rmse_mm_s": future_rmse_curves,
    }
    return report, aggregate


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    experiment = (
        absolute_path(args.experiment_dir)
        if args.experiment_dir
        else absolute_path(config["outputs"]["experiment_root"]) / args.session
    )
    sanity_path = absolute_path(config["outputs"]["sanity_root"]) / args.session / "dataset_summary.json"
    sanity = _read(sanity_path)
    report, aggregate = build_report(config, experiment, sanity)
    report_path = absolute_path(args.report)
    report_path.write_text(report, encoding="utf-8")
    write_json(experiment / "aggregate_metrics.json", aggregate)
    curves = aggregate["future_mean_r2"]
    _plot_future(
        curves,
        float(config["preprocessing"]["stride_ms"]),
        experiment / "future_velocity_r2_by_horizon.png",
    )
    diagnostic_curves: dict[str, dict[str, Sequence[float]]] = {}
    for arm, label in ARM_LABELS.items():
        path = experiment / "latent" / arm / "seed0" / "diagnostics" / "diagnostic_metrics.json"
        if not path.exists():
            continue
        value = _read(path)["autocorrelation"]
        if not diagnostic_curves:
            diagnostic_curves["Normalized spike features"] = {
                "lag_ms": value["lag_ms"], "value": value["raw_spikes"]
            }
        diagnostic_curves[label] = {
            "lag_ms": value["lag_ms"], "value": value["latent"]
        }
    if diagnostic_curves:
        _plot_autocorrelation_ablation(
            diagnostic_curves, experiment / "latent_autocorrelation_ablation.png"
        )
    print(f"config={config_path}")
    print(f"report={report_path}")
    print(f"aggregate={experiment / 'aggregate_metrics.json'}")


if __name__ == "__main__":
    main()
