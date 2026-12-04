"""Aggregate Phase-A reaching controls and write the Chinese scientific report."""

from __future__ import annotations

import argparse

from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json


REGION_LABELS = {"M1": "M1-only", "S1": "S1-only", "all": "M1+S1"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/dynamics_controls.yaml")
    parser.add_argument("--session", default="indy_20160411_02")
    parser.add_argument("--experiment-dir")
    parser.add_argument("--report", default="REACHING_DYNAMICS_CONTROL_REPORT.md")
    return parser.parse_args()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _seed_rows(directory: Path, filename: str) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for path in sorted(directory.glob(f"seed*/{filename}")):
        row = _read(path)
        rows[int(row["seed"])] = row
    return rows


def _summary(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
    }


def _fmt(value: Mapping[str, float | int], digits: int = 4) -> str:
    if int(value["n"]) == 1:
        return f"{float(value['mean']):.{digits}f}"
    return f"{float(value['mean']):.{digits}f} ± {float(value['sd']):.{digits}f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    values = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    values.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(values)


def _paired(
    left: Mapping[int, Any],
    right: Mapping[int, Any],
    getter_left: Callable[[Mapping[str, Any]], float],
    getter_right: Callable[[Mapping[str, Any]], float],
) -> dict[str, float | int]:
    seeds = sorted(set(left).intersection(right))
    return _summary([getter_left(left[seed]) - getter_right(right[seed]) for seed in seeds])


def _paired_detail(
    left: Mapping[int, Any],
    right: Mapping[int, Any],
    getter_left: Callable[[Mapping[str, Any]], float],
    getter_right: Callable[[Mapping[str, Any]], float],
) -> dict[str, Any]:
    seeds = sorted(set(left).intersection(right))
    values = {
        str(seed): float(getter_left(left[seed]) - getter_right(right[seed]))
        for seed in seeds
    }
    return {
        **_summary(list(values.values())),
        "seed_differences": values,
        "num_positive": int(sum(value > 0 for value in values.values())),
        "all_seeds_positive": bool(values) and all(value > 0 for value in values.values()),
    }


def _curve_summary(
    rows: Mapping[int, Mapping[str, Any]],
    steps: Sequence[int],
    getter: Callable[[Mapping[str, Any], int], float],
) -> dict[int, dict[str, float | int]]:
    return {
        int(step): _summary([getter(rows[seed], int(step)) for seed in sorted(rows)])
        for step in steps
    }


def _plot_curves(
    regions: Sequence[str],
    curves: Mapping[str, Mapping[str, Mapping[int, Mapping[str, float | int]]]],
    *,
    stride_ms: float,
    ylabel: str,
    title: str,
    output: Path,
    ylim: tuple[float, float] | None = None,
) -> None:
    fig, axes = plt.subplots(1, len(regions), figsize=(6 * len(regions), 5), sharey=True, constrained_layout=True)
    axes_array = np.atleast_1d(axes)
    for axis, region in zip(axes_array, regions):
        for method, values in curves[region].items():
            steps = sorted(values)
            x = np.asarray(steps, dtype=float) * stride_ms
            mean = np.asarray([values[step]["mean"] for step in steps], dtype=float)
            sd = np.asarray([values[step]["sd"] for step in steps], dtype=float)
            axis.plot(x, mean, marker="o", label=method)
            axis.fill_between(x, mean - sd, mean + sd, alpha=0.12)
        axis.axhline(0.0, color="black", linewidth=0.7)
        axis.set_title(REGION_LABELS[region])
        axis.set_xlabel("prediction horizon (ms)")
        if ylim is not None:
            axis.set_ylim(*ylim)
    axes_array[0].set_ylabel(ylabel)
    axes_array[-1].legend(fontsize=7, loc="best")
    fig.suptitle(title)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def build_report(
    config: Mapping[str, Any], root: Path
) -> tuple[str, dict[str, Any]]:
    regions = [str(value) for value in config["phase_a"]["regions"]]
    steps = [int(value) for value in config["phase_a"]["report_horizon_steps"]]
    stride_ms = float(config["preprocessing"]["stride_ms"])
    required_seeds = set(int(value) for value in config["training"]["seeds"])
    all_curves: dict[str, dict[str, dict[int, dict[str, float | int]]]] = {}
    latent_curves: dict[str, dict[str, dict[int, dict[str, float | int]]]] = {}
    region_data: dict[str, Any] = {}

    for region in regions:
        region_root = root / region
        m3 = _seed_rows(region_root / "latent" / "m3_no_dynamics", "metrics.json")
        m6 = _seed_rows(region_root / "latent" / "m6_nonlinear_future", "metrics.json")
        m3_controls = _seed_rows(
            region_root / "latent" / "m3_no_dynamics", "extended_controls_metrics.json"
        )
        m6_controls = _seed_rows(
            region_root / "latent" / "m6_nonlinear_future", "extended_controls_metrics.json"
        )
        direct = _seed_rows(region_root / "direct_future_gru", "metrics.json")
        available = {
            "m3": set(m3),
            "m3_controls": set(m3_controls),
            "m6": set(m6),
            "m6_controls": set(m6_controls),
            "direct": set(direct),
        }
        missing = {name: sorted(required_seeds - seeds) for name, seeds in available.items()}
        if any(missing.values()):
            raise RuntimeError(f"Incomplete Phase-A matrix for {region}: {missing}")

        def selected_local(row: Mapping[str, Any], step: int) -> float:
            method = f"local_linear_w{int(row['selected_local_linear_window'])}"
            return float(row["test"]["future_velocity"][method][str(step)]["mean_r2"])

        curves = {
            "Behavior persistence": _curve_summary(
                m6_controls,
                steps,
                lambda row, step: float(row["test"]["future_velocity"]["behavior_persistence"][str(step)]["mean_r2"]),
            ),
            "Behavior constant acceleration": _curve_summary(
                m6_controls,
                steps,
                lambda row, step: float(row["test"]["future_velocity"]["behavior_constant_acceleration"][str(step)]["mean_r2"]),
            ),
            "M3 identity": _curve_summary(
                m3_controls,
                steps,
                lambda row, step: float(row["test"]["future_velocity"]["identity"][str(step)]["mean_r2"]),
            ),
            "M6 identity": _curve_summary(
                m6_controls,
                steps,
                lambda row, step: float(row["test"]["future_velocity"]["identity"][str(step)]["mean_r2"]),
            ),
            "M6 latent constant velocity": _curve_summary(
                m6_controls,
                steps,
                lambda row, step: float(row["test"]["future_velocity"]["constant_velocity"][str(step)]["mean_r2"]),
            ),
            "M6 latent local linear": _curve_summary(m6_controls, steps, selected_local),
            "M6 learned nonlinear": _curve_summary(
                m6_controls,
                steps,
                lambda row, step: float(row["test"]["future_velocity"]["learned"][str(step)]["mean_r2"]),
            ),
            "Direct future GRU": _curve_summary(
                direct,
                steps,
                lambda row, step: float(row["test"]["future_velocity"][str(step)]["mean_r2"]),
            ),
        }
        latent = {
            method: _curve_summary(
                m6_controls,
                steps,
                lambda row, step, method=method: float(
                    row["test"]["latent_rmse"][method][str(step)]
                ),
            )
            for method in ("identity", "constant_velocity", "learned")
        }
        # Each seed can select a different validation-optimal local window.
        latent["local_linear"] = {
            step: _summary(
                [
                    float(
                        row["test"]["latent_rmse"]
                        [f"local_linear_w{int(row['selected_local_linear_window'])}"]
                        [str(step)]
                    )
                    for row in m6_controls.values()
                ]
            )
            for step in steps
        }
        dynamics_gain = {
            step: _paired(
                m6_controls,
                m3_controls,
                lambda row, step=step: float(row["test"]["future_velocity"]["learned"][str(step)]["mean_r2"]),
                lambda row, step=step: float(row["test"]["future_velocity"]["identity"][str(step)]["mean_r2"]),
            )
            for step in steps
        }
        structured_gap = {
            step: _paired(
                m6_controls,
                direct,
                lambda row, step=step: float(row["test"]["future_velocity"]["learned"][str(step)]["mean_r2"]),
                lambda row, step=step: float(row["test"]["future_velocity"][str(step)]["mean_r2"]),
            )
            for step in steps
        }
        strict_control_gaps: dict[str, dict[int, dict[str, Any]]] = {
            "learned_minus_m6_identity": {},
            "learned_minus_constant_velocity": {},
            "learned_minus_local_linear": {},
            "learned_minus_direct_future_gru": {},
            "learned_minus_behavior_persistence": {},
            "learned_minus_behavior_constant_acceleration": {},
            # Positive here means that learned dynamics has lower latent RMSE.
            "local_linear_minus_learned_latent_rmse": {},
        }
        for step in steps:
            strict_control_gaps["learned_minus_m6_identity"][step] = _paired_detail(
                m6_controls,
                m6_controls,
                lambda row, step=step: float(
                    row["test"]["future_velocity"]["learned"][str(step)]["mean_r2"]
                ),
                lambda row, step=step: float(
                    row["test"]["future_velocity"]["identity"][str(step)]["mean_r2"]
                ),
            )
            strict_control_gaps["learned_minus_constant_velocity"][step] = _paired_detail(
                m6_controls,
                m6_controls,
                lambda row, step=step: float(
                    row["test"]["future_velocity"]["learned"][str(step)]["mean_r2"]
                ),
                lambda row, step=step: float(
                    row["test"]["future_velocity"]["constant_velocity"][str(step)]["mean_r2"]
                ),
            )
            strict_control_gaps["learned_minus_local_linear"][step] = _paired_detail(
                m6_controls,
                m6_controls,
                lambda row, step=step: float(
                    row["test"]["future_velocity"]["learned"][str(step)]["mean_r2"]
                ),
                lambda row, step=step: float(
                    row["test"]["future_velocity"]
                    [f"local_linear_w{int(row['selected_local_linear_window'])}"]
                    [str(step)]["mean_r2"]
                ),
            )
            strict_control_gaps["learned_minus_direct_future_gru"][step] = _paired_detail(
                m6_controls,
                direct,
                lambda row, step=step: float(
                    row["test"]["future_velocity"]["learned"][str(step)]["mean_r2"]
                ),
                lambda row, step=step: float(
                    row["test"]["future_velocity"][str(step)]["mean_r2"]
                ),
            )
            strict_control_gaps["learned_minus_behavior_persistence"][step] = _paired_detail(
                m6_controls,
                m6_controls,
                lambda row, step=step: float(
                    row["test"]["future_velocity"]["learned"][str(step)]["mean_r2"]
                ),
                lambda row, step=step: float(
                    row["test"]["future_velocity"]["behavior_persistence"][str(step)]["mean_r2"]
                ),
            )
            strict_control_gaps["learned_minus_behavior_constant_acceleration"][step] = _paired_detail(
                m6_controls,
                m6_controls,
                lambda row, step=step: float(
                    row["test"]["future_velocity"]["learned"][str(step)]["mean_r2"]
                ),
                lambda row, step=step: float(
                    row["test"]["future_velocity"]["behavior_constant_acceleration"][str(step)]["mean_r2"]
                ),
            )
            strict_control_gaps["local_linear_minus_learned_latent_rmse"][step] = _paired_detail(
                m6_controls,
                m6_controls,
                lambda row, step=step: float(
                    row["test"]["latent_rmse"]
                    [f"local_linear_w{int(row['selected_local_linear_window'])}"]
                    [str(step)]
                ),
                lambda row, step=step: float(
                    row["test"]["latent_rmse"]["learned"][str(step)]
                ),
            )
        current = {
            "M3": _summary([float(row["test"]["current"]["mean_r2"]) for row in m3.values()]),
            "M6": _summary([float(row["test"]["current"]["mean_r2"]) for row in m6.values()]),
            "Direct future GRU": _summary([float(row["test"]["current"]["mean_r2"]) for row in direct.values()]),
        }
        current_penalty = _paired(
            m6,
            m3,
            lambda row: float(row["test"]["current"]["mean_r2"]),
            lambda row: float(row["test"]["current"]["mean_r2"]),
        )
        lag = _read(region_root / "lag_selection.json")
        region_data[region] = {
            "current": current,
            "m6_minus_m3_current": current_penalty,
            "future": curves,
            "latent_rmse": latent,
            "dynamics_gain": dynamics_gain,
            "structured_dynamics_gap": structured_gap,
            "strict_control_gaps": strict_control_gaps,
            "selected_behavior_lag_ms": float(lag["selected_behavior_lag_ms"]),
            "selected_local_linear_windows": {
                str(seed): int(row["selected_local_linear_window"])
                for seed, row in sorted(m6_controls.items())
            },
        }
        all_curves[region] = curves
        latent_curves[region] = latent

    current_rows = []
    gain_rows = []
    for region in regions:
        values = region_data[region]
        current_rows.append(
            [
                REGION_LABELS[region],
                str(192 if region == "all" else 96),
                f"{values['selected_behavior_lag_ms']:.0f}",
                _fmt(values["current"]["M3"]),
                _fmt(values["current"]["M6"]),
                _fmt(values["current"]["Direct future GRU"]),
                _fmt(values["m6_minus_m3_current"]),
            ]
        )
        gain_rows.append(
            [
                REGION_LABELS[region],
                *[_fmt(values["dynamics_gain"][step]) for step in steps],
            ]
        )

    future_sections = []
    for region in regions:
        rows = [
            [method, *[_fmt(curve[step]) for step in steps]]
            for method, curve in all_curves[region].items()
        ]
        future_sections.append(
            f"### {REGION_LABELS[region]}\n\n"
            + _table(["Method", *[f"{int(step * stride_ms)} ms" for step in steps]], rows)
        )

    long_steps = [step for step in steps if step >= 32]
    region_long_gain = {
        region: float(np.mean([region_data[region]["dynamics_gain"][step]["mean"] for step in long_steps]))
        for region in regions
    }
    best_region = max(region_long_gain, key=region_long_gain.get)
    consistent_onsets = []
    for step in steps:
        if all(
            bool(
                region_data[region]["strict_control_gaps"]
                ["learned_minus_local_linear"][step]["all_seeds_positive"]
            )
            for region in regions
        ):
            consistent_onsets.append(step)
    onset_text = (
        f"{int(min(consistent_onsets) * stride_ms)} ms"
        if consistent_onsets
        else "在三个 region 中没有共同的正向起点"
    )
    any_current_penalty = any(
        float(region_data[region]["m6_minus_m3_current"]["mean"]) < 0 for region in regions
    )

    def robust_horizon_text(comparison: str) -> str:
        pieces = []
        for region in regions:
            positive = [
                int(step * stride_ms)
                for step in steps
                if region_data[region]["strict_control_gaps"][comparison][step]
                ["all_seeds_positive"]
            ]
            pieces.append(
                f"{REGION_LABELS[region]}="
                + ("/".join(f"{value}ms" for value in positive) if positive else "无")
            )
        return "；".join(pieces)

    long_rollout_text = "；".join(
        f"{REGION_LABELS[region]}: 192ms={_fmt(all_curves[region]['M6 learned nonlinear'][48])}, "
        f"384ms={_fmt(all_curves[region]['M6 learned nonlinear'][96])}"
        for region in regions
    )
    latent_behavior_text = "；".join(
        f"{REGION_LABELS[region]}: behavior {sum(bool(region_data[region]['strict_control_gaps']['learned_minus_local_linear'][step]['all_seeds_positive']) for step in long_steps)}/{len(long_steps)} horizons, "
        f"latent-RMSE {sum(bool(region_data[region]['strict_control_gaps']['local_linear_minus_learned_latent_rmse'][step]['all_seeds_positive']) for step in long_steps)}/{len(long_steps)} horizons"
        for region in regions
    )

    report = f"""# Reaching 显式动力学严格控制报告

## 结论范围

本实验固定 source session `indy_20160411_02`，只检验 learned latent transition 是否超过更严格的 causal temporal extrapolation。三随机种子反映优化稳定性，不构成跨 session/跨个体总体推断；PCA 或 latent 平滑不作为 dynamics 主证据。

## 1. 数据与公平性

- M1/S1 由原始 `chan_names` metadata 解析；M1-only/S1-only 各 96 通道，M1+S1 为 192 通道。
- 所有条件使用相同 70/15/15 时间 split、28 ms causal count、4 ms stride、400 ms causal neural history、16D latent、train-only normalization 和 early stopping。
- region-specific behavior lag 只用 validation Ridge 选择；见下表。
- local-linear window 候选为 {config['temporal_controls']['local_linear_window_candidates']}，只根据 validation 的中长 horizon 选择；test 不参与选择。

## 2. Current decoding 与 region lag

{_table(['Region', 'channels', 'lag ms', 'M3 current R²', 'M6 current R²', 'Direct future GRU current R²', 'M6−M3'], current_rows)}

## 3. Temporal controls

- Identity：`z_hat[t+k]=z[t]`。
- Latent constant velocity：`z_hat[t+k]=z[t]+k(z[t]-z[t-1])`。
- Latent local linear：对最近 validation-selected 5/10 states 逐维拟合直线后外推。
- Behavior persistence 与 constant acceleration 使用真实 current/past behavior，明确属于 non-deployable smoothness reference。
- Learned nonlinear dynamics、identity、constant-velocity 和 local-linear 使用同一个 M6 encoder 与同一个线性 velocity decoder；M3 identity 另用于附件定义的 Dynamics Gain。

## 4. Future velocity mean R²

{chr(10).join(future_sections)}

## 5. Dynamics Gain

定义 `Dynamics Gain(h)=R²_M6 learned(h)−R²_M3 identity(h)`：

{_table(['Region', *[f'{int(step * stride_ms)} ms' for step in steps]], gain_rows)}

128–384 ms 平均 Dynamics Gain 最大的输入条件为 **{REGION_LABELS[best_region]}**（{region_long_gain[best_region]:.4f}）。M6 相对 region-matched local-linear 在每个 region 的三个 seeds 都为正的最早共同 horizon：**{onset_text}**。这是 seed-level descriptive decision，跨 session 稳定性由 Phase B 独立检验。

对更强的行为与部署型参照，M6 三个 paired seeds 全部超过 behavior persistence 的 horizons 为：{robust_horizon_text('learned_minus_behavior_persistence')}；超过 behavior constant-acceleration 的 horizons 为：{robust_horizon_text('learned_minus_behavior_constant_acceleration')}；超过 direct-future GRU 的 horizons 为：{robust_horizon_text('learned_minus_direct_future_gru')}。因此短时距优势不能归给 learned dynamics；应区分“超过简单 latent 外推”与“超过可直接部署的未来预测器”。

## 6. Latent rollout

machine-readable JSON 与 `latent_rollout_rmse_vs_horizon.png` 报告 M6 learned、identity、constant-velocity、validation-selected local-linear 的 latent RMSE。只有 learned dynamics 同时降低 latent RMSE 并改善 behavior R²，才记为 behavior-relevant rollout evidence。

## 7. 对 Phase A 十个问题的直接回答

1. **M6 是否超过 latent identity？** 三个 paired seeds 全为正的 horizons：{robust_horizon_text('learned_minus_m6_identity')}。
2. **是否超过 constant-velocity？** 三个 paired seeds 全为正的 horizons：{robust_horizon_text('learned_minus_constant_velocity')}。该比较使用同一 M6 representation/decoder。
3. **是否超过 local-linear？** 三个 paired seeds 全为正的 horizons：{robust_horizon_text('learned_minus_local_linear')}。
4. **advantage 从何时开始？** 要求三个 regions 内每个 seed 的 `M6−local-linear` 都为正时，共同起点为 {onset_text}；若不存在则明确判为没有全局一致起点。
5. **192–384 ms 如何退化？** M6 future R²：{long_rollout_text}；完整中间时距及 RMSE 见曲线和 JSON。
6. **哪个 region Dynamics Gain 最大？** {REGION_LABELS[best_region]}，按 128–384 ms 平均 gain={region_long_gain[best_region]:.4f}。
7. **region 是否改变 optimal lag？** M1/S1/all 分别为 {region_data['M1']['selected_behavior_lag_ms']:.0f}/{region_data['S1']['selected_behavior_lag_ms']:.0f}/{region_data['all']['selected_behavior_lag_ms']:.0f} ms，全部由 validation 选择。
8. **nonlinear dynamics 是否主要改善 latent？** 在 128–384 ms 的 {len(long_steps)} 个 horizons 中，相对 local-linear 的“全部 seeds 改善”计数为：{latent_behavior_text}。latent 与 behavior 使用不同单位，不比较数值幅度，只比较改善方向是否共同出现。
9. **current-vs-future trade-off 是否存在？** {'存在至少一个 region 的 M6 current penalty。' if any_current_penalty else '三个 region 的 mean current penalty 均未出现。'}
10. **是否必须保留 split-latent？** A4 是非阻塞可选实验。本阶段若 current penalty 存在，只能说明 split-latent 值得后续检验，不能在没有直接消融时声称它有效；Phase B 主实验仍使用原始 M6，避免扩大模型集合。

## 8. Phase B 入口判定

Phase A 的结果不因“不理想”而阻塞 Phase B。跨 session 主实验使用 metadata 验证后的 common M1 96-channel registry，冻结 source normalization/encoder/decoder/dynamics，并将 target-oracle normalization 与 target-oracle linear dynamics 严格标记为 analysis-only。
"""
    aggregate = {
        "session": root.name,
        "required_seeds": sorted(required_seeds),
        "horizon_steps": steps,
        "stride_ms": stride_ms,
        "regions": region_data,
        "long_horizon_mean_dynamics_gain": region_long_gain,
        "largest_gain_region": best_region,
        "common_positive_m6_vs_local_linear_onset_steps": (
            min(consistent_onsets) if consistent_onsets else None
        ),
    }
    return report, aggregate


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    root = (
        absolute_path(args.experiment_dir)
        if args.experiment_dir
        else absolute_path(config["outputs"]["control_root"]) / args.session
    )
    report, aggregate = build_report(config, root)
    report_path = absolute_path(args.report)
    report_path.write_text(report, encoding="utf-8")
    write_json(root / "aggregate_controls.json", aggregate)
    regions = [str(value) for value in config["phase_a"]["regions"]]
    _plot_curves(
        regions,
        {region: aggregate["regions"][region]["future"] for region in regions},
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        ylabel="test future velocity mean R²",
        title="Learned dynamics versus strict temporal controls",
        output=root / "future_r2_vs_horizon.png",
    )
    _plot_curves(
        regions,
        {region: aggregate["regions"][region]["future"] for region in regions},
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        ylabel="test future velocity mean R²",
        title="Learned dynamics versus controls (zoomed; full plot retained)",
        output=root / "future_r2_vs_horizon_zoom.png",
        ylim=(-0.8, 1.0),
    )
    latent_labels = {
        "identity": "M6 identity",
        "constant_velocity": "M6 latent constant velocity",
        "local_linear": "M6 latent local linear",
        "learned": "M6 learned nonlinear",
    }
    latent_for_plot = {
        region: {
            latent_labels[method]: values
            for method, values in aggregate["regions"][region]["latent_rmse"].items()
        }
        for region in regions
    }
    _plot_curves(
        regions,
        latent_for_plot,
        stride_ms=float(config["preprocessing"]["stride_ms"]),
        ylabel="latent rollout RMSE",
        title="Latent rollout error accumulation",
        output=root / "latent_rollout_rmse_vs_horizon.png",
    )
    print(f"config={config_path}")
    print(f"report={report_path}")
    print(f"aggregate={root / 'aggregate_controls.json'}")


if __name__ == "__main__":
    main()
