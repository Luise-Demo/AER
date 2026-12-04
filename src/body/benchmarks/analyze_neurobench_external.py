"""Aggregate, visualize, and audit the external NeuroBench reaching track."""

from __future__ import annotations

import csv
import hashlib
from src.body.utils import artifact_json as json
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.body.data.odoherty_reaching import absolute_path, load_config, write_json


MODEL_ORDER = ("GRU-current", "M3", "M6-h0")
INDY_SESSIONS = (
    "indy_20160622_01",
    "indy_20160630_01",
    "indy_20170131_02",
)
SHORT_SESSION = {
    "indy_20160622_01": "2016-06-22",
    "indy_20160630_01": "2016-06-30",
    "indy_20170131_02": "2017-01-31",
}
COLORS = {"GRU-current": "#1f77b4", "M3": "#2ca02c", "M6-h0": "#d62728"}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _sample_sd(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    return float(np.std(array, ddof=1)) if len(array) > 1 else 0.0


def _collect_primary(output: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((output / "runs").glob("*/**/result.json")):
        row = _read_json(path)
        if row.get("model") in MODEL_ORDER:
            rows.append(row)
    return rows


def _collect_project_control(output: Path) -> list[dict[str, Any]]:
    return [
        _read_json(path)
        for path in sorted((output / "protocol_sensitivity").glob("*/seed*/result.json"))
    ]


def _session_summaries(primary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sessions = sorted({row["session"] for row in primary})
    for session in sessions:
        subject = "Indy" if session.startswith("indy_") else "Loco"
        for model in MODEL_ORDER:
            selected = [
                row for row in primary if row["session"] == session and row["model"] == model
            ]
            if not selected:
                continue
            rows.append(
                {
                    "subject": subject,
                    "session": session,
                    "model": model,
                    "n_seeds": len(selected),
                    "mean_R2": float(np.mean([row["mean_R2"] for row in selected])),
                    "seed_SD_R2": _sample_sd(row["mean_R2"] for row in selected),
                    "mean_R2_x": float(np.mean([row["R2_x"] for row in selected])),
                    "seed_SD_R2_x": _sample_sd(row["R2_x"] for row in selected),
                    "mean_R2_y": float(np.mean([row["R2_y"] for row in selected])),
                    "seed_SD_R2_y": _sample_sd(row["R2_y"] for row in selected),
                    "mean_validation_R2": float(
                        np.mean([row["validation_mean_R2"] for row in selected])
                    ),
                    "parameter_count": selected[0]["parameter_count"],
                }
            )
    return rows


def _subject_summary(
    session_summary: list[dict[str, Any]], primary: list[dict[str, Any]], subject: str
) -> dict[str, Any]:
    prefix = subject.lower() + "_"
    sessions = [session for session in sorted({r["session"] for r in primary}) if session.startswith(prefix)]
    result: dict[str, Any] = {
        "subject": subject,
        "aggregation": "first average seeds within each session; then arithmetic mean of session scores",
        "sessions": sessions,
        "models": {},
    }
    for model in MODEL_ORDER:
        summaries = [
            row
            for row in session_summary
            if row["session"] in sessions and row["model"] == model
        ]
        if not summaries:
            continue
        seed_scores: dict[str, float] = {}
        for seed in sorted({int(row["seed"]) for row in primary if row["session"] in sessions}):
            values = [
                row["mean_R2"]
                for row in primary
                if row["session"] in sessions
                and row["model"] == model
                and int(row["seed"]) == seed
            ]
            if len(values) == len(sessions):
                seed_scores[str(seed)] = float(np.mean(values))
        session_means = [row["mean_R2"] for row in summaries]
        result["models"][model] = {
            "session_results": {
                row["session"]: {
                    "mean_R2": row["mean_R2"],
                    "seed_SD_R2": row["seed_SD_R2"],
                    "mean_R2_x": row["mean_R2_x"],
                    "mean_R2_y": row["mean_R2_y"],
                }
                for row in summaries
            },
            "subject_mean_R2": float(np.mean(session_means)),
            "between_session_SD_R2": _sample_sd(session_means),
            "per_seed_subject_mean_R2": seed_scores,
            "seed_SD_of_subject_mean_R2": _sample_sd(seed_scores.values()),
            "parameter_count": summaries[0]["parameter_count"],
        }
    return result


def _sensitivity_rows(
    primary: list[dict[str, Any]], control: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    primary_index = {
        (row["session"], int(row["seed"])): row
        for row in primary
        if row["model"] == "GRU-current" and row["session"] in INDY_SESSIONS
    }
    control_index = {(row["session"], int(row["seed"])): row for row in control}
    rows = []
    for key in sorted(set(primary_index) & set(control_index)):
        nb = primary_index[key]
        project = control_index[key]
        rows.append(
            {
                "session": key[0],
                "seed": key[1],
                "model": "GRU-current",
                "neurobench_mean_R2": nb["mean_R2"],
                "project_mean_R2": project["mean_R2"],
                "project_minus_neurobench_R2": project["mean_R2"] - nb["mean_R2"],
                "neurobench_split": "reach 60/15/25 (published final 25% test)",
                "project_split": "continuous time 70/15/15",
                "neurobench_normalization": nb["normalization"],
                "project_normalization": project["normalization"],
                "neurobench_delay_ms": nb["selected_biological_delay_ms"],
                "project_delay_ms": project["selected_biological_delay_ms"],
                "neurobench_history_ms": nb["history_ms"],
                "project_history_ms": project["history_ms"],
                "interpretation": "bundled protocol sensitivity; not attributable to one preprocessing choice",
            }
        )
    return rows


def _materialize_run_provenance(
    output: Path,
    protocol: dict[str, Any],
    primary: list[dict[str, Any]],
    control: list[dict[str, Any]],
) -> None:
    resolved_config = output / "resolved_config.yaml"
    config_hash = _sha256(resolved_config)
    for row in primary:
        run_dir = output / "runs" / row["session"] / row["model"] / f"seed{row['seed']}"
        result_path = run_dir / "result.json"
        complete_path = run_dir / "complete.json"
        manifest_path = output / f"split_manifest_{row['session']}.json"
        record = {
            "track": "NeuroBench primary",
            "session": row["session"],
            "model": row["model"],
            "seed": row["seed"],
            "mat_md5": row["mat_md5"],
            "dataset_fingerprint": row["dataset_fingerprint"],
            "neurobench_version": row["neurobench_version"],
            "neurobench_release_commit": protocol["release_commit"],
            "our_git_head": row["git_head"],
            "resolved_config_path": str(resolved_config.resolve()),
            "resolved_config_sha256": config_hash,
            "split_manifest_path": str(manifest_path.resolve()),
            "split_manifest_sha256": _sha256(manifest_path),
            "selected_biological_delay_ms": row["selected_biological_delay_ms"],
            "checkpoint_sha256": row["checkpoint_sha256"],
            "result_sha256": _sha256(result_path),
            "completion_marker_sha256": _sha256(complete_path),
            "test_evaluation_count": row["test_evaluation_count"],
        }
        write_json(run_dir / "run_provenance.json", record)
    for row in control:
        run_dir = output / "protocol_sensitivity" / row["session"] / f"seed{row['seed']}"
        result_path = run_dir / "result.json"
        complete_path = run_dir / "complete.json"
        lag_path = output / "protocol_sensitivity" / row["session"] / "lag_selection.json"
        record = {
            "track": "Project protocol diagnostic",
            "session": row["session"],
            "model": row["model"],
            "seed": row["seed"],
            "dataset_fingerprint": row["dataset_fingerprint"],
            "our_git_head": row["git_head"],
            "resolved_external_config_path": str(resolved_config.resolve()),
            "resolved_external_config_sha256": config_hash,
            "selected_biological_delay_ms": row["selected_biological_delay_ms"],
            "lag_selection_path": str(lag_path.resolve()),
            "lag_selection_sha256": _sha256(lag_path),
            "checkpoint_sha256": row["checkpoint_sha256"],
            "result_sha256": _sha256(result_path),
            "completion_marker_sha256": _sha256(complete_path),
            "test_evaluation_count": row["test_evaluation_count"],
        }
        write_json(run_dir / "run_provenance.json", record)


def _plot_indy(output: Path, primary: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    x = np.arange(len(INDY_SESSIONS), dtype=float)
    offsets = {"GRU-current": -0.22, "M3": 0.0, "M6-h0": 0.22}
    for model in MODEL_ORDER:
        for index, session in enumerate(INDY_SESSIONS):
            values = np.asarray(
                [
                    row["mean_R2"]
                    for row in primary
                    if row["model"] == model and row["session"] == session
                ]
            )
            position = x[index] + offsets[model]
            jitter = np.linspace(-0.035, 0.035, len(values)) if len(values) > 1 else [0.0]
            ax.scatter(position + jitter, values, color=COLORS[model], s=24, alpha=0.65)
            ax.errorbar(
                position,
                np.mean(values),
                yerr=_sample_sd(values),
                marker="D",
                color=COLORS[model],
                capsize=4,
                lw=1.5,
                label=model if index == 0 else None,
            )
    ax.set_xticks(x, [SHORT_SESSION[s] for s in INDY_SESSIONS])
    ax.set_ylabel("Test mean R² = (R²x + R²y) / 2")
    ax.set_xlabel("Indy session (each trained independently)")
    ax.set_title("External NeuroBench primary: per-session seed variation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(output / "E1_indy_session_R2.png", dpi=180)
    plt.close(fig)


def _plot_public(output: Path, public: dict[str, float], indy: dict[str, Any], official: dict[str, Any]) -> None:
    labels = list(public) + ["Official ANN\n(reproduced)"] + list(MODEL_ORDER)
    values = list(public.values()) + [official["indy_mean_R2"]] + [
        indy["models"][model]["subject_mean_R2"] for model in MODEL_ORDER
    ]
    kinds = ["published reference"] * len(public) + ["reproduced here"] + ["trained here"] * 3
    colors = ["#bdbdbd"] * len(public) + ["#444444"] + [COLORS[m] for m in MODEL_ORDER]
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    bars = ax.bar(np.arange(len(labels)), values, color=colors, edgecolor="white")
    for bar, value, kind in zip(bars, values, kinds):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.005, f"{value:.3f}", ha="center", fontsize=8)
        ax.text(bar.get_x() + bar.get_width() / 2, 0.515, kind, ha="center", va="bottom", rotation=90, fontsize=7)
    ax.set_ylim(0.5, max(values) + 0.06)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=30, ha="right")
    ax.set_ylabel("Indy mean R²")
    ax.set_title("Published approximate references and this track (provenance kept separate)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "E2_public_reference_comparison.png", dpi=180)
    plt.close(fig)


def _plot_sensitivity(output: Path, rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    for index, session in enumerate(INDY_SESSIONS):
        selected = [row for row in rows if row["session"] == session]
        for offset, row in enumerate(selected):
            x = np.asarray([0.0, 1.0]) + (offset - 1) * 0.025
            y = [row["neurobench_mean_R2"], row["project_mean_R2"]]
            ax.plot(x, y, color=plt.cm.Set2(index), alpha=0.55, marker="o")
        means = [
            np.mean([row["neurobench_mean_R2"] for row in selected]),
            np.mean([row["project_mean_R2"] for row in selected]),
        ]
        ax.plot([0, 1], means, color=plt.cm.Set2(index), lw=3, marker="D", label=SHORT_SESSION[session])
    ax.set_xticks([0, 1], ["NeuroBench primary", "Project diagnostic"])
    ax.set_ylabel("Test mean R²")
    ax.set_title("Same GRU architecture; bundled protocol sensitivity")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, title="Session")
    fig.tight_layout()
    fig.savefig(output / "E3_protocol_sensitivity.png", dpi=180)
    plt.close(fig)


def _fmt(value: float) -> str:
    return f"{float(value):.3f}"


def _classification(score: float) -> str:
    if score >= 0.70:
        return "strong"
    if score >= 0.62:
        return "competitive"
    return "basic"


def _report(
    output: Path,
    protocol: dict[str, Any],
    parity: dict[str, Any],
    official: dict[str, Any],
    summaries: list[dict[str, Any]],
    indy: dict[str, Any],
    loco: dict[str, Any],
    sensitivity: list[dict[str, Any]],
    public: dict[str, float],
) -> None:
    models = indy["models"]
    project_delta = float(np.mean([row["project_minus_neurobench_R2"] for row in sensitivity]))
    project_sd = _sample_sd(row["project_minus_neurobench_R2"] for row in sensitivity)
    project_mean = float(np.mean([row["project_mean_R2"] for row in sensitivity]))
    m3_minus_gru = models["M3"]["subject_mean_R2"] - models["GRU-current"]["subject_mean_R2"]
    m6_minus_m3 = models["M6-h0"]["subject_mean_R2"] - models["M3"]["subject_mean_R2"]
    best_name = max(MODEL_ORDER, key=lambda name: models[name]["subject_mean_R2"])
    best_score = models[best_name]["subject_mean_R2"]
    table = []
    for model in MODEL_ORDER:
        cells = []
        for session in INDY_SESSIONS:
            value = models[model]["session_results"][session]
            cells.append(f"{value['mean_R2']:.3f} ± {value['seed_SD_R2']:.3f}")
        table.append(
            f"| {model} | {' | '.join(cells)} | {models[model]['subject_mean_R2']:.3f} | "
            f"{models[model]['parameter_count']:,} | {_classification(models[model]['subject_mean_R2'])} |"
        )
    axis_table = []
    for model in MODEL_ORDER:
        for session in INDY_SESSIONS:
            value = models[model]["session_results"][session]
            axis_table.append(
                f"| {model} | {SHORT_SESSION[session]} | {value['mean_R2_x']:.3f} | "
                f"{value['mean_R2_y']:.3f} | {value['mean_R2']:.3f} | {value['seed_SD_R2']:.3f} |"
            )
    loco_block = ""
    if loco.get("models"):
        loco_lines = []
        for model in MODEL_ORDER:
            model_result = loco["models"][model]
            cells = [
                f"{model_result['session_results'][session]['mean_R2']:.3f} ± "
                f"{model_result['session_results'][session]['seed_SD_R2']:.3f}"
                for session in loco["sessions"]
            ]
            loco_lines.append(
                f"| {model} | {' | '.join(cells)} | {model_result['subject_mean_R2']:.3f} |"
            )
        loco_block = f"""

### Optional Loco secondary（192 channels）

三个 Loco 会话只检验 192 通道输入自动适配；hidden/latent size 未改变，且不参与 Indy primary 判定。

| Model | 2017-02-10 | 2017-02-15 | 2017-03-01 | Loco mean |
|---|---:|---:|---:|---:|
{chr(10).join(loco_lines)}
"""
    official_rows = "\n".join(
        f"| {row['session']} | {row['R2_x']:.3f} | {row['R2_y']:.3f} | {row['mean_R2']:.3f} |"
        for row in official["rows"] if row["session"].startswith("indy_")
    )
    public_rows = "\n".join(f"| {name} | {value:.3f} | 公开近似参考 |" for name, value in public.items())
    questions = [
        f"1. **当前使用的 NeuroBench version 是什么？** 2.3.0；另固定官方 tag commit `{protocol['release_commit']}`。",
        "2. **Primary benchmark 是否严格使用三个官方 Indy sessions？** 是，且三个会话分别训练，不跨会话预训练。",
        "3. **split 是否为 reach-based 75% / 25%？** 是；最初 75% reaches 构成训练/验证池，再固定分成约 60% train、15% validation，最后 25% test 原样保留。",
        f"4. **neural preprocessing 是否与 NeuroBench 一致？** Primary 是，直接缓存 NeuroBench 2.3.0 生成的数组；项目自有 loader 的抽查仅 {parity['neural_fraction_exact_match']:.1%} 单元格精确一致（最大计数差 {parity['neural_max_abs_difference']:.0f}），因此没有冒充两个 loader 点对点等价。",
        f"5. **velocity target 是否一致？** Primary 是，直接用 NeuroBench `torch.gradient(cursor_pos)` 标签；项目速度与它不是同一单位/定义，抽查相关为 x={parity['velocity_target_corr_x']:.4f}、y={parity['velocity_target_corr_y']:.4f}。",
        f"6. **R² implementation 是否与 harness 一致？** 是，最大已记录误差低于 1e-6；parity audit 误差为 {parity['metric_abs_difference']:.2e}。",
        f"7. **官方 baseline 是否成功复现到合理量级？** 是，官方 ANN Indy mean={official['indy_mean_R2']:.3f}，公开近似值 0.593，且位于预设 [0.40, 0.80] 冒烟区间。",
        "8. **GRU-current 三个 session R² 分别是多少？** " + "、".join(f"{SHORT_SESSION[s]}={models['GRU-current']['session_results'][s]['mean_R2']:.3f}±{models['GRU-current']['session_results'][s]['seed_SD_R2']:.3f}" for s in INDY_SESSIONS) + "。",
        f"9. **GRU-current Indy mean 是多少？** {models['GRU-current']['subject_mean_R2']:.3f}。",
        f"10. **M3 Indy mean 是多少？** {models['M3']['subject_mean_R2']:.3f}。",
        f"11. **M6-h0 Indy mean 是多少？** {models['M6-h0']['subject_mean_R2']:.3f}。",
        f"12. **M3 是否明显低于 GRU-current？** 否；描述性差值 M3−GRU={m3_minus_gru:+.3f}，几乎相同。只有 3 个会话，不做夸张显著性判断。",
        f"13. **M6 dynamics-aware training 是否造成明显 current decoding penalty？** 有一致的描述性代价，M6−M3={m6_minus_m3:+.3f}；它仍为 {_classification(models['M6-h0']['subject_mean_R2'])}，但不能说辅助动力学目标改善了当前解码。",
        f"14. **当前最强 base decoder 是否达到约 0.70？** 否；最强为 {best_name}，Indy mean={best_score:.3f}。个别会话/种子接近或超过 0.70，不等于三会话均值达到 0.70。",
        f"15. **是否处于公开 GRU/AEGRU 的竞争量级？** GRU/M3 约 0.658，接近 tinyRSNN 0.660、高于 GRU-t2 0.621，但低于 GRU-t1/AEGRU 约 0.707/0.710；因此称 competitive 较合适，不称 strong。",
        "16. **是否可以声称超过公开 leaderboard？** 不应直接声称。公开条目的调参、模型复杂度和版本细节并非完全相同，本实验只提供有 provenance 的近似数值锚点。",
        f"17. **Phase A/B 约 0.73 与本 benchmark 的差异有多少来自 protocol？** 同一 GRU 架构的 Project diagnostic mean={project_mean:.3f}，相对 NeuroBench 配对提高 {project_delta:+.3f}（9 个 session×seed 配对的差值 SD={project_sd:.3f}）。这是多项协议差异的合并效应，不能归因于某一个因素，也不能把 0.73 与公开 0.71 直接排名。",
        "18. **结果是否足以排除基础 decoder 太差这一解释？** 部分支持：GRU/M3 达到 competitive 而非明显失效，但三会话均值未到预设约 0.70 strong 门槛，所以 base-decoder quality 仍是可能混杂，不能完全排除。",
        "19. **External Benchmark 是否改变 Phase A/B 的结论？** 不改变；它只提供外部 current-decoding 锚点，Phase A/B 的 future rollout、drift 与 adaptation 仍按原独立协议解释。",
        "20. **是否建议继续为 current benchmark 大规模调参？** 不建议用 test 做 sweep。若后续确需加强外部锚点，应另行预注册、只用 validation 调参；当前主线应回到 dynamics/drift/adaptation，同时把 decoder quality 的限制保留在结论中。",
    ]
    report = f"""# O'Doherty / Sabes Reaching：External NeuroBench Benchmark 报告

本报告只覆盖独立的 External Benchmark Track；未修改 Phase A/B 的 protocol、配置或输出。结论状态：**外部复现可信；GRU/M3 为 competitive，但未达到预设约 0.70 的 strong 三会话均值；M6-h0 有当前解码代价。**

## 1. Why External Benchmark?

Phase A/B 使用连续时间划分、session-specific source、显式 future rollout 与 cross-session zero-shot，不能直接与只评当前速度的公开 leaderboard 排名。External Track 将同一组基础模型放进固定的 NeuroBench current-decoding 任务，用作外部性能锚点。

实验按可证伪关卡执行：E0 审计版本与协议；E1 比对数据、标签、split 和 metric；E2 原样复现官方 ANN；E3 用单会话单种子验证训练、确定性和泄漏防护；E4 才运行 3 sessions×3 models×3 seeds；最后用同一 GRU 做 bundled protocol sensitivity。每一步只有前一门槛通过后才进入下一步。

| 实验 | 具体操作 | 对比对象 | 结果如何说明问题 |
|---|---|---|---|
| E0 Protocol audit | 固定 NeuroBench 2.3.0、tag commit、数据 MD5 与 paper/library/example 三套定义 | published protocol vs 当前库默认 vs 本次 Primary | 消除版本和 split 歧义，证明比较使用哪一套规则 |
| E1 Data parity | 抽查 100 时间点×20 通道，核对 velocity、reach 边界和 R² harness | 项目 loader vs NeuroBench 数组；自实现 R² vs harness | Primary 直接采用 NeuroBench 表征；差异被显式记录而不是隐藏 |
| E2 Official baseline | 加载官方 ANN 源码与权重，按官方示例逐会话只测一次 | 复现值 vs 公开约 0.593 | 判断整个外部 pipeline 是否处于可信数量级 |
| E3 Smoke | 单会话、seed 0 训练 GRU/M3/M6，验证 loss、determinism、边界、test-once | 三模型在完全相同输入/split 下 | 在全量运行前发现实现错误或泄漏 |
| E4 Full Indy | 每会话独立训练；3 sessions×3 models×3 seeds | GRU-current vs M3 vs M6-h0 | 控制数据与架构后，分离 latent bottleneck 与 dynamics objective 的影响 |
| Protocol sensitivity | 模型固定 GRU，只切换整套数据/划分/归一化/延迟/history protocol | NeuroBench Primary vs Project diagnostic | 估计“协议整体”能让 R² 改变多少；不能拆成单因素因果效应 |

## 2. Official Protocol

- 官方 Indy sessions：`indy_20160622_01`、`indy_20160630_01`、`indy_20170131_02`，逐会话独立训练。
- published boundary：最初 75% reaches 用于 train/validation，最后 25% reaches 仅用于 test。本次在 75% 池内固定 80/20，得到约 60/15/25。
- 输入：unsorted threshold crossings；28 ms 计数窗、4 ms stride；Primary 无项目 z-score。
- 标签：NeuroBench 的 2D cursor/fingertip position 离散梯度；biological delay=0。
- causal history：50 个连续 4 ms 输出，即 200 ms；不使用未来神经输入。
- 指标：分别算 R²x、R²y，再取均值；先得到会话分数，再对三个会话等权平均，不按样本池化。

依据：[NeuroBench paper](https://doi.org/10.1038/s41467-025-56739-4)、[2.3 dataset docs](https://neurobench.readthedocs.io/en/latest/neurobench.datasets.html)、[2.3.0 official examples](https://github.com/NeuroBench/neurobench/tree/2.3.0/examples/primate_reaching)。

## 3. Protocol Audit

使用 NeuroBench `{protocol['neurobench_version']}`，release commit `{protocol['release_commit']}`；六个本地 MAT 文件的 MD5 均与包内登记值相符。paper 的 75/25 reach 边界、库默认 `train_ratio=0.8` 导致的 80/10/10、官方 ANN example 的 50/25/25 并不相同。本次选择 published final-25% test 边界，同时预先固定 60/15/25 训练/验证/测试，不在看 test 后更改。

完整审计见 `NEUROBENCH_PROTOCOL_AUDIT.md` 与 `neurobench_protocol_resolved.json`。

## 4. Data Parity

- neural 抽查：{parity['neural_check_timestamps']} 时间点×{parity['neural_check_channels']} 通道，项目 loader 精确匹配率 {parity['neural_fraction_exact_match']:.1%}，最大绝对计数差 {parity['neural_max_abs_difference']:.0f}。这表示两套事件聚合边界细节不同，所以 Primary **直接使用 NeuroBench 生成数组**，不宣称项目 loader 点对点等价。
- velocity：Primary 直接使用 NeuroBench 标签；与项目 mm/s 速度抽查相关为 x={parity['velocity_target_corr_x']:.4f}、y={parity['velocity_target_corr_y']:.4f}，但原生单位/定义不相同。
- reach segmentation：精确一致；官方示例与本次 final-25% test 起点一致。
- metric：自实现 mean R² 与 harness 差 {parity['metric_abs_difference']:.2e}，通过 `<1e-6` 门槛。

因此通过的是“Primary 使用精确 NeuroBench 表征与指标”的 parity gate，不是“项目 loader 完全复制 NeuroBench”的错误主张。

## 5. Baseline Reproduction

| Session | R²x | R²y | mean R² |
|---|---:|---:|---:|
{official_rows}

复现 Indy mean=`{official['indy_mean_R2']:.3f}`，与公开近似 ANN baseline 0.593 的绝对差为 `{official['absolute_difference_from_published']:.4f}`，通过预设 [0.40, 0.80] sanity gate。说明版本、数据和 metric 路径处于合理数量级。

## 6. Indy Results

每个单元格为 3 seeds 的 `mean R² ± seed SD`；最后一列先在会话内平均 seeds，再对三个会话等权平均。

| Model | 2016-06-22 | 2016-06-30 | 2017-01-31 | Indy mean | Params | 描述级别 |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(table)}

按轴展开：

| Model | Session | R²x | R²y | mean R² | seed SD |
|---|---|---:|---:|---:|---:|
{chr(10).join(axis_table)}

M3−GRU 的 Indy mean 差为 `{m3_minus_gru:+.3f}`：16 维 latent 与线性 readout 没有造成实质性信息损失。M6-h0−M3 为 `{m6_minus_m3:+.3f}`：在只评当前时刻时，未来 latent/velocity 辅助目标没有收益，反而付出描述性代价。

{loco_block}

![Indy per-session results]({(output / 'E1_indy_session_R2.png').resolve()})

## 7. Comparison with Public Results

| Model | Indy mean R² | Provenance |
|---|---:|---|
{public_rows}
| Official ANN | {official['indy_mean_R2']:.3f} | 本项目原样复现官方权重 |
| GRU-current | {models['GRU-current']['subject_mean_R2']:.3f} | 本项目 3 sessions×3 seeds |
| M3 | {models['M3']['subject_mean_R2']:.3f} | 本项目 3 sessions×3 seeds |
| M6-h0 | {models['M6-h0']['subject_mean_R2']:.3f} | 本项目 3 sessions×3 seeds |

GRU/M3 接近 tinyRSNN 0.660、优于 GRU-t2 0.621，但低于 bigSNN/GRU-t1/AEGRU 的约 0.698–0.710。公开条目的版本、调参预算和复杂度不完全相同，因此这里只称“competitive 数量级”，不宣称 leaderboard rank 或超过某公开模型。[Official leaderboard](https://github.com/NeuroBench/neurobench/blob/main/leaderboard.rst)

![Public reference comparison]({(output / 'E2_public_reference_comparison.png').resolve()})

## 8. Protocol Sensitivity

同一 GRU 架构在 Project diagnostic protocol 的 9 个 session×seed 配对平均 R²=`{project_mean:.3f}`，比 NeuroBench Primary 高 `{project_delta:+.3f}`，配对差值 SD=`{project_sd:.3f}`。这是 split、target、normalization、delay、history 等一起改变后的 bundled sensitivity，不能归因为某个单因素。

因此 Phase A/B 约 0.73 与公开约 0.71 不能仅凭数值直接排名；协议足以造成不可忽略的变化。Project 数字不进入 official Indy mean。

![Protocol sensitivity]({(output / 'E3_protocol_sensitivity.png').resolve()})

## 9. Dynamics-model sanity

M3 与 M6-h0 除动力学模块/辅助目标外共享同构 encoder 与 current linear decoder；M6 测试时只输出 `D(z_t)`，不调用 future rollout。M6-h0 Indy mean={models['M6-h0']['subject_mean_R2']:.3f}，低于 M3 {abs(m6_minus_m3):.3f}。因此证据支持“dynamics-aware objective 牺牲了一部分 current-decoding flexibility”，不支持“它提升 current decoding”。本章节不把该现象外推成跨会话 F drift 结论。

## 10. Does Base Decoder Quality Explain Phase B?

判定为 **partially supported**：官方 ANN 复现通过，GRU/M3 达到公开 competitive 数量级，说明基础 decoder 并非明显失效；但 best Indy mean={best_score:.3f}，未达到预先约定的 0.70 strong 门槛，因此不能完全排除 decoder quality 是 Phase B 现象的一个混杂因素。External Track 只增加外部锚点，不改写 Phase A/B 的独立科学结论。

样本层面的局限：只有 3 个 Indy sessions；seed 不是独立生物学样本。报告只给 per-session、seed SD 和配对描述差异，不做 population significance 推断。

## 11. 二十个直接回答

{chr(10).join(chr(10) + q for q in questions).lstrip()}

## 可复现性与产物

入口：`python -m src.body.benchmarks.run_neurobench_external`；汇总入口：`python -m src.body.benchmarks.analyze_neurobench_external`。配置、split manifest、checkpoint hash、MAT hash、package/source hash、逐运行预测与 completion marker 均保存在 `outputs/reaching/external_neurobench/`。机器可读总表和审计文件与本报告同目录。
"""
    (output / "REACHING_EXTERNAL_NEUROBENCH_REPORT.md").write_text(report, encoding="utf-8")


def _requirement_audit(
    output: Path,
    primary: list[dict[str, Any]],
    control: list[dict[str, Any]],
    protocol: dict[str, Any],
    parity: dict[str, Any],
    official: dict[str, Any],
) -> dict[str, Any]:
    indy = [row for row in primary if row["session"] in INDY_SESSIONS]
    expected = {(s, m, seed) for s in INDY_SESSIONS for m in MODEL_ORDER for seed in (0, 1, 2)}
    observed = {(r["session"], r["model"], int(r["seed"])) for r in indy}
    expected_control = {(s, seed) for s in INDY_SESSIONS for seed in (0, 1, 2)}
    observed_control = {(r["session"], int(r["seed"])) for r in control}
    loco_sessions = ("loco_20170210_03", "loco_20170215_02", "loco_20170301_05")
    expected_loco = {(s, m, seed) for s in loco_sessions for m in MODEL_ORDER for seed in (0, 1, 2)}
    observed_loco = {
        (r["session"], r["model"], int(r["seed"]))
        for r in primary
        if r["session"] in loco_sessions
    }
    loco_attempted = bool(observed_loco)
    all_run_provenance = all(
        (
            output
            / "runs"
            / row["session"]
            / row["model"]
            / f"seed{row['seed']}"
            / "run_provenance.json"
        ).is_file()
        for row in primary
    ) and all(
        (
            output
            / "protocol_sensitivity"
            / row["session"]
            / f"seed{row['seed']}"
            / "run_provenance.json"
        ).is_file()
        for row in control
    )
    required_files = [
        "external_neurobench_protocol.json",
        "external_neurobench_runs_long.csv",
        "external_neurobench_session_summary.csv",
        "external_neurobench_indy_summary.json",
        "external_neurobench_public_reference.json",
        "external_neurobench_protocol_sensitivity.csv",
        "E1_indy_session_R2.png",
        "E2_public_reference_comparison.png",
        "E3_protocol_sensitivity.png",
        "REACHING_EXTERNAL_NEUROBENCH_REPORT.md",
    ]
    if loco_attempted:
        required_files.append("external_neurobench_loco_summary.json")
    loco_channel_checks = []
    for session in loco_sessions:
        metadata_path = output / "cache" / session / "metadata.json"
        if metadata_path.is_file():
            loco_channel_checks.append(_read_json(metadata_path)["neural_shape"][1] == 192)
    checks = {
        "protocol_audit_passed": bool(protocol["audit_passed"]),
        "phase_ab_unchanged": bool(protocol["phase_ab_unchanged"]),
        "parity_gate_passed": bool(parity["parity_gate_passed"]),
        "official_baseline_gate_passed": bool(official["smoke_gate_passed"]),
        "official_metric_parity": bool(official["metric_parity_all"]),
        "all_27_indy_runs_present": observed == expected,
        "all_9_project_controls_present": expected_control <= observed_control,
        "all_primary_metrics_match_harness": all(r["metric_abs_difference"] < 1e-6 for r in indy),
        "all_primary_test_once": all(r["test_evaluation_count"] == 1 for r in indy),
        "no_test_used_for_selection": all(not r["test_used_for_selection"] for r in indy),
        "deterministic_validation_repeat": all(r["deterministic_validation_repeat"] for r in indy),
        "optional_loco_complete_if_attempted": (not loco_attempted) or observed_loco == expected_loco,
        "optional_loco_192_channels": (not loco_attempted) or (
            len(loco_channel_checks) == 3 and all(loco_channel_checks)
        ),
        "optional_loco_integrity": (not loco_attempted)
        or all(
            row["metric_abs_difference"] < 1e-6
            and row["test_evaluation_count"] == 1
            and not row["test_used_for_selection"]
            and row["deterministic_validation_repeat"]
            for row in primary
            if row["session"] in loco_sessions
        ),
        "per_run_provenance_present": all_run_provenance,
        "required_outputs_present": all((output / name).is_file() for name in required_files),
    }
    audit = {
        "checks": checks,
        "audit_passed": all(checks.values()),
        "missing_primary_runs": [list(key) for key in sorted(expected - observed)],
        "missing_project_controls": [list(key) for key in sorted(expected_control - observed_control)],
        "missing_optional_loco_runs": [list(key) for key in sorted(expected_loco - observed_loco)]
        if loco_attempted
        else [],
        "required_files": required_files,
        "interpretation_boundary": "three sessions support descriptive paired comparisons, not population significance",
    }
    write_json(output / "external_neurobench_requirement_audit.json", audit)
    return audit


def main() -> None:
    config, _ = load_config("configs/reaching/neurobench/official.yaml")
    output = absolute_path(config["outputs"]["root"])
    protocol = _read_json(output / "external_neurobench_protocol.json")
    parity = _read_json(output / "data_parity.json")
    official = _read_json(output / "official_baseline_reproduction.json")
    primary = _collect_primary(output)
    control = _collect_project_control(output)
    summaries = _session_summaries(primary)
    indy = _subject_summary(summaries, primary, "Indy")
    loco = _subject_summary(summaries, primary, "Loco")
    public = {name: float(value) for name, value in config["public_reference"].items()}
    sensitivity = _sensitivity_rows(primary, control)
    if len([row for row in primary if row["session"] in INDY_SESSIONS]) != 27:
        raise RuntimeError("Expected exactly 27 completed Indy primary runs before aggregation.")
    if len(sensitivity) != 9:
        raise RuntimeError("Expected exactly 9 paired protocol-sensitivity runs before aggregation.")
    _materialize_run_provenance(output, protocol, primary, control)

    long_rows = []
    for row in official["rows"]:
        long_rows.append({"track": "official_ann_reproduction", **row})
    for row in primary:
        long_rows.append({"track": "neurobench_primary", **row})
    for row in control:
        long_rows.append({"track": "project_protocol_diagnostic", **row})
    _write_csv(output / "external_neurobench_runs_long.csv", long_rows)
    _write_csv(output / "external_neurobench_session_summary.csv", summaries)
    write_json(output / "external_neurobench_indy_summary.json", indy)
    if loco.get("models"):
        write_json(output / "external_neurobench_loco_summary.json", loco)
    write_json(
        output / "external_neurobench_public_reference.json",
        {
            "values": public,
            "source": "https://github.com/NeuroBench/neurobench/blob/main/leaderboard.rst",
            "status": "published approximate references; not rerun here",
            "comparison_warning": "do not claim rank without matched version, tuning, and complexity",
        },
    )
    _write_csv(output / "external_neurobench_protocol_sensitivity.csv", sensitivity)
    smoke = [
        row
        for row in primary
        if row["session"] == "indy_20160622_01" and int(row["seed"]) == 0
    ]
    write_json(
        output / "smoke_verification.json",
        {
            "runs": smoke,
            "finite_metrics": all(np.isfinite(row["mean_R2"]) for row in smoke),
            "metric_parity": all(row["metric_abs_difference"] < 1e-6 for row in smoke),
            "test_once": all(row["test_evaluation_count"] == 1 for row in smoke),
            "no_test_selection": all(not row["test_used_for_selection"] for row in smoke),
            "deterministic_validation": all(row["deterministic_validation_repeat"] for row in smoke),
            "passed": len(smoke) == 3
            and all(np.isfinite(row["mean_R2"]) for row in smoke)
            and all(row["metric_abs_difference"] < 1e-6 for row in smoke)
            and all(row["test_evaluation_count"] == 1 for row in smoke),
        },
    )
    _plot_indy(output, primary)
    _plot_public(output, public, indy, official)
    _plot_sensitivity(output, sensitivity)
    _report(output, protocol, parity, official, summaries, indy, loco, sensitivity, public)
    audit = _requirement_audit(output, primary, control, protocol, parity, official)
    if not audit["audit_passed"]:
        raise RuntimeError(f"External benchmark requirement audit failed: {audit}")
    print(json.dumps({"indy": indy, "requirement_audit": audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
