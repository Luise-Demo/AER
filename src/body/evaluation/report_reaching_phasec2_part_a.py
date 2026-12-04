"""Report the fixed E1 contrast without treating pending AER comparisons as observed."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats, add_bh, json_finite
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def select(table: pd.DataFrame, method: str, seconds: int) -> pd.DataFrame:
    return table[(table.method == method) & (table.context_seconds == seconds) &
                 (table.context_style == 'first') & (table.horizon_ms == 0)]


def compare(table: pd.DataFrame, a: str, b: str, seconds: int, value: str = 'mean_r2') -> dict:
    return dict(method_a=a, method_b=b, context_seconds=seconds, horizon_ms=0, value=value,
        **paired_stats(select(table, a, seconds), select(table, b, seconds), value=value,
                       samples=5000, seed=20260912))


def diagnostic_comparisons(frame: pd.DataFrame) -> dict:
    groups = {}
    for family, values in [('geometry', ['mean_mismatch_rms', 'covariance_mismatch']),
                          ('source_probe', ['source_linear_probe_r2']),
                          ('representation_shape', ['effective_rank', 'linear_cka', 'procrustes_residual'])]:
        records = []
        for seconds in (30, 60):
            for value in values:
                local = frame[(frame.context_seconds == seconds) & (frame.horizon_ms == 0) &
                    frame.method.isin(['m3_E1_r8_d6_o1', 'm6_E1_r8_d6_o1'])].copy()
                local['eligible'] = np.isfinite(local[value])
                if value in ('mean_mismatch_rms', 'covariance_mismatch', 'linear_cka', 'procrustes_residual'):
                    local['eligible'] &= local.behavior_conditioned_reliable
                coverage = local.groupby(['method', 'fold_id', 'session_id']).agg(
                    all_eligible=('eligible', 'all'), seeds=('seed', 'nunique'))
                good = coverage[(coverage.all_eligible) & (coverage.seeds == 3)]
                sets = [set(good.loc[m].index) if m in good.index.get_level_values('method') else set()
                        for m in ('m3_E1_r8_d6_o1', 'm6_E1_r8_d6_o1')]
                common = sets[0] & sets[1]
                if len(common) < 3:
                    records.append(dict(value=value, context_seconds=seconds, n_sessions=len(common),
                        evidence='insufficient_evidence', reason='fewer than three jointly eligible sessions'))
                    continue
                selected = local[[tuple(x) in common for x in local[['fold_id', 'session_id']].to_numpy()]]
                result = compare(session_means(selected, value=value), 'm6_E1_r8_d6_o1',
                    'm3_E1_r8_d6_o1', seconds, value)
                result['jointly_eligible_sessions'] = len(common)
                result['source_relative_diagnostic_only'] = True
                records.append(result)
        add_bh(records)
        groups[family] = records
    return groups


def stat_sentence(record: dict) -> str:
    if 'mean_delta' not in record:
        return f'{record["value"]}: 共同可靠 sessions={record["n_sessions"]}，证据不足。'
    q = record.get('interim_bh_q_with_pending_AER_p1', record.get('bh_q'))
    return (f'{record["context_seconds"]} s，{record["value"]}: mean Δ={record["mean_delta"]:+.4f}，'
        f'median Δ={record["median_delta"]:+.4f}，95% CI [{record["ci_low"]:+.4f}, {record["ci_high"]:+.4f}]，'
        f'Wilcoxon p={record["wilcoxon_p"]:.5g}，q={q:.5g}，'
        f'{round(record["fraction_improved"]*record["n_sessions"])}/{record["n_sessions"]} 正增量。')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs/reaching/phaseC2_aer')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    verify_hashes(read_json(root / 'PHASEC2_PROTOCOL_LOCK.json')['artifact_hashes'])
    audit = read_json(root / 'PART_A_NUMERICAL_VERIFICATION.json')
    if audit['status'] != 'passed' or audit['table_sha256'] != digest(root / 'm3_m6_e1_control.csv'):
        raise RuntimeError('Independent Part A prediction verification is required')
    representation = read_json(root / 'PARTA_REPRESENTATION_COMPLETED.json')
    if representation['status'] != 'completed' or representation['canonical_methods'] != 4:
        raise RuntimeError('Complete source-family representation diagnostics are required')
    verify_hashes(representation['artifact_hashes'])
    raw = pd.read_csv(root / 'm3_m6_e1_control.csv')
    main = session_means(raw)
    if not (main.seed_count == 3).all():
        raise RuntimeError('Every Part A cell requires three seeds')
    primary = [compare(main, 'm6_E1_r8_d6_o1', 'm3_E1_r8_d6_o1', seconds) for seconds in (30, 60)]
    pending = [dict(wilcoxon_p=1., status='AER_not_yet_run', context_seconds=seconds) for seconds in (30, 60)]
    add_bh(primary + pending)
    for record in primary:
        record['interim_bh_q_with_pending_AER_p1'] = record.pop('bh_q')
        record['final_representation_family_q_pending'] = True
        record['practical_equivalence_95ci_inside_001'] = record['ci_low'] > -.01 and record['ci_high'] < .01
    frozen = [compare(main, 'm6_frozen', 'm3_frozen', seconds) for seconds in (30, 60)]
    add_bh(frozen)
    baseline = [compare(main, f'{source}_E1_r8_d6_o1', f'{source}_frozen', seconds)
                for source in ('m3', 'm6') for seconds in (30, 60)]
    add_bh(baseline)
    diagnostics = pd.read_csv(root / 'm3_m6_representation_diagnostics.csv')
    diagnostic_stats = diagnostic_comparisons(diagnostics)
    result = dict(at=timestamp(), status='part_a_report_ready_for_review', primary=primary,
        primary_family='representation: 4 planned E1/AER×30/60s; pending AER p=1 for interim only',
        frozen_source=frozen, E1_baseline=baseline, diagnostics=diagnostic_stats,
        source_adapter_selection_uses_no_future_metrics=True,
        numerical_audit_sha256=digest(root / 'PART_A_NUMERICAL_VERIFICATION.json'))
    write_json(root / 'PART_A_STATISTICS.json', json_finite(result))
    main.to_csv(root / 'part_a_session_summary.csv', index=False)
    labels = ['M3 frozen', 'M6 frozen', 'M3 + E1', 'M6 + E1']
    methods = ['m3_frozen', 'm6_frozen', 'm3_E1_r8_d6_o1', 'm6_E1_r8_d6_o1']
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for ax, seconds in zip(axes[:2], (60, 30)):
        a = select(main, methods[2], seconds).set_index('session_id')
        b = select(main, methods[3], seconds).set_index('session_id').loc[a.index]
        low = min(a.mean_r2.min(), b.mean_r2.min())-.03
        high = max(a.mean_r2.max(), b.mean_r2.max())+.03
        ax.plot([low, high], [low, high], '--', c='#888888', lw=1)
        ax.scatter(a.mean_r2, b.mean_r2, c='#126e82', s=32)
        ax.set(xlim=(low, high), ylim=(low, high), xlabel='M3 + E1 current R²',
               ylabel='M6 + E1 current R²', title=f'{seconds}s first context; n=11 sessions')
        ax.set_aspect('equal', adjustable='box')
    pivot = main[(main.context_seconds == 60) & (main.context_style == 'first')].pivot(
        index='session_id', columns='method', values='mean_r2').reindex(columns=methods)
    for _, row in pivot.iterrows():
        axes[2].plot(range(4), row.to_numpy(float), c='#999999', alpha=.3, lw=.7)
    axes[2].plot(range(4), pivot.mean(0), 'o-', c='#126e82', lw=2)
    axes[2].set_xticks(range(4), labels, rotation=25, ha='right')
    axes[2].set(ylabel='Current R²', title='60s; session means after averaging 3 seeds')
    fig.suptitle('Phase C.2 Part A: fixed rank-8 / 6-output E1, F disabled')
    fig.tight_layout()
    figure = root / 'A1_M3_vs_M6_E1_current.png'
    fig.savefig(figure, dpi=180, bbox_inches='tight'); plt.close(fig)
    summary = main[main.context_style == 'first'].groupby(['method', 'context_seconds']).mean_r2.mean().unstack()
    rows = '\n'.join(f'| {method} | {summary.loc[method, 30]:.4f} | {summary.loc[method, 60]:.4f} |' for method in methods)
    findings = '\n\n'.join(stat_sentence(r) for r in primary)
    diagnostic_text = '\n\n'.join(f'**{family}**\n\n' + '\n\n'.join(stat_sentence(r) for r in records)
                                    for family, records in diagnostic_stats.items())
    report = f'''# Phase C.2 Part A：M3/M6 的 matched E1 对照

18 个 E1 adapter fits 与 18 个 frozen model evaluations 完成；3 folds、3 seeds、11 个不同 fold-test sessions。每个 session/seed 保存 30/60 s first 和三个 random contexts，所有拟合、预测与表征提取使用服务器 GPU。

## 真实比较与方法

两种源 encoder 的输入/projection/GRU/state 维度均为 96/64/64/16。E1 为 r8/6/O-on，共享 adapter 初始化完全相同；context 网络、reference、episodes、current loss、optimizer 和早停匹配。源模型与 D0 冻结，current 直接 D0(z)，不调用 F。M3/M6 源训练目标不同，结果只能解释为给定匹配协议下的 source-training association。

## 当前预测

| method | first30 s mean R² | first60 s mean R² |
| --- | ---: | ---: |
{rows}

M6+E1 − M3+E1：

{findings}

上面的 q 是四项 representation family 中尚未运行 AER 两项保守置 p=1 的 **interim q**；最终完整 family 的 q 在 AER 完成后计算。原始 p、CI、配对 session 数和日期聚类敏感性均保留在 JSON。不能把不显著写成相等；±0.01 R² 的实用等价区间在实验前登记。

## Source-relative 表征诊断

{diagnostic_text}

几何比较使用每个模型自己的 source 标度和相同 source 速度分箱；只有共同可靠的三-seed sessions 进入相应配对统计。Procrustes/CKA 比较匹配行为 bins 的中心，不是用 target 拟合部署对齐。Source probes 完全在 source train 拟合；future probe 只作离线描述，不用于 AER 选择。四个 canonical bundles 经严格验证，原子单元是 4 秒原始时间支持块，不是独立行为试次。

## 数值审计与限制

全部 {audit['prediction_files']} 个预测文件与 {audit['matched_training_episodes']} 个共有训练 episodes 通过独立核对，最大 R² 误差 {audit['maximum_r2_difference']:.3g}；源参数逐 tensor 与原 checkpoint 保持完全一致。每个 first/random 条件的 M3/M6/Frozen 使用同一 truth、query origins 与 context intervals。

原 rolling folds 保留了五个跨 fold validation/test 角色重复的 sessions，development 不是新独立确认。只有 Indy 一只动物，源目标的差异也不能唯一归因于真实动力学。原 late Indy/Loco 不参与 Part A 训练或选择。

下一步是审阅本报告和实际图，再实现 AER。Part A 完成不等于 Phase C.2 完成。
'''
    path = root / 'PHASEC2_PART_A_REPORT.md'
    path.write_text(report)
    files = [path, figure, root / 'PART_A_STATISTICS.json', root / 'part_a_session_summary.csv',
             root / 'PHASEC2_STATISTICAL_PROTOCOL.md']
    write_json(root / 'PART_A_REPORT_COMPLETED.json', dict(status='completed', at=timestamp(),
        artifact_hashes={str(p): digest(p) for p in files}, visual_and_scientific_review_still_required=True))
    print('Part A statistics, first figure and report generated; review actual artifacts before AER', flush=True)


if __name__ == '__main__':
    main()
