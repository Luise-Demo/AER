"""Current AER report and required scientific figures after independent validation."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.evaluation.reaching_phasec1_probes import session_means
from src.body.evaluation.reaching_phasec2_current_statistics import subset
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


COLORS = ['#8db7d0', '#e7b28e', '#146c94', '#ce6b27']
LABELS = ['M3 + E1', 'M6 + E1', 'M3 + AER', 'M6 + AER']


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Finite session means are required for plotting')
    rng = np.random.default_rng(20260912)
    boot = values[rng.integers(len(values), size=(5000, len(values)))].mean(1)
    return float(values.mean()), float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


def save(fig, root: Path, name: str) -> Path:
    fig.tight_layout()
    path = root / name
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return path


def diagnostic_pivot(raw: pd.DataFrame, methods: list[str], seconds: int, value: str,
                     horizon: int = 0, reliable: bool = False) -> pd.DataFrame:
    local = raw[raw.method.isin(methods) & raw.context_seconds.eq(seconds) & raw.horizon_ms.eq(horizon)].copy()
    local['eligible'] = np.isfinite(local[value])
    if reliable:
        local['eligible'] &= local.behavior_conditioned_reliable.eq(True)
    coverage = local.groupby(['method', 'fold_id', 'session_id']).agg(
        eligible=('eligible', 'all'), seeds=('seed', 'nunique'))
    valid = coverage[coverage.eligible & coverage.seeds.eq(3)]
    sets = [set(valid.loc[m].index) if m in valid.index.get_level_values('method') else set() for m in methods]
    common = set.intersection(*sets)
    local = local[[tuple(x) in common for x in local[['fold_id', 'session_id']].to_numpy()]]
    if not common:
        return pd.DataFrame(columns=methods)
    means = session_means(local, value=value)
    return means.pivot(index=['fold_id', 'session_id'], columns='method', values=value).reindex(columns=methods)


def paired_dots(ax, pivot: pd.DataFrame, ylabel: str, title: str) -> None:
    if len(pivot) < 3:
        ax.text(.5, .5, f'Insufficient jointly reliable sessions (n={len(pivot)})', ha='center', transform=ax.transAxes)
    else:
        for _, row in pivot.iterrows():
            ax.plot(range(4), row, '-', c='#999999', alpha=.25, lw=.7)
        for i, method in enumerate(pivot.columns):
            mean, low, high = mean_ci(pivot[method].to_numpy())
            ax.scatter(np.full(len(pivot), i), pivot[method], c=COLORS[i], s=17, alpha=.65)
            ax.errorbar(i, mean, yerr=[[mean-low], [high-mean]], fmt='D', c='#222222', capsize=3, markersize=4)
    ax.set_xticks(range(4), LABELS, rotation=20, ha='right')
    ax.set(ylabel=ylabel, title=f'{title}; joint n={len(pivot)}')


def figures(root: Path, table: pd.DataFrame, lock: dict, diagnostics: pd.DataFrame) -> list[Path]:
    selected = {source: lock['selected_arms'][source]['id'] for source in ('m3', 'm6')}
    methods = ['m3_E1_r8_d6_o1', 'm6_E1_r8_d6_o1', selected['m3'], selected['m6']]
    files = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, seconds in zip(axes, (60, 30)):
        a = subset(table, selected['m3'], seconds).set_index('session_id')
        b = subset(table, selected['m6'], seconds).set_index('session_id').loc[a.index]
        low, high = min(a.mean_r2.min(), b.mean_r2.min())-.03, max(a.mean_r2.max(), b.mean_r2.max())+.03
        ax.plot([low, high], [low, high], '--', c='#999999', lw=1)
        ax.scatter(a.mean_r2, b.mean_r2, c='#146c94', s=30)
        ax.set(xlim=(low, high), ylim=(low, high), xlabel='M3 + selected AER current R²',
               ylabel='M6 + selected AER current R²', title=f'{seconds}s first; n={len(a)} sessions')
        ax.set_aspect('equal', adjustable='box')
    fig.suptitle('Current-only common AER selection; session means after 3 seeds')
    files.append(save(fig, root, 'A2_M3_vs_M6_AER_current.png'))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    template = lock['selected_arms']['m3']
    for ax, seconds in zip(axes, (60, 30)):
        for source, color in [('m3', '#146c94'), ('m6', '#ce6b27')]:
            summaries = []
            for budget in (6, 12, 24):
                candidate, = [a for a in lock['retained_arms'] if a['base'] == source and a['dof'] == budget and
                    all(a.get(k) == template.get(k) for k in ('location', 'rank', 'code_mode', 'channel_kind'))]
                summaries.append(mean_ci(subset(table, candidate['id'], seconds).mean_r2.to_numpy()))
            mean, low, high = np.asarray(summaries).T
            ax.errorbar([6, 12, 24], mean, yerr=[mean-low, high-mean], fmt='o-', c=color, capsize=3, label=source.upper())
        ax.axvline(template['dof'], c='#888888', ls=':', lw=1)
        ax.set(xticks=[6, 12, 24], xlabel='Total learned context outputs (including O)', ylabel='Current R²',
               title=f'{seconds}s first; fixed location/rank/code')
        ax.legend()
    fig.suptitle('Budget curve: 11 session means; 5000-session bootstrap 95% intervals')
    files.append(save(fig, root, 'A4_AER_budget_curve.png'))
    channel = pd.read_csv(root / 'aer_channel_diagnostics.csv')
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True)
    for i, source in enumerate(('m3', 'm6')):
        for j, budget in enumerate((6, 12, 24)):
            arms = [a for a in lock['retained_arms'] if a['base'] == source and a['dof'] == budget and
                    a['location'] in ('AER1', 'AER6')]
            arms.sort(key=lambda a: (a['location'], a.get('code_mode', '')))
            diag, off, labels = [], [], []
            for arm in arms:
                local = channel[channel.method.eq(arm['id']) & channel.context_seconds.eq(60) & channel.context_style.eq('first')]
                local = local[local.fractions_defined.eq(True)]
                per_session = local.groupby(['fold_id', 'session_id'])[['diag_squared_fraction', 'offdiag_squared_fraction']].mean()
                diag.append(per_session.diag_squared_fraction.mean())
                off.append(per_session.offdiag_squared_fraction.mean())
                labels.append(arm['location']+('\n'+arm['code_mode'] if 'code_mode' in arm else ''))
            ax = axes[i, j]
            ax.bar(range(len(labels)), diag, color='#146c94', label='Diagonal squared fraction')
            ax.bar(range(len(labels)), off, bottom=diag, color='#ce6b27', label='Off-diagonal squared fraction')
            ax.set_xticks(range(len(labels)), labels)
            ax.set(ylim=(0, 1.03), title=f'{source.upper()}, total{budget} outputs', ylabel='Fraction of extra M-I energy')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, 1.045), ncol=2, fontsize=9)
    fig.suptitle('60s first context; extra learned channel map before O; model diagnostic only')
    files.append(save(fig, root, 'A5_channel_diag_vs_offdiag.png'))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for i, seconds in enumerate((60, 30)):
        for j, (value, label) in enumerate([('mean_mismatch_rms', 'Mean mismatch RMS'),
                                           ('covariance_mismatch', 'Covariance mismatch')]):
            pivot = diagnostic_pivot(diagnostics, methods, seconds, value, reliable=True)
            paired_dots(axes[i, j], pivot, label+' (lower is better)', f'{seconds}s source-relative')
    fig.suptitle('Behavior-conditioned mismatch; plot uses jointly reliable sessions across all4 models')
    files.append(save(fig, root, 'A6_AER_covariance_mismatch.png'))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, seconds in zip(axes[:2], (60, 30)):
        paired_dots(ax, diagnostic_pivot(diagnostics, methods, seconds, 'source_linear_probe_r2'),
                    'Source current-probe R²', f'{seconds}s first')
    for method, label, color in zip(methods, LABELS, COLORS):
        values = []
        for horizon in (0, 64, 128, 256):
            pivot = diagnostic_pivot(diagnostics, methods, 60, 'source_linear_probe_r2', horizon)
            values.append(pivot[method].mean() if len(pivot) >= 3 else np.nan)
        axes[2].plot([0, 64, 128, 256], values, 'o-', label=label, c=color)
    axes[2].set(xticks=[0, 64, 128, 256], xlabel='Probe target horizon (ms)', ylabel='Source-probe transfer R²',
                title='60s; future probes descriptive only')
    axes[2].legend(fontsize=8)
    fig.suptitle('Probes fitted on source train only; never used to select the AER architecture')
    files.append(save(fig, root, 'A7_AER_probe_transfer.png'))
    return files


def sentence(record: dict) -> str:
    if record.get('mean_delta') is None:
        return f'{record.get("value", "contrast")}: insufficient jointly reliable observations.'
    return (f'{record["context_seconds"]}s: Δmean={record["mean_delta"]:+.4f}, '
        f'Δmedian={record["median_delta"]:+.4f},95%CI[{record["ci_low"]:+.4f},{record["ci_high"]:+.4f}], '
        f'p={record["wilcoxon_p"]:.5g},q={record["bh_q"]:.5g},'
        f'positive={round(record["fraction_improved"]*record["n_sessions"])}/{record["n_sessions"]}.')


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    for name in ('AER_READY_FOR_REVIEW.json', 'AER_DETAILED_COST_AUDIT.json'):
        verify_hashes(read_json(root / name)['artifact_hashes'])
    lock = read_json(root / 'AER_SELECTION.json')
    stats = read_json(root / 'AER_CURRENT_STATISTICS.json')
    representation = read_json(root / 'AER_REPRESENTATION_STATISTICS.json')
    table = pd.read_csv(root / 'aer_current_session_summary.csv')
    diagnostics = pd.concat([pd.read_csv(root / name) for name in
        ('m3_m6_representation_diagnostics.csv', 'aer_representation_diagnostics.csv')], ignore_index=True)
    files = figures(root, table, lock, diagnostics)
    selected = [lock['selected_arms'][source]['id'] for source in ('m3', 'm6')]
    methods = ['m3_frozen', 'm6_frozen', 'm3_E1_r8_d6_o1', 'm6_E1_r8_d6_o1']+selected
    lines = ['| Method |30s current R²|60s current R²|', '|---|---:|---:|']
    for method in methods:
        lines.append(f'|{method}|{subset(table, method, 30).mean_r2.mean():.4f}|{subset(table, method, 60).mean_r2.mean():.4f}|')
    families = stats['families']
    primary = '\n\n'.join(f'**{family}**\n\n'+'\n\n'.join(
        f'{r["method_a"]} − {r["method_b"]}: {sentence(r)}' for r in families[family])
        for family in ('representation', 'AER', 'budget', 'FullHyper'))
    diagnostic_text = '\n\n'.join(f'**{family}**\n\n'+'\n\n'.join(
        f'{r["contrast"]}/{r["value"]}: {sentence(r)}' for r in records)
        for family, records in representation['families'].items())
    negatives = []
    for source in ('m3', 'm6'):
        for seconds in (30, 60):
            a = subset(table, lock['selected_arms'][source]['id'], seconds).set_index('session_id').mean_r2
            for baseline in (f'{source}_frozen', f'{source}_E1_r8_d6_o1'):
                b = subset(table, baseline, seconds).set_index('session_id').mean_r2.loc[a.index]
                negatives.append(f'{source.upper()} {seconds}s，相对 {baseline}，{int((a-b<0).sum())}/11 sessions 为负增量。')
    report = f'''# Phase C.2 Part B：完整 AER current 对照

当前共同锁定方案是 **{lock['selected_common']}**。选择仅使用三-seed validation60s current，未使用 fold-test、未来表现、probe 或几何指标。全部保留位置/代码/6、12、24预算及 FullHyper 都保留三个 seeds；下面是11个 development sessions 内平均 seeds 后的结果。

这里“未使用 fold-test”指各模型自身折内的角色边界，并不表示全局会话完全排除：11个测试会话中有5个也在后续折充当validation会话，共同架构选择汇总了这些验证分数。因此，整体结果是开发集选择条件下的探索性比较，不是严格嵌套交叉验证或无偏的跨会话泛化估计；bootstrap和BH不能消除这种选择依赖。具体会话见 ROLLING_SELECTION_SCOPE.md。原12个late会话仍完全排除在所有development角色之外。

{chr(10).join(lines)}

## 完整比较族

{primary}

这里的 representation q 已使用完整四项族，取代 Part A 的 interim q。Location32、shared-code12 和其他预先登记的次要比较保存在 AER_CURRENT_STATISTICS.json，不能挑选显著子集重新分族。不显著不代表相等；只有预定±.01区间内完全包含配对95%CI时才满足本研究的保守实用等价判据。

## 负适配与表示诊断

{chr(10).join(negatives)}

{diagnostic_text}

几何/当前probe/shape分别使用完整16/8/24项BH族。图中为了画四模型配对线使用四模型共同可靠sessions；统计本身按每个已登记对比的共同可靠三-seed sessions计算，两者样本数如实标出。Future source probes仅作描述，不属于AER选择指标。

## 参数化与成本解释

AER所有6/12/24预算包含O的一个输出，没有额外alphaE。共享代码AER6与分层代码虽然输出总数一致，共享basis参数量不同。AER1与AER0在同一预算中重新分配gain/mix/bias，不能视为纯物理通道置换实验。FullHyper生成32208encoder deltas加O，但128宽头的输出变化空间受限，不能把32208个输出当成独立的target自由度。其更大shared容量与更强trust正则均属解释限制。

这些维数只描述固定经验moments条件下的学习输出。O还使用目标会话的96个均值和96个标准差，因此完整跨context的O合成映射并不受6/12/24维上界限制。小预算成功最多支持在这种经验校准之上的紧凑学习修正；不能证明总体session/electrode漂移只有几维。细节见 AER_BUDGET_INTERPRETATION.md。

固定E1中的alphaE与系数存在尺度冗余，其名义6输出对应的有效学习方向上界为5；AER去掉了这项冗余。加上独立低秩basis与适配位置的变化，AER−E1应解释为已登记的参数化对比，不能当成只改变位置的一因素因果干预。

详细成本见 aer_detailed_cost_accounting.csv；真实GPU查询时间见 phaseC2_current_gpu_benchmark.csv。计时采用同设备、fold1/seed0、同一session和resident inputs，warm5/repeat20，分别计batch1/384，并明确这不是每个checkpoint独立测量的时间置信区间。FLOPs是排除非线性、逐元素运算、标准化和传输的multiply-add估算。训练成本不得在不同context统计行间重复相加。

Channel诊断保存额外M、O合成映射及奇异谱；A5堆叠的是范数比例的平方。系数稳定性仅在相同fold/source/seed/模型坐标内，用三个random contexts计算；方差比例不是无偏ICC，也不代表真实神经元对应或自然encoder漂移维数。

本阶段只是给定Indy数据和已暴露development设计的模型证据，既不证明真实流形恢复，也不因FullHyper无显著优势就证明生物学漂移低维。接下来仍需完成锁定的LDF/显式F结构对照、secondary contexts、最终retrospective和40问总报告。
'''
    path = root / 'PHASEC2_PART_B_REPORT.md'
    path.write_text(report)
    files.append(path)
    write_json(root / 'PART_B_REPORT_COMPLETED.json', dict(status='completed', at=timestamp(),
        artifact_hashes={str(path): digest(path) for path in files}, visual_and_scientific_review_required=True,
        PhaseC2_completed=False))
    print('PartB current report and A2/A4/A5/A6/A7 figures generated; actual visual review required', flush=True)


if __name__ == '__main__':
    main()
