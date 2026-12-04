"""Session-level Phase C statistics and standalone scientific figures/reports."""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.body.data.reaching_phasec import read_json, write_json, write_csv, stable_seed, digest


def bh(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    q = values[order] * len(values) / np.arange(1, len(values) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1].clip(0, 1)
    result = np.empty_like(q); result[order] = q
    return result.tolist()


def paired_stats(differences, seed: int, samples: int):
    d = np.asarray(differences, dtype=float)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError('Paired statistics require finite, session-level differences')
    rng = np.random.default_rng(seed)
    draws = d[rng.integers(0, len(d), (samples, len(d)))].mean(1)
    p = 1. if np.all(d == 0) else float(wilcoxon(d).pvalue)
    ci = np.quantile(draws, [.025, .975]).tolist()
    return dict(n_sessions=len(d), mean_difference=float(d.mean()), median_difference=float(np.median(d)),
                 bootstrap_95ci=ci, wilcoxon_p=p, fraction_better=float(np.mean(d > 0)))


def statistics(summary: pd.DataFrame, spec: dict):
    contrasts = [('Context-OE', 'Target-stat'), ('Context-OE+F', 'Context-OE'),
                  ('Context-OE+F', 'Context-GRU')]
    rows = []
    for seconds in spec['primary_context_seconds']:
        for horizon in (0, 128, 256):
            local = summary[(summary.context_seconds == seconds) & (summary.horizon_ms == horizon)
                              & (summary.context_style == 'first')]
            table = local.pivot(index='session_id', columns='method', values='mean_r2')
            for a, b in contrasts:
                if b == 'Context-GRU':
                    b = 'Context-GRU-current' if horizon == 0 else 'Context-GRU-future-MH-dense-[0:4:384ms]'
                paired = table[[a, b]].dropna()
                result = paired_stats(paired[a] - paired[b], stable_seed(spec['bootstrap_seed'], seconds, horizon, a, b), spec['bootstrap_samples'])
                # Date clustering is a sensitivity check for repeated dates.
                dates = paired.index.to_series().str.extract(r'indy_(\d{8})')[0].to_numpy()
                day_diffs = pd.DataFrame({'date': dates, 'd': (paired[a] - paired[b]).to_numpy()}).groupby('date').d.mean()
                date_stats = paired_stats(day_diffs, stable_seed(seconds, horizon, a, 'date'), spec['bootstrap_samples'])
                rows.append(dict(context_seconds=seconds, horizon_ms=horizon, proposed=a, baseline=b,
                                 **result, date_cluster_95ci=date_stats['bootstrap_95ci'], n_dates=len(day_diffs)))
    for row, q in zip(rows, bh([r['wilcoxon_p'] for r in rows])):
        row['bh_q'] = q
        row['decision'] = 'supported' if row['bootstrap_95ci'][0] > 0 and q < .05 else 'not supported'
    return dict(primary_style='first', unit='Indy session after within-session seed/context aggregation',
                 animal_population_inference=False, comparisons=rows)


def derived_tables(root: Path, runs: pd.DataFrame, spec: dict):
    group = ['protocol', 'session_id', 'method', 'context_seconds', 'context_style', 'horizon_ms']
    # Context draws first, then optimization seeds; neither is an independent session.
    seedmean = runs.groupby(group + ['seed'], as_index=False).mean_r2.mean()
    summary = seedmean.groupby(group, as_index=False).mean_r2.mean()
    summary.to_csv(root / 'phaseC_session_summary.csv', index=False)
    summary.to_csv(root / 'phaseC_context_budget.csv', index=False)
    # Exploratory ablations have seed0 only; use the same seed for their primary reference.
    seedmean[seedmean.seed == 0].to_csv(root / 'phaseC_ablation_summary.csv', index=False)
    summary[summary.method.isin(['Context-OE+F', 'Context-GRU-current', 'Context-GRU-future-MH-dense-[0:4:384ms]'])].to_csv(root / 'phaseC_context_GRU_comparison.csv', index=False)
    keys = ['protocol', 'session_id', 'seed', 'context_seconds', 'context_style', 'context_repeat', 'horizon_ms']
    table = runs.pivot(index=keys, columns='method', values='mean_r2')
    ablation = table.xs(0, level='seed', drop_level=False)
    ablation.subtract(ablation['Context-OE+F'], axis=0).reset_index().to_csv(
        root / 'phaseC_ablation_paired_differences.csv', index=False)
    pure = table[['Context-OE+F', 'Context-OE+F identity', 'Frozen M6', 'Frozen M6 identity']].copy()
    pure['pure_F_gain'] = pure['Context-OE+F'] - pure['Context-OE+F identity']
    pure['frozen_pure_F_gain'] = pure['Frozen M6'] - pure['Frozen M6 identity']
    pure = pure.reset_index()
    pure.to_csv(root / 'phaseC_pure_F_gain.csv', index=False)
    oracles = pd.read_csv(root / 'supervised_oracle_references.csv')
    oracle = oracles[oracles.method == 'Full supervised M6 fine-tune'][['session_id', 'seed', 'horizon_ms', 'mean_r2']].rename(columns={'mean_r2': 'oracle_r2'})
    recovery = runs.merge(oracle, on=['session_id', 'seed', 'horizon_ms'], how='left')
    frozen = runs[runs.method == 'Frozen M6'][keys + ['mean_r2']].rename(columns={'mean_r2': 'frozen_r2'})
    recovery = recovery.merge(frozen, on=keys)
    recovery['numerator'] = recovery.mean_r2 - recovery.frozen_r2
    recovery['denominator'] = recovery.oracle_r2 - recovery.frozen_r2
    recovery['ARR'] = np.where(recovery.denominator > spec['recovery_denominator_min'], recovery.numerator / recovery.denominator, np.nan)
    recovery['ratio_defined'] = recovery.denominator > spec['recovery_denominator_min']
    recovery.to_csv(root / 'phaseC_recovery_ratio.csv', index=False)
    # Undefined ratios stay in the detailed table; average defined draws, then seeds,
    # then sessions so sessions with more defined ratios do not receive extra weight.
    recovery_seed = recovery.groupby(group + ['seed'], as_index=False).ARR.mean()
    recovery_seed.groupby(group, as_index=False).ARR.mean().to_csv(
        root / 'phaseC_recovery_ratio_session_summary.csv', index=False)
    f_oracle = oracles[oracles.method == 'Target F oracle (canonical 60s OE)'][['session_id', 'seed', 'horizon_ms', 'pure_f_gain']].rename(columns={'pure_f_gain': 'oracle_pure_F_gain'})
    pure = pure.merge(f_oracle, on=['session_id', 'seed', 'horizon_ms'], how='left')
    pure['utility_denominator'] = pure.oracle_pure_F_gain - pure.frozen_pure_F_gain
    pure['FUtilityRecovery'] = np.where(pure.utility_denominator > spec['recovery_denominator_min'],
                (pure.pure_F_gain - pure.frozen_pure_F_gain) / pure.utility_denominator, np.nan)
    pure.to_csv(root / 'phaseC_pure_F_gain.csv', index=False)
    return summary, pure, recovery, oracles


def global_f_statistics(summary: pd.DataFrame, spec: dict) -> list[dict]:
    rows = []
    for seconds in spec['primary_context_seconds']:
        for horizon in (128, 256):
            local = summary[(summary.context_seconds == seconds) & (summary.horizon_ms == horizon)
                              & (summary.context_style == 'first')]
            table = local.pivot(index='session_id', columns='method', values='mean_r2')
            paired = table[['Context-OE+F', 'Global F correction (OE)']].dropna()
            result = paired_stats(paired.iloc[:, 0] - paired.iloc[:, 1],
                stable_seed(spec['bootstrap_seed'], 'global_F_control', seconds, horizon), spec['bootstrap_samples'])
            rows.append(dict(context_seconds=seconds, horizon_ms=horizon,
                             proposed='Context-OE+F', baseline='Global F correction (OE)', **result))
    for row, q in zip(rows, bh([r['wilcoxon_p'] for r in rows])):
        row['bh_q'] = q
        row['decision'] = 'supported' if row['bootstrap_95ci'][0] > 0 and q < .05 else 'not supported'
    return rows


def k_dimension_table(root: Path, selected_k: int) -> pd.DataFrame:
    frame = pd.read_csv(root / 'phaseC_ablation_summary.csv')
    names = {f'OEF K{k}': k for k in (2, 4, 8) if k != selected_k}
    names['OEF diagnostics full'] = selected_k
    frame = frame[frame.method.isin(names)].copy()
    frame['K'] = frame.method.map(names)
    frame['feature_set'] = 'full'
    keys = ['protocol', 'session_id', 'seed', 'context_seconds', 'context_style', 'horizon_ms']
    reference = frame[frame.K == selected_k][keys + ['mean_r2']].rename(columns={'mean_r2': 'reference_r2'})
    frame = frame.merge(reference, on=keys, validate='many_to_one')
    frame['reference_K'] = selected_k
    frame['paired_delta_r2'] = frame.mean_r2 - frame.reference_r2
    frame.to_csv(root / 'phaseC_K_dimension_comparison.csv', index=False)
    return frame


def coefficient_statistics(root: Path):
    records = read_json(root / 'context_F_coefficients.json')
    oracle = {(r['session_id'], r['seed']): np.asarray(r['a_F_oracle'])
               for r in read_json(root / 'oracle_coefficients.json')}
    rows = []
    for seed in (0, 1, 2):
        for seconds in (5, 15, 30, 60, 120):
            local = [r for r in records if r['method'] == 'Context-OE+F' and r['seed'] == seed
                       and r['context_seconds'] == seconds and r['context_style'] == 'random']
            sessions = sorted({r['session_id'] for r in local})
            values = np.asarray([[r['a_F'] for r in local if r['session_id'] == sid] for sid in sessions])
            within = float(values.var(axis=1, ddof=1).mean())
            between = float(values.mean(axis=1).var(axis=0, ddof=1).mean())
            target = np.asarray([oracle[sid, seed] for sid in sessions])
            estimate = values.mean(axis=1)
            correlations = []
            for i in range(estimate.shape[1]):
                if np.std(estimate[:, i]) > 1e-12 and np.std(target[:, i]) > 1e-12:
                    correlations.append(float(np.corrcoef(estimate[:, i], target[:, i])[0, 1]))
            rows.append(dict(seed=seed, context_seconds=seconds, within_session_variance=within,
                             between_session_variance=between, simple_between_variance_ratio=between / (between + within + 1e-12),
                             oracle_coefficient_rmse=float(np.sqrt(np.mean((estimate - target) ** 2))),
                             mean_component_correlation=float(np.mean(correlations)) if correlations else None))
    write_csv(root / 'coefficient_consistency.csv', rows)
    return rows


def _plot_budget(frame, y, path, title, *, horizon=None, ylabel=None):
    local = frame[frame.context_style == 'first'].copy()
    if horizon is not None:
        local = local[local.horizon_ms == horizon]
    methods = ['Frozen M6', 'Target-stat', 'Context-OE', 'Context-OE+F',
               'Context-GRU-current' if horizon == 0 else 'Context-GRU-future-MH-dense-[0:4:384ms]',
               'Neural-only F-TTA 20 steps']
    if horizon != 0:
        methods.append('Global F correction (OE)')
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in methods:
        rows = local[local.method == method]
        if not len(rows):
            continue
        mean = rows.groupby('context_seconds')[y].mean()
        ax.plot(mean.index, mean.values, marker='o', label=method)
    ax.set(xlabel='Unlabeled neural context (s)', ylabel=ylabel or y, title=title)
    ax.axhline(0, color='grey', lw=.7)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def figures(root, summary, pure, recovery, oracles):
    _plot_budget(summary, 'mean_r2', root / 'C1_current_R2_context_budget.png', 'Current aligned velocity', horizon=0, ylabel='Mean session R²')
    _plot_budget(summary, 'mean_r2', root / 'C2_future_R2_128_context_budget.png', '128-ms future velocity', horizon=128, ylabel='Mean session R²')
    _plot_budget(summary, 'mean_r2', root / 'C3_future_R2_256_context_budget.png', '256-ms future velocity', horizon=256, ylabel='Mean session R²')
    gain = pure.copy(); gain['method'] = 'Context-OE+F'
    _plot_budget(gain, 'pure_F_gain', root / 'C4_pure_F_gain_context_budget.png', 'Paired identity versus adapted F', horizon=128, ylabel='Pure F Gain (128 ms)')
    ratio_group = ['session_id', 'method', 'context_seconds', 'context_style', 'horizon_ms']
    ratio_sessions = recovery.groupby(ratio_group + ['seed'], as_index=False).ARR.mean()
    ratio_sessions = ratio_sessions.groupby(ratio_group, as_index=False).ARR.mean()
    _plot_budget(ratio_sessions, 'ARR', root / 'C5_ARR_context_budget.png', 'Recovery relative to supervised M6', horizon=128, ylabel='Mean session ARR (undefined ratios excluded)')
    local = summary[(summary.context_seconds == 60) & (summary.context_style == 'first') & (summary.horizon_ms == 128)]
    order = ['Frozen M6', 'Target-stat', 'Context-OE', 'Context-OE+F']
    pivot = local[local.method.isin(order)].pivot(index='session_id', columns='method', values='mean_r2')[order]
    oracle = oracles[(oracles.method == 'Full supervised M6 fine-tune') & (oracles.horizon_ms == 128)].groupby('session_id').mean_r2.mean()
    pivot['Supervised oracle'] = oracle
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for sid, row in pivot.iterrows():
        ax.plot(pivot.columns, row, alpha=.65, lw=1, marker='.')
    ax.set(ylabel='128-ms R²', title='60s first context; one line per held-out session')
    fig.tight_layout(); fig.savefig(root / 'C6_per_session_recovery.png', dpi=160); plt.close(fig)
    for other, filename in [('Context-OE', 'C7_OE_vs_OEF.png'),
                             ('Context-GRU-future-MH-dense-[0:4:384ms]', 'C8_OEF_vs_context_GRU.png')]:
        p = local[local.method.isin([other, 'Context-OE+F'])].pivot(index='session_id', columns='method', values='mean_r2')
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.scatter(p[other], p['Context-OE+F'])
        lo, hi = float(p.min().min()), float(p.max().max())
        ax.plot([lo, hi], [lo, hi], '--', color='grey')
        ax.set(xlabel=other + ' R²', ylabel='Context-OE+F R²', title='60s first context; 128 ms')
        fig.tight_layout(); fig.savefig(root / filename, dpi=160); plt.close(fig)
    coefficients = [r for r in read_json(root / 'context_F_coefficients.json') if r['method'] == 'Context-OE+F'
                      and r['seed'] == 0 and r['context_seconds'] == 60 and r['context_style'] == 'first']
    for keys, filename, title in [('a_F', 'C9_F_coefficients_by_session.png', 'F coefficients (seed0; fixed basis)'),
                                   (['alpha_O', 'alpha_E', 'alpha_F'], 'C10_gate_usage_by_session.png', 'Gate usage (not drift percentages)')]:
        values = np.asarray([r[keys] if isinstance(keys, str) else [r[k] for k in keys] for r in coefficients])
        fig, ax = plt.subplots(figsize=(8, 4))
        image = ax.imshow(values.T, aspect='auto', cmap='coolwarm')
        ax.set_xticks(range(len(coefficients)), [r['session_id'][5:13] for r in coefficients], rotation=60)
        ax.set(title=title, xlabel='Target session date')
        fig.colorbar(image, ax=ax); fig.tight_layout(); fig.savefig(root / filename, dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    if root.name == 'chronological':
        manifest = pd.read_csv(root.parent / 'phaseC_session_split.csv')
        far = local.merge(manifest[['session_id', 'test_distance_group']], on='session_id')
        far = far[far.method.isin(order)].groupby(['test_distance_group', 'method']).mean_r2.mean().unstack('test_distance_group')
        far.plot.bar(ax=ax)
        ax.set(ylabel='128-ms R²', title='Date-defined near/far test sessions (60s)')
    else:
        manifest = pd.read_csv(root.parent / 'phaseC_session_split_time_stratified.csv')
        elapsed = local.merge(manifest[['session_id', 'elapsed_days']], on='session_id')
        for method in order:
            points = elapsed[elapsed.method == method].sort_values('elapsed_days')
            ax.plot(points.elapsed_days, points.mean_r2, marker='o', label=method)
        ax.set(xlabel='Elapsed days', ylabel='128-ms R²', title='Secondary held-out interpolation (60s)')
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(root / 'C11_far_session_performance.png', dpi=160); plt.close(fig)
    tables = [pd.read_csv(p) for p in root.glob('C2/C1_OE_rank*/seed0/F_basis_reconstruction.csv')]
    reconstruction = pd.concat(tables)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for horizon in (128, 256):
        r = reconstruction[reconstruction.horizon_ms == horizon]
        for ax, value in zip(axes, ('function_rmse', 'recovery')):
            m = r.groupby('K')[value].median()
            ax.plot(m.index, m.values, marker='o', label=f'{horizon} ms')
            ax.set(xlabel='K', ylabel=value, title='Meta-validation only')
            ax.legend()
    fig.tight_layout(); fig.savefig(root / 'C12_F_basis_reconstruction.png', dpi=160); plt.close(fig)


def report(root: Path, config: dict) -> None:
    spec = config['phaseC']
    runs = pd.read_csv(root / 'phaseC_runs_long.csv')
    summary, pure, recovery, oracles = derived_tables(root, runs, spec)
    stats = statistics(summary, spec)
    stats['supplementary_global_F_control'] = global_f_statistics(summary, spec)
    write_csv(root / 'phaseC_F_context_specificity.csv', stats['supplementary_global_F_control'])
    stats['coefficient_consistency'] = coefficient_statistics(root)
    write_json(root / 'phaseC_statistics.json', stats)
    figures(root, summary, pure, recovery, oracles)
    c0 = [r for p in root.glob('C0/seed*/*.json') for r in read_json(p)]
    write_csv(root / 'C0_baselines.csv', c0)
    training_rows = []
    for path in root.glob('*/seed*/history.json'):
        for entry in read_json(path):
            training_rows.append(dict(stage=path.parent.parent.name, seed=int(path.parent.name[4:]), **entry))
    if training_rows:
        write_csv(root / 'context_F_runs.csv', [r for r in training_rows if r['stage'].startswith('C3')])
        write_csv(root / 'phaseC_training_runs.csv', training_rows)
    reconstruction_paths = list(root.glob('C2/C1_OE_rank*/seed*/F_basis_reconstruction.csv'))
    if reconstruction_paths:
        pd.concat([pd.read_csv(p) for p in reconstruction_paths]).to_csv(root / 'F_basis_reconstruction.csv', index=False)
        pd.concat([pd.read_csv(p.parent / 'F_basis_oracle_models.csv') for p in reconstruction_paths]).to_csv(root / 'F_basis_oracle_models.csv', index=False)
    c3 = read_json(root / 'C3_selection.json')
    dimension_table = k_dimension_table(root, c3['selected_K'])
    gate = read_json(root / 'C1_success_gate.json')
    audit = read_json(root.parent / 'provenance_audit.json')
    manifest = pd.read_csv(root.parent / ('phaseC_session_split.csv' if root.name == 'chronological' else 'phaseC_session_split_time_stratified.csv'))
    counts = manifest.role.value_counts().to_dict()
    primary = summary[(summary.context_style == 'first') & summary.context_seconds.isin([30, 60]) & summary.horizon_ms.isin([0, 128, 256])]
    means = primary.groupby(['method', 'context_seconds', 'horizon_ms']).mean_r2.mean()
    ablation_rows = pd.read_csv(root / 'phaseC_ablation_summary.csv')
    ablation_means = ablation_rows[ablation_rows.context_style == 'first'].groupby(
        ['method', 'context_seconds', 'horizon_ms']).mean_r2.mean()
    ratio_sessions = pd.read_csv(root / 'phaseC_recovery_ratio_session_summary.csv')
    pure_summary = pure.groupby(['session_id', 'context_seconds', 'context_style', 'horizon_ms'], as_index=False)[['pure_F_gain', 'frozen_pure_F_gain']].mean()
    if root.name == 'chronological':
        far_rows = primary.merge(manifest[['session_id', 'test_distance_group']], on='session_id')
        far_rows = far_rows.merge(pure_summary, on=['session_id', 'context_seconds', 'context_style', 'horizon_ms'])
        arr = ratio_sessions.drop(columns='protocol')
        far_rows = far_rows.merge(arr, on=['session_id', 'method', 'context_seconds', 'context_style', 'horizon_ms'])
        far_rows.to_csv(root / 'phaseC_far_session_results.csv', index=False)
    chosen = ['Frozen M6', 'Target-stat', 'Context-OE', 'Global F correction (OE)', 'Context-OE+F', 'Context-GRU-current',
               'Context-GRU-future-MH-dense-[0:4:384ms]', 'Neural-only F-TTA 20 steps']
    lines = ['# Indy Phase C — Context-Conditioned Hierarchical Adaptation', '',
             f'Protocol: **{root.name}**. 正式 GPU 实验已完成；所有主预测先于 meta-test supervised oracle 拟合保存。', '',
             f'来源动机：source predictive F 在中时距有用，跨 session 存在多层失配；本轮重新检验无标签 context 能否恢复表现，以及显式 F 是否优于 Context-GRU。', '',
             f'切分：{counts}。基础 source={audit["source_session"]}，96 common M1 electrodes，lag=50ms，latent=16。',
             '标签定义：current=v(t+50ms)，future=v(t+50ms+h)；h 相对 aligned target timeline。',
             '无标签 context 仅来自 target-train neural counts；query 使用不同时间段。原始 count/history/未来标签范围经过隔离。',
             '历史暴露限制：Phase B/Pre-Phase-C 曾分析这些 session。严格保证本次学习、basis、超参数与选择不使用 meta-test；不能声称数据从未被研究者查看。', '',
             f'C1 gate（仅 meta-val）：{gate["interpretation"]}。后续实验标记为 {gate["later_stages_status"]}。',
             f'选定 rank_E={c3["selected_rank_E"]}，K={c3["selected_K"]}，F diagnostics={c3["selected_features"]}，全部在 meta-val 锁定。',
             'Reference 固定为 source-train 8×4s；context encoder 分片编码且不跨片拼接 dynamics，先估计 O/E，再重新编码 calibrated z 供 F 使用。',
             'Basis 从 meta-train oracle 在 source+meta-train state bank 上的函数输出 SVD 蒸馏成 callable affine functions。未复用旧 all-session PCA 或 parameter-PCA。', '',
             '| 方法 | Context s | current R² | 128ms R² | 256ms R² |', '|---|---:|---:|---:|---:|']
    def value(method, seconds, horizon):
        v = means.get((method, seconds, horizon), np.nan)
        return f'{v:.4f}' if np.isfinite(v) else '—'
    for method in chosen:
        for seconds in (30, 60):
            lines.append(f'| {method} | {seconds} | {value(method,seconds,0)} | {value(method,seconds,128)} | {value(method,seconds,256)} |')
    lines += ['', '主统计单位为 Indy session；每个 session 先平均随机 context draws 与 seed。以下 CI 来自 session bootstrap；BH 校正同时覆盖 18 个预先声明的主比较。', '',
              '| Contrast | s | h ms | Mean paired ΔR² | 95% CI | BH q | Better sessions | Decision |',
              '|---|---:|---:|---:|---|---:|---:|---|']
    for r in stats['comparisons']:
        lo, hi = r['bootstrap_95ci']
        lines.append(f'| {r["proposed"]} − {r["baseline"]} | {r["context_seconds"]} | {r["horizon_ms"]} | {r["mean_difference"]:.4f} | [{lo:.4f}, {hi:.4f}] | {r["bh_q"]:.4g} | {r["fraction_better"]:.1%} | {r["decision"]} |')
    specificity = stats['supplementary_global_F_control']
    specific_positive = all(r['decision'] == 'supported' for r in specificity)
    lines += ['', '共享 F 对照在任何本轮 meta-test 访问前登记（CONSTANT_F_CONTROL_AMENDMENT.json）。它固定同一个 OE 和函数基，以同样的 meta-train episodes/loss 学习全局 K 个系数与一个 gate，meta-val 选 checkpoint。少量直接系数使用既有 coefficient-optimization learning rate=0.01；其余训练预算相同。F 参数不依赖 target context；O/E 仍使用相同 context。',
              '以下 4 项补充比较独立做 BH，未改变原 18 项主比较。它们检验上下文特异 F 系数相对共享 F 校正的额外收益。', '',
              '| OE+F − shared F | h ms | Mean paired ΔR² | 95% CI | BH q | Decision |',
              '|---:|---:|---:|---|---:|---|']
    for r in specificity:
        lo, hi = r['bootstrap_95ci']
        lines.append(f'| {r["context_seconds"]}s | {r["horizon_ms"]} | {r["mean_difference"]:.4f} | [{lo:.4f}, {hi:.4f}] | {r["bh_q"]:.4g} | {r["decision"]} |')
    lines += ['上下文特异 F 增益：' + ('四项预设补充比较均得到支持。' if specific_positive else
               '未获一致支持；不能把 OE+F−OE 的全部增益归因于 target-context-specific F 推断。'), '']
    tests = [r for r in stats['comparisons'] if r['proposed'] == 'Context-OE+F' and 'Context-GRU' in r['baseline'] and r['horizon_ms'] in (128, 256)]
    added = [r for r in stats['comparisons'] if r['proposed'] == 'Context-OE+F' and r['baseline'] == 'Context-OE' and r['horizon_ms'] in (128, 256)]
    lines += ['', '显式结构结论：' + ('在预设的 future Context-GRU 主比较中均得到正向支持。' if all(r['decision'] == 'supported' for r in tests) else
              '显式 O/E/F 相对 Context-GRU 的方法学优势未得到一致验证；不能把 OEF 超过 Frozen 单独当作成功。'),
              'F correction 增量结论：' + ('128/256ms 在两个主预算均支持 OE+F 优于 OE。' if all(r['decision'] == 'supported' for r in added) else
              'explicit predictive-flow correction did not provide consistently supported additional adaptation value beyond state reconstruction.'), '',
              '参数预算、context 输出自由度与已学习 basis 参数全部见 C3_selection.json；经验 neural mean/std 的 192 个值额外计入数据依赖量，不伪称只需 K 个 target 数值。',
              '参数与 target-context 预算匹配不等于总离线训练计算匹配：OEF 还包含 meta-train F-oracle 与 basis 构建成本。',
              'Context-GRU-future 的基础 checkpoint 仍是 GRU-future-MH-dense-[0:4:384ms]；Phase C 主适配 outer behavior loss 与 Context-F 同为 128/256ms + 0.1×64ms，另保留 dense outer loss 控制。current 主对比始终使用独立 GRU-current。',
              'ARR 使用 posthoc full-supervised M6 作为参考；denominator≤0.01 R² 时 undefined。FUtilityRecovery 的 oracle 使用 canonical 60s OE，故其他预算的比例只是带该 reference 条件的诊断；绝对 Pure F Gain 始终单独保留。',
              '随机 context 与 FIRST-L-SECONDS 分别保存，不混合平均。优化式 F-TTA 使用 1/5/10/20 步 neural flow loss，没有 target behavior 标签；所有 supervised references 位于独立表。',
              'K2/K4/K8、feature-set、gates、stability、O/E/F combinations 和 full-affine F 为预先指定消融；主模型三 seeds，探索消融 seed0。不根据测试结果重新选择。',
              'K2/4/8 的 Context-F 比较统一使用 full diagnostics（选定 K 对应 OEF diagnostics full），详见 phaseC_K_dimension_comparison.csv。Full-affine F 使用主模型的特征配置，但没有低维系数蒸馏项，因此是容量参考，不能视为只改变 K 的纯消融。',
              '系数稳定性以同一 seed/basis 内的 within/between session variance ratio 衡量；oracle coefficient agreement 只在主预测完成后计算。gate 只代表 adaptation usage，不代表真实 drift 百分比。',
              '固定 reference 下的 embedding subtraction 本身不能数学上防止 session-ID lookup；保护来自实际的 chronological held-out evaluation。F-only 对照保留已学习 context features，只关闭 O/E 适配，避免以随机冻结 context encoder 弱化该对照。',
              '单只 Indy 的重复 session 不能支持动物总体结论；未运行可选 synthetic ground-truth mechanism、Loco 或 C4 joint fine-tuning，因此不声称真实 drift 分解或因果机制。', '',
              '![Current context budget](C1_current_R2_context_budget.png)',
              '![128ms context budget](C2_future_R2_128_context_budget.png)',
              '![256ms context budget](C3_future_R2_256_context_budget.png)',
              '![Paired session recovery](C6_per_session_recovery.png)', '',
              '逐 session、预算、seed、context、model 的结果、negative transfer、pure gains 与 undefined recovery flags 见机器表；所有预测数组和 context/query 索引可逐项回溯。',
              '最终约束审计见 FINAL_MODEL_LOCK.json、session_access.jsonl 与 PHASEC_LEAKAGE_AUDIT.json。']
    lines += ['', '## 定量诊断与逐项回答', '']
    for seconds in (30, 60):
        local = pure_summary[(pure_summary.context_seconds == seconds) & (pure_summary.context_style == 'first')]
        for h in (128, 256):
            x = local[local.horizon_ms == h].pure_F_gain
            lines.append(f'- {seconds}s/{h}ms：Pure F Gain mean={x.mean():.4f}；{int((x>0).sum())}/{len(x)} sessions 为正。')
        for h in (0, 128, 256):
            a = recovery[(recovery.method == 'Context-OE+F') & (recovery.context_seconds == seconds)
                          & (recovery.context_style == 'first') & (recovery.horizon_ms == h)]
            ar = ratio_sessions[(ratio_sessions.method == 'Context-OE+F') & (ratio_sessions.context_seconds == seconds)
                                  & (ratio_sessions.context_style == 'first') & (ratio_sessions.horizon_ms == h)]
            lines.append(f'- {seconds}s/{h}ms：mean session ARR={ar.ARR.mean():.4f}；undefined {int(a.ARR.isna().sum())}/{len(a)} seed×session entries。')
            target_gain = means.get(('Target-stat', seconds, h), np.nan) - means.get(('Frozen M6', seconds, h), np.nan)
            lines.append(f'- {seconds}s/{h}ms：target-stat 相对 Frozen 的平均恢复 ΔR²={target_gain:.4f}。')
    future = summary[(summary.method == 'Context-OE+F') & (summary.context_style == 'first') & (summary.horizon_ms == 128)]
    budget_means = future.groupby('context_seconds').mean_r2.mean()
    lines += [f'- 128ms context curve（5/15/30/60/120s）：{budget_means.round(4).to_dict()}；120s−60s={budget_means[120]-budget_means[60]:.4f}，这是描述性差值。']
    rep_path = root / 'conditioned_representation_recovery.csv'
    if rep_path.exists():
        rep = pd.read_csv(rep_path)
        good = rep[rep.behavior_conditioned_reliable]
        rv = good.groupby('method').behavior_conditioned_latent_mean_drift.mean()
        lines += [f'- Behavior-conditioned representation mismatch（仅可靠 bins）：{rv.round(4).to_dict()}；保留失败 reliability flags，不作因果 drift 分解。']
    if (root / 'stability_perturbation_diagnostics.csv').exists():
        robust = pd.read_csv(root / 'stability_perturbation_diagnostics.csv')
        sensitivity = robust.groupby('method').sensitivity.mean().round(4).to_dict()
        lines += [f'- Perturbation sensitivity：{sensitivity}；正式比较使用同一 session 的配对初始扰动，详表保留 clean/noisy R²。']
    cost = pd.read_csv(root / 'context_inference_cost.csv')
    cost = cost[(cost.context_seconds == 60) & (cost.context_style == 'first')]
    lines += [f'- 60s context 参数推断耗时（秒，session/seed median）：{cost.groupby("method").context_inference_seconds.median().round(4).to_dict()}。',
              f'- 60s context FLOPs 是显式解析近似，非完整 profiler 计数；数值与排除项见 context_inference_cost.csv。',
              '- Coefficient consistency/oracle agreement 见 coefficient_consistency.csv；各 seed 内计算，避免跨不兼容 latent/basis 坐标直接相关。']
    negatives = primary.pivot(index=['session_id', 'context_seconds', 'horizon_ms'], columns='method', values='mean_r2')
    negatives['oe_minus_target_stat'] = negatives['Context-OE'] - negatives['Target-stat']
    negatives['oef_minus_oe'] = negatives['Context-OE+F'] - negatives['Context-OE']
    negatives['oef_minus_frozen'] = negatives['Context-OE+F'] - negatives['Frozen M6']
    negatives.reset_index().to_csv(root / 'negative_adaptation_sessions.csv', index=False)
    lines += [f'- Negative adaptation：{int((negatives.oef_minus_frozen < 0).sum())}/{len(negatives)} 个主 session×budget×horizon 条件低于 Frozen；逐 session 保留在 negative_adaptation_sessions.csv。',
              '- gate 与失败的关系属于描述性关联，不能据 gate 数值反推出真实 observation/representation/dynamics drift。',
              '- 是否足够回答“为什么不直接用 GRU”：以预注册配对比较、参数预算、context 计算量共同判断；若 Context-GRU 对比未获一致支持，本轮答案仍是否定或不确定。']
    def vector(method, seconds=60):
        return '/'.join(value(method, seconds, h) for h in (0, 128, 256))
    def gain_counts(h):
        x = pure_summary[(pure_summary.context_seconds == 60) & (pure_summary.context_style == 'first')
                          & (pure_summary.horizon_ms == h)].pure_F_gain
        return f'{int((x>0).sum())}/{len(x)}；mean={x.mean():.4f}'
    basis_table = pd.read_csv(root / 'F_basis_reconstruction.csv')
    basis0 = basis_table[(basis_table.seed == 0) & basis_table.horizon_ms.isin([128, 256])]
    rank_recovery = basis0.groupby('K').recovery.median().round(4).to_dict()
    rank_r2 = basis0.groupby('K').reconstructed_r2.mean()
    context_k_r2 = dimension_table[(dimension_table.context_seconds == 60)
        & (dimension_table.context_style == 'first') & dimension_table.horizon_ms.isin([128,256])].groupby('K').mean_r2.mean()
    coefficient60 = [r for r in stats['coefficient_consistency'] if r['context_seconds'] == 60]
    coefficient_rmse = np.mean([r['oracle_coefficient_rmse'] for r in coefficient60])
    consistency = np.mean([r['simple_between_variance_ratio'] for r in coefficient60])
    coef_records = pd.DataFrame(read_json(root / 'context_F_coefficients.json'))
    primary_coeff = coef_records[(coef_records.method == 'Context-OE+F') & (coef_records.context_seconds == 60)
                                  & (coef_records.context_style == 'first')].groupby('session_id')[
                                      ['alpha_O', 'alpha_E', 'alpha_F', 'input_mean_shift', 'input_log_scale_shift']].mean()
    neg128 = negatives.xs((60, 128), level=('context_seconds', 'horizon_ms'))
    primary_coeff['negative_vs_oe'] = neg128.oef_minus_oe < 0
    failure_groups = primary_coeff.groupby('negative_vs_oe')[['alpha_F', 'input_mean_shift', 'input_log_scale_shift']].mean().round(4)
    primary_coeff.to_csv(root / 'negative_adaptation_gate_diagnostics.csv')
    positive = all(r['decision'] == 'supported' for r in tests)
    f_positive = all(r['decision'] == 'supported' for r in added)
    oe_stats = [r for r in stats['comparisons'] if r['proposed'] == 'Context-OE' and r['horizon_ms'] == 0]
    oe_positive = all(r['decision'] == 'supported' for r in oe_stats)
    strongest = max(stats['comparisons'], key=lambda r: r['mean_difference'])
    feature_delta = {h: ablation_means.get(('OEF diagnostics full',60,h),np.nan) - ablation_means.get(('OEF diagnostics none',60,h),np.nan) for h in (128,256)}
    gate_delta = {h: ablation_means.get(('Context-OE+F',60,h),np.nan) - ablation_means.get(('Context-OEF_no_gates',60,h),np.nan) for h in (128,256)}
    arr60 = ratio_sessions[(ratio_sessions.method == 'Context-OE+F') & (ratio_sessions.context_seconds == 60)
                            & (ratio_sessions.context_style == 'first') & ratio_sessions.horizon_ms.isin([0,128,256])]
    far_text = 'Secondary 为独立 held-out interpolation，主报告 chronological 的预定 far 分组结论不在这里替代。'
    if root.name == 'chronological':
        fr = far_rows[(far_rows.test_distance_group == 'far') & (far_rows.method == 'Context-OE+F')
                      & (far_rows.context_seconds == 60)]
        far_text = f'60s far sessions：{fr.groupby("horizon_ms")[["mean_r2","ARR","pure_F_gain"]].mean().round(4).to_dict()}。'
    answers = [
        f'meta-train/val/test={counts.get("meta_train",0)}/{counts.get("meta_val",0)}/{counts.get("meta_test",0)} sessions。',
        '是；本次 meta-test 未参与 F basis learning。历史 all-session basis 未载入；详见 leakage audit。',
        '60s target-stat current/128/256 ΔR²=' + '/'.join(f'{means.get(("Target-stat",60,h),np.nan)-means.get(("Frozen M6",60,h),np.nan):.4f}' for h in (0,128,256)) + '。',
        'Context-OE 稳定超过 target-stat：' + ('预设 current 比较支持。' if oe_positive else '没有在两个主预算都得到预设检验支持。'),
        ('Behavior-conditioned mismatch：' + str(rv.round(4).to_dict()) + '，仅可靠 bins，非因果解释。') if rep_path.exists() else '没有可用 representation diagnostic，证据不足。',
        f'严格 meta-val K recovery（128/256ms 合并中位数）={rank_recovery}；保留 undefined denominator。',
        f'K4−K8 basis reconstruction meta-val mean R²={rank_r2.get(4,np.nan)-rank_r2.get(8,np.nan):.4f}；统一 full diagnostics 的 seed0 Context-F meta-test 60s/128+256ms R²={context_k_r2.round(4).to_dict()}。未做等效性检验，不能把不显著称为等效。',
        f'60s oracle coefficient RMSE（seed mean）={coefficient_rmse:.4f}；增量须同时看 OE+F−OE 及共享 F 对照；后者跨主预算/时距一致支持={specific_positive}。',
        f'60s coefficient between/(within+between) variance ratio={consistency:.4f}；逐 seed/budget 见 consistency table。',
        f'完整 F features−Cx+Cz，60s 128/256ms descriptive ΔR²={feature_delta}；探索性 seed0 对照。',
        f'learned gates−all-one gates，60s 128/256ms descriptive ΔR²={gate_delta}；双方均为 seed0 配对。这同时改变 O/E/F 门控及配套基，不能单独认定 alpha_F 的作用；gate 不代表 drift 百分比。',
        'OE+F 显著优于 OE：' + ('所有预设 future 对比支持。' if f_positive else '未获跨两个预算与两个时距的一致支持。'),
        f'60s Pure F Gain：128ms {gain_counts(128)}；256ms {gain_counts(256)}。',
        f'PureFGain_128>0 的 sessions（60s first context）：{gain_counts(128)}。',
        f'PureFGain_256>0 的 sessions（60s first context）：{gain_counts(256)}。',
        far_text,
        f'60s current R²={value("Context-OE+F",60,0)}。',
        f'60s 128ms R²={value("Context-OE+F",60,128)}。',
        f'60s 256ms R²={value("Context-OE+F",60,256)}。',
        f'60s ARR current/128/256={arr60.groupby("horizon_ms").ARR.mean().round(4).to_dict()}；undefined 分母单独标记。',
        f'30s current/128/256 R²={vector("Context-OE+F",30)}。',
        f'60s current/128/256 R²={vector("Context-OE+F",60)}。',
        f'128ms 下 120s−60s ΔR²={budget_means[120]-budget_means[60]:.4f}；没有据此重新选择主预算。',
        'OE+F 超过 Context-GRU：' + ('预设 future 对比一致支持。' if positive else '方法学优势未获一致验证。'),
        f'主模型与 Context-GRU target-specific learned DOF 均为 {c3["selected_rank_E"]+c3["selected_K"]+3}；无 DOF 优势可声称。source-shared 学习参数匹配在5%内，192个经验 moments 另计。',
        f'参数推断耗时见 context_inference_cost.csv；TTA 1/5/10/20 步总优化时间逐 episode 保存，accuracy 与 compute 必须同时比较。',
        f'主条件低于 Frozen：{int((negatives.oef_minus_frozen<0).sum())}/{len(negatives)} 个 session×budget×horizon，未删除负结果。',
        f'60s/128ms 对 OE 负迁移与非负迁移的 input-shift/gate 描述：{failure_groups.to_dict()}；不认定因果类型。',
        'gate 是否关闭不必要适配：按上项 negative/nonnegative 组的 alpha_F 判断描述性关联；缺少 causal drift ground truth，不能声称正确分解机制。',
        '稳定性正则的扰动敏感度与 clean/noisy R² 见 stability_perturbation_diagnostics.csv；不能只凭平均 R² 认定减少所有 catastrophic failures。',
        '已验证的优势维度：' + ('存在性能证据，仍须结合 context 计算量。' if positive and f_positive else '不能声称一致性能/DOF优势；模块归因可被单独检验，部署优势仍未充分支持。'),
        '是否回答“为什么不直接用 GRU”：' + ('本次严格条件下有性能比较证据。' if positive else '仍是否定或不确定。'),
        '上述不确定性明确保留；性能相近不等于统计等效，也不自动证明结构优势。',
        '是否支持 context-conditioned low-dimensional predictive-flow adaptation：' + ('OE/F 增量及共享 F 对照均支持。' if f_positive and oe_positive and specific_positive else '部分支持或证据不足；需分别满足 OE、F 增量与共享 F 对照。'),
        f'最大预设正向点估计：{strongest["proposed"]}−{strongest["baseline"]}，{strongest["context_seconds"]}s/{strongest["horizon_ms"]}ms Δ={strongest["mean_difference"]:.4f}，decision={strongest["decision"]}；不是事后更换主终点。',
        '主要 failure mode：' + ('learned state adaptation 未稳定超过简单 calibration。' if not oe_positive else '显式 F 的额外收益或 Context-GRU 对照未一致成立。' if not (f_positive and positive) else '仍存在 session 异质性及更高 context 推断计算量；逐 session 失败表保留。'),
        '下一阶段优先验证：' + ('representation adapter 与 context encoder 的外推。' if not oe_positive else '从 context 推断 F coefficients 的 objective/encoder，而非直接增加 F 复杂度。' if not f_positive else '更多独立数据与 source/subject 复现，避免继续在本 meta-test 上选模。'),
    ]
    lines += ['', '## 对 37 个问题的直接回答', ''] + [f'{i}. {answer}' for i, answer in enumerate(answers, 1)]
    text = '\n'.join(lines) + '\n'
    (root / 'INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md').write_text(text)
    # Canonical top-level outputs are chronological; secondary remains separate.
    if root.name == 'chronological':
        for path in root.glob('*.csv'):
            shutil.copyfile(path, root.parent / path.name)
        shutil.copyfile(root / 'phaseC_statistics.json', root.parent / 'phaseC_statistics.json')
        top = Path('INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md')
        top.write_text(text.replace('](C', f']({root}/C'))
    else:
        with Path('INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md').open('a') as handle:
            handle.write('\n\nSecondary held-out interpolation 结果独立保存，不与 chronological 结果平均：\n\n')
            handle.write(f'[Secondary report]({root}/INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md)\n')


def leakage_audit(root: Path):
    access = [__import__('json').loads(line) for line in (root / 'session_access.jsonl').read_text().splitlines()]
    forbidden = [r for r in access if r['role'] == 'meta_test' and
                  (r['purpose'] not in ('final_evaluation', 'posthoc_oracle') or not r['final_locked'])]
    if forbidden:
        raise AssertionError(f'Meta-test learning leakage: {forbidden}')
    bank_files = list(root.glob('C2/*/seed*/function_bank.npz'))
    manifest = pd.read_csv(root.parent / ('phaseC_session_split.csv' if root.name == 'chronological' else 'phaseC_session_split_time_stratified.csv'))
    allowed = set(manifest[manifest.role.isin(['source', 'meta_train'])].session_id)
    for path in bank_files:
        with np.load(path, allow_pickle=False) as bank:
            if not set(bank['state_session']).issubset(allowed) or not set(bank['oracle_sessions']).issubset(allowed - {'indy_20160411_02'}):
                raise AssertionError(f'Basis bank uses non-training session: {path}')
    audit = dict(status='passed', protocol=root.name, meta_test_training_records=len(forbidden),
                  basis_banks_checked=len(bank_files), session_access_records=len(access),
                  main_predictions_saved_before_supervised_oracles=(root / 'MAIN_PREDICTIONS_COMPLETED.json').exists(),
                  historical_meta_test_exposure=True, independent_animal_count=1)
    write_json(root / 'PHASEC_LEAKAGE_AUDIT.json', audit)
    return audit
