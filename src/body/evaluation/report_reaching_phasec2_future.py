"""Audited development future statistics and required static scientific figures."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats
from src.body.evaluation.reaching_phasec2_future_statistics import future_families
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def interval(values: np.ndarray) -> tuple[float, float, float]:
    rng = np.random.default_rng(20260912)
    values = np.asarray(values, float)
    draws = rng.choice(values, (5000, len(values)), replace=True).mean(1)
    low, high = np.quantile(draws, [.025, .975])
    return float(values.mean()), float(low), float(high)


def run() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    audit = read_json(root / 'FUTURE_INDEPENDENT_VERIFICATION.json')
    assert audit['status'] == 'passed'
    verify_hashes(audit['artifact_hashes']); verify_hashes(audit['checkpoint_hashes'])
    future = pd.read_csv(root / 'phaseC2_future_runs.csv')
    frozen = pd.read_csv(root / 'frozen_future_runs.csv')
    raw = pd.concat((future, frozen), ignore_index=True)
    families = future_families(raw, expected_sessions=11)
    write_json(root / 'FUTURE_STATISTICS.json', families)
    dimensions = ('track', 'method', 'context_seconds', 'context_style', 'horizon_ms')
    sessions = session_means(raw, dimensions=dimensions)
    assert sessions.seed_count.eq(3).all()
    write_csv(root / 'phaseC2_future_session_summary.csv', sessions.to_dict('records'))
    summary = []
    for identity, group in sessions.groupby(list(dimensions)):
        mean, low, high = interval(group.mean_r2.to_numpy())
        summary.append(dict(zip(dimensions, identity), mean_r2=mean, ci_low=low, ci_high=high,
            session_count=len(group), positive_session_fraction=float(group.mean_r2.gt(0).mean())))
    means = pd.DataFrame(summary)
    write_csv(root / 'phaseC2_future_method_summary.csv', summary)
    current = pd.read_csv(root / 'm3_m6_e1_control.csv')
    selection = read_json(root / 'AER_SELECTION.json')
    aer = pd.read_csv(root / 'aer_finalists.csv')
    aer = aer[aer.method.isin([a['id'] for a in selection['selected_arms'].values()])]
    current = pd.concat((current, aer), ignore_index=True)
    current['track'] = 'current'
    current_sessions = session_means(current, dimensions=dimensions)
    ladder = []
    for (method, seconds), group in current_sessions[current_sessions.context_style.eq('first')].groupby(['method', 'context_seconds']):
        mean, low, high = interval(group.mean_r2.to_numpy())
        ladder.append(dict(method=method, context_seconds=seconds, horizon_ms=0, track='current', mean_r2=mean,
            ci_low=low, ci_high=high, interpretation='current source-and-encoder attribution; separate horizon'))
    for row in summary:
        if row['track'] == 'main' and row['context_style'] == 'first' and row['horizon_ms'] in (128, 256) and row['method'] in (
                'm6_aer_identity', 'm6_aer_F0', 'm6_aer_sharedF', 'm6_aer_contextF'):
            ladder.append(dict(row, interpretation='within-horizon future path attribution; do not sum across horizons'))
    write_csv(root / 'phaseC2_attribution_ladder.csv', ladder)
    write_csv(root / 'phaseC2_future_structural_comparison.csv', families['future_structure'])
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    figures = []

    def curve(ax, method, seconds, label, *, track='main'):
        local = means[means.method.eq(method) & means.context_seconds.eq(seconds) & means.track.eq(track) &
                      means.context_style.eq('first')].sort_values('horizon_ms')
        assert len(local) == 6
        ax.plot(local.horizon_ms, local.mean_r2, marker='o', ms=4, label=label)
        ax.fill_between(local.horizon_ms.to_numpy(), local.ci_low.to_numpy(), local.ci_high.to_numpy(), alpha=.12)
        ax.axhline(0, color='.6', lw=.7)
        ax.set(xlabel='Prediction horizon (ms)', ylabel='Session mean R²', title=f'{seconds}s first context')

    for name, methods in (
        ('F2_identity_vs_F0_vs_ContextF', [('m6_aer_identity', 'Identity'), ('m6_aer_F0', 'Frozen F0'), ('m6_aer_contextF', 'Context-F')]),
        ('F4_explicitF_vs_latent_direct_future', [('m6_aer_contextF', 'M6+AER+Context-F'), ('ldf_aer_fixed', 'LDF+AER fixed heads'),
             ('ldf_aer_sharedHead', 'LDF+AER+SharedHead'), ('ldf_aer_contextHead', 'LDF+AER+ContextHead')])):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for ax, seconds in zip(axes, (30, 60)):
            for method, label in methods:
                curve(ax, method, seconds, label)
            ax.legend(fontsize=8)
        fig.suptitle('Indy development; 11 sessions; three seeds averaged; session bootstrap 95% CI')
        fig.tight_layout()
        path = root / (name+'.png'); fig.savefig(path, dpi=180); plt.close(fig); figures.append(path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, seconds in zip(axes, (30, 60)):
        for baseline, label in (('m6_aer_F0', 'Context-F − frozen F0'), ('m6_aer_sharedF', 'Context-F − Shared-F')):
            rows = []
            for horizon in (64, 128, 192, 256, 384):
                local = sessions[sessions.track.eq('main') & sessions.context_seconds.eq(seconds) &
                    sessions.context_style.eq('first') & sessions.horizon_ms.eq(horizon)]
                value = paired_stats(local[local.method.eq('m6_aer_contextF')], local[local.method.eq(baseline)], samples=5000, seed=20260912)
                rows.append((horizon, value['mean_delta'], value['ci_low'], value['ci_high']))
            a = np.asarray(rows)
            ax.errorbar(a[:, 0], a[:, 1], yerr=np.vstack((a[:, 1]-a[:, 2], a[:, 3]-a[:, 1])), marker='o', label=label, capsize=3)
        ax.axhline(0, color='.5', lw=.8); ax.legend(fontsize=8)
        ax.set(title=f'{seconds}s first context', xlabel='Prediction horizon (ms)', ylabel='Paired session ΔR²')
    fig.suptitle('F3: Paired gains; inference families use128/256ms; other horizons descriptive')
    fig.tight_layout(); path = root / 'F3_ContextF_vs_SharedF.png'; fig.savefig(path, dpi=180); plt.close(fig); figures.append(path)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    table = pd.DataFrame(ladder)
    current_order = ['m3_frozen', 'm3_E1_r8_d6_o1', selection['selected_arms']['m3']['id'],
                     'm6_frozen', 'm6_E1_r8_d6_o1', selection['selected_arms']['m6']['id']]
    for ax, horizon, order in zip(axes, (0, 128, 256), (current_order,
            ['m6_aer_identity', 'm6_aer_F0', 'm6_aer_sharedF', 'm6_aer_contextF'],
            ['m6_aer_identity', 'm6_aer_F0', 'm6_aer_sharedF', 'm6_aer_contextF'])):
        local = table[table.context_seconds.eq(60) & table.horizon_ms.eq(horizon)].set_index('method').loc[order]
        y = np.arange(len(local))
        ax.errorbar(local.mean_r2, y, xerr=np.vstack((local.mean_r2-local.ci_low, local.ci_high-local.mean_r2)), fmt='o', capsize=3)
        ax.set_yticks(y, [name.replace('m6_aer_', '').replace('_r8_d6_o1', '') for name in order], fontsize=8)
        ax.invert_yaxis(); ax.set(title=f'{horizon}ms (separate outcome)', xlabel='Session mean R²')
    fig.suptitle('F1: Attribution ladder at60s; gains from different horizons are not additive')
    fig.tight_layout(); path = root / 'F1_attribution_ladder.png'; fig.savefig(path, dpi=180); plt.close(fig); figures.append(path)
    artifacts = figures+[root/name for name in ('FUTURE_STATISTICS.json', 'phaseC2_future_session_summary.csv',
        'phaseC2_future_method_summary.csv', 'phaseC2_attribution_ladder.csv', 'phaseC2_future_structural_comparison.csv')]
    write_json(root / 'FUTURE_STATISTICS_AND_FIGURES_COMPLETED.json', dict(status='completed', at=timestamp(),
        artifact_hashes={str(path): digest(path) for path in artifacts}, visual_review_required=True,
        development_only=True, full_phaseC2_completed=False))


if __name__ == '__main__':
    run()
