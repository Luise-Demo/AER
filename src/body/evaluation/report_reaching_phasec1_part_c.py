"""Session-level flow comparisons and traceable figures; no model selection."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.body.data.reaching_phasec import read_json, write_json, digest
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats, add_bh, json_finite
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


LABELS = {'E_v2_identity': 'E-v2 + identity', 'E_v2_F0': 'E-v2 + F0',
    'E_v2_shared': 'E-v2 + Shared-F', 'E_v2_context': 'E-v2 + Context-F',
    'E_v2_gate': 'E-v2 + gated Context-F', 'gru_main_finite_11': 'GRU (11 outputs)',
    'gru_main_finite_matched': 'GRU (matched budget)', 'gru_cross_finite_11': 'GRU (11 outputs)',
    'gru_cross_finite_matched': 'GRU (matched budget)'}


def paired_comparisons(summary: pd.DataFrame, track: str, pairs: list[tuple[str, str]],
                       horizons: tuple[int, ...], *, samples: int, seed: int) -> list[dict]:
    records = []
    for seconds in (60, 30):
        for h in horizons:
            subset = summary[(summary.track == track) & (summary.context_seconds == seconds)
                & (summary.context_style == 'first') & (summary.horizon_ms == h)]
            for a, b in pairs:
                result = paired_stats(subset[subset.method == a], subset[subset.method == b], samples=samples, seed=seed)
                if result['n_sessions'] != 11:
                    raise RuntimeError('Primary flow comparisons must contain all 11 sessions')
                records.append(dict(track=track, method_a=a, method_b=b, context_seconds=seconds,
                                    horizon_ms=h, **result))
    add_bh(records)
    return records


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    values = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---']*len(columns)) + ' |']
    for row in frame[columns].itertuples(index=False, name=None):
        values.append('| '+' | '.join(f'{v:.4f}' if isinstance(v, (float, np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(values)


def plot_curves(summary: pd.DataFrame, track: str, methods: list[str], path: Path,
                *, pure: bool = False, bootstrap_seed: int = 20260909) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, constrained_layout=True)
    for ax, seconds in zip(axes, (30, 60)):
        subset = summary[(summary.track == track) & (summary.context_seconds == seconds)
                         & (summary.context_style == 'first')]
        for method in methods:
            x, means, low, high = [], [], [], []
            for h in (64, 128, 192, 256, 384):
                local = subset[(subset.method == method) & (subset.horizon_ms == h)]
                if pure:
                    reference = subset[(subset.method == 'E_v2_identity') & (subset.horizon_ms == h)]
                    paired = local.merge(reference, on=['fold_id', 'session_id'], suffixes=('_model', '_identity'))
                    values = (paired.mean_r2_model-paired.mean_r2_identity).to_numpy()
                else:
                    values = local.mean_r2.to_numpy()
                if len(values) != 11:
                    raise RuntimeError('Figure is missing session results')
                rng = np.random.default_rng(bootstrap_seed)
                bootstrap = values[rng.integers(len(values), size=(5000, len(values)))].mean(1)
                x.append(h); means.append(values.mean()); low.append(np.quantile(bootstrap, .025)); high.append(np.quantile(bootstrap, .975))
            line, = ax.plot(x, means, marker='o', label=LABELS.get(method, method))
            ax.fill_between(x, low, high, color=line.get_color(), alpha=.09)
        if track == 'cross':
            ax.axvspan(160, 400, color='grey', alpha=.07)
            ax.text(.98, .97, '192/256/384 ms held out\nfrom adaptation', transform=ax.transAxes,
                    ha='right', va='top', fontsize=9)
        ax.set(title=f'{seconds}-s first neural context', xlabel='Prediction offset (ms)', xticks=[64, 128, 192, 256, 384])
        ax.axhline(0, color='black', linewidth=.8); ax.grid(alpha=.15)
    axes[0].set_ylabel('Paired Pure F Gain (R²)' if pure else 'Session-average R²')
    axes[0].legend(fontsize=8, loc='lower left')
    figure.suptitle('Three seeds averaged within session; 11 development sessions; bootstrap 95% CI', fontsize=11)
    figure.savefig(path, dpi=170); plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs/reaching/phaseC1_encoder_adapter')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    complete = read_json(root / 'PART_C_ADAPTATION_COMPLETED.json')
    if complete['status'] != 'completed' or complete['fitted_models'] != 90:
        raise RuntimeError('Complete all 90 flow/GRU fits before Part C report')
    verify_hashes(complete['artifact_hashes'])
    raw = pd.read_csv(root / 'e_v2_context_F_runs.csv')
    summary = session_means(raw, dimensions=('track', 'method', 'context_seconds', 'context_style', 'horizon_ms'))
    if set(summary.seed_count) != {3}:
        raise RuntimeError('Three seeds required in every primary cell')
    summary.to_csv(root / 'part_c_session_summary.csv', index=False)
    options = dict(samples=5000, seed=20260909)
    primary = paired_comparisons(summary, 'main', [('E_v2_context', method) for method in
        ('E_v2_F0', 'E_v2_shared', 'gru_main_finite_11', 'gru_main_finite_matched')], (128, 256), **options)
    pure = paired_comparisons(summary, 'main', [(method, 'E_v2_identity') for method in
        ('E_v2_F0', 'E_v2_context')], (128, 256), **options)
    gate = paired_comparisons(summary, 'main', [('E_v2_gate', 'E_v2_context')], (128, 256), **options)
    cross = paired_comparisons(summary, 'cross', [('E_v2_context', method) for method in
        ('E_v2_F0', 'E_v2_shared', 'gru_cross_finite_11', 'gru_cross_finite_matched')], (192, 256, 384), **options)
    stats = dict(at=timestamp(), primary=primary, pure_F=pure, gate_secondary=gate, cross_horizon=cross,
        statistics_scope='development_selected_conditional_not_independent_confirmation',
        BH_families='main_primary_16; pure_F_8; gate_secondary_4; cross_24')
    write_json(root / 'PART_C_STATISTICS.json', json_finite(stats))
    figures = [root / name for name in ('F1_Ev2_future_gain.png', 'F2_Ev2_pure_F_gain.png', 'F3_cross_horizon_generalization.png')]
    plot_curves(summary, 'main', ['E_v2_F0', 'E_v2_shared', 'E_v2_context', 'gru_main_finite_11', 'gru_main_finite_matched'], figures[0])
    plot_curves(summary, 'main', ['E_v2_F0', 'E_v2_shared', 'E_v2_context'], figures[1], pure=True)
    plot_curves(summary, 'cross', ['E_v2_F0', 'E_v2_context', 'gru_cross_finite_11', 'gru_cross_finite_matched'], figures[2])
    means = summary[(summary.context_style == 'first') & summary.horizon_ms.isin([0, 128, 256])].groupby(
        ['track', 'method', 'context_seconds', 'horizon_ms'], as_index=False).mean_r2.mean()
    reconstruction = pd.read_csv(root / 'e_v2_F_basis_reconstruction.csv')
    reconstruction_summary = reconstruction.groupby(['track', 'K'], as_index=False).agg(
        reconstructed_r2=('reconstructed_r2', 'mean'), recovery=('recovery', 'mean'),
        recovery_valid_cells=('recovery', 'count'), reconstruction_cells=('recovery', 'size'),
        held_function_rmse=('held_validation_function_rmse', 'mean'), function_variance_retained=('function_variance_retained', 'mean'))
    selected = {track: read_json(root / f'F_BASIS_{track.upper()}_SELECTION.json')['selected_K'] for track in ('main', 'cross')}
    report = '# Sequential F reintegration — Part C\n\n'
    report += f'Current-only E1 is fixed throughout. New validation-selected K: main={selected["main"]}, cross={selected["cross"]}. '
    report += 'The cross track uses only 64/128-ms adaptation supervision, teacher states, basis selection and context diagnostics. '
    report += 'Its source backbone had future pretraining exposure. All comparisons are development evidence.\n\n'
    report += '## Prediction and explicit F contribution\n\n'+markdown_table(means, list(means.columns))+'\n\n'
    columns = ['method_a', 'method_b', 'context_seconds', 'horizon_ms', 'mean_delta', 'ci_low', 'ci_high', 'median_delta', 'bh_q', 'fraction_improved']
    for title, records in [('Main paired comparisons', primary), ('Pure F versus identical-state persistence', pure),
                           ('Gate control', gate), ('Adaptation-held-out horizons', cross)]:
        report += f'## {title}\n\n'+markdown_table(pd.DataFrame(records), columns)+'\n\n'
    report += '## New callable corrections\n\n'+markdown_table(reconstruction_summary, list(reconstruction_summary.columns))+'\n\n'
    report += 'K selection used seed-0 validation sessions only; the descriptive reconstruction table averages all seeds/horizons and is not the selection score. '
    report += 'Recovery ratios exclude oracle-minus-F0 denominators <=0.01. Retain per-fold singular spectra/rank90 and held-validation function errors.\n\n'
    report += '## Interpretation boundaries\n\nSession bootstrap and date-cluster sensitivity are conditional on development choices. '
    report += 'Current has no F path and is checked against the Part B predictions. Pure F Gain uses the identical E/context/z/D. '
    report += 'The matched-budget GRU counts all shared callable entries; offline supervised F teachers remain an additional construction cost. '
    report += 'Its behavior objective and episode schedule match, while explicit function matching is specific to the F model. '
    report += 'Neither temporal rollout structure alone nor teacher predictability demonstrates intrinsic dynamics or causal drift separation. '
    report += 'From-scratch joint E/F is prohibited; optional constrained refinement is not run.\n\n'
    for figure in figures:
        report += f'![{figure.stem}]({figure.name})\n\n'
    report += 'Old meta-test retrospective and reserved Loco evaluations are separate final-lock stages. This Part C report alone does not complete Phase C.1.\n'
    path = root / 'EXPLICIT_F_REINTEGRATION_REPORT.md'
    path.write_text(report)
    write_json(root / 'PART_C_REPORT_COMPLETED.json', dict(status='completed', at=timestamp(),
        artifact_hashes={str(p): digest(p) for p in [path, *figures, root / 'PART_C_STATISTICS.json', root / 'part_c_session_summary.csv']}))
    print(f'Part C report written: {path}', flush=True)


if __name__ == '__main__':
    main()
