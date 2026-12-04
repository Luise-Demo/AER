"""Read completed outputs for reporting; never loads or changes a trained model."""
import argparse
import datetime as dt
import hashlib
from src.body.utils import artifact_json as json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--protocol', default='chronological')
args = parser.parse_args()
base = Path('/home/liudemao/work project/outputs/reaching/phaseC')
root = base / args.protocol
read = lambda name: json.loads((root / name).read_text())
csv = lambda name: pd.read_csv(root / name)
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
completed = read('FINAL_EVALUATION_COMPLETED.json')
main = read('MAIN_PREDICTIONS_COMPLETED.json')
assert completed['status'] == 'completed'
assert digest(root / 'INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md') == completed['report_sha256']
assert digest(root / 'FINAL_MODEL_LOCK.json') == completed['model_lock_sha256'] == main['model_lock_sha256']
main_time = dt.datetime.fromisoformat(main['completed_at']).timestamp()
sessions = main['test_sessions']
groups = sorted((root / 'posthoc_oracles').glob('seed*/*/metrics.json'))
assert len(groups) == len(sessions) * 3
assert {(p.parent.name, int(p.parent.parent.name[4:])) for p in groups} == {(s, seed) for s in sessions for seed in range(3)}
posthoc_files = [p for p in (root / 'posthoc_oracles').rglob('*') if p.is_file()]
assert all(p.stat().st_mtime >= main_time for p in posthoc_files)
checkpoint_files = sorted((root / 'posthoc_oracles').glob('seed*/*/*/best_checkpoint.pt'))
assert len(checkpoint_files) == len(groups) * 4
checkpoint_hashes = {}
for path in checkpoint_files:
    metadata = json.loads((path.parent / 'completed.json').read_text())
    value = digest(path)
    assert value == metadata['checkpoint_sha256'], str(path)
    checkpoint_hashes[str(path.relative_to(root))] = value
oracles = csv('supervised_oracle_references.csv')
assert len(oracles) == len(groups) * 17
assert oracles.analysis_only.eq(True).all()
expected_h = {'Full supervised M6 fine-tune': {0, 64, 128, 256},
              'Supervised GRU-current fine-tune': {0},
              'Supervised GRU-future-MH fine-tune': {0, 64, 128, 256},
              'Target-stat + supervised decoder recalibration': {0, 64, 128, 256},
              'Target F oracle (canonical 60s OE)': {0, 64, 128, 256}}
for (sid, seed), frame in oracles.groupby(['session_id', 'seed']):
    assert set(frame.method) == set(expected_h)
    for name, hs in expected_h.items():
        assert set(frame[frame.method == name].horizon_ms) == hs
    assert frame.num_samples.nunique() == 1 and frame.num_samples.iloc[0] > 0
    assert np.isfinite(frame[['mean_r2', 'rmse_mm_s']].to_numpy()).all()
facts = {'protocol': args.protocol, 'posthoc_acceptance': {
    'status': 'passed', 'main_completed_at': main['completed_at'],
    'posthoc_groups': len(groups), 'metric_rows': len(oracles),
    'best_checkpoints': len(checkpoint_files), 'posthoc_files': len(posthoc_files),
    'earliest_posthoc_mtime': dt.datetime.fromtimestamp(min(p.stat().st_mtime for p in posthoc_files), dt.timezone.utc).isoformat(),
    'all_posthoc_file_mtimes_after_main_marker_timestamp': True,
    'all_rows_analysis_only': True, 'common_query_count_per_session_seed': True,
    'checkpoint_hashes': checkpoint_hashes,
    'limitation': 'Filesystem times corroborate the locked call order and completion guard; session access JSONL has no per-access timestamp.'}}

coeff = csv('context_F_coefficients.csv')
timing = coeff[(coeff.context_seconds == 60) & (coeff.context_style == 'first')].copy()
timing['total_context_adaptation_seconds'] = timing.context_inference_seconds + timing.tta_optimization_seconds
names = ['Context-OE', 'Context-OE+F', 'Context-GRU-current', 'Context-GRU-future-MH-dense-[0:4:384ms]'] + [f'Neural-only F-TTA {n} steps' for n in [1, 5, 10, 20]]
facts['timing_60s_first_medians'] = timing[timing.method.isin(names)].groupby('method')[['context_inference_seconds', 'tta_optimization_seconds', 'total_context_adaptation_seconds']].median().reset_index().to_dict('records')
cost = csv('context_inference_cost.csv')
facts['flops_60s_first'] = cost[(cost.context_seconds == 60) & (cost.context_style == 'first')].groupby('method').estimated_context_flops.median().to_dict()
neg = csv('negative_adaptation_sessions.csv')
gates = csv('negative_adaptation_gate_diagnostics.csv')
split_name = 'phaseC_session_split.csv' if args.protocol == 'chronological' else 'phaseC_session_split_time_stratified.csv'
split = pd.read_csv(base / split_name)
facts['split'] = split[['session_id', 'date', 'role', 'elapsed_days', 'test_distance_group']].fillna('').to_dict('records')
facts['negative_vs_frozen'] = neg[neg.oef_minus_frozen < 0][['session_id', 'context_seconds', 'horizon_ms', 'Frozen M6', 'Context-OE', 'Context-OE+F', 'oef_minus_frozen']].merge(split[['session_id', 'test_distance_group']], on='session_id').merge(gates, on='session_id').to_dict('records')
pure = csv('phaseC_pure_F_gain.csv')
pf = pure[(pure.context_style == 'first') & (pure.context_seconds == 60) & pure.horizon_ms.isin([128, 256])]
ps = pf.groupby(['session_id', 'horizon_ms']).pure_F_gain.mean().reset_index()
facts['nonpositive_pure_F_sessions_60s'] = ps[ps.pure_F_gain <= 0].to_dict('records')
facts['F_utility_recovery_60s'] = pf.groupby('horizon_ms').agg(mean_ratio=('FUtilityRecovery', 'mean'), undefined=('FUtilityRecovery', lambda x: int(x.isna().sum())), entries=('FUtilityRecovery', 'size')).reset_index().to_dict('records')
if args.protocol == 'chronological':
    far = csv('phaseC_far_session_results.csv')
    facts['near_far_60s'] = far[(far.context_seconds == 60) & far.method.isin(names[:4] + ['Target-stat', 'Frozen M6'])].groupby(['test_distance_group', 'method', 'horizon_ms'])[['mean_r2', 'ARR', 'pure_F_gain']].mean().reset_index().to_dict('records')
    facts['distance_reporting_scope'] = 'predefined_chronological_near_far_groups'
else:
    # The locked secondary protocol has no near/far labels or far-summary file.
    # Preserve its per-session interpolation analysis, as in the original C11.
    interpolation = csv('phaseC_session_summary.csv')
    interpolation = interpolation[(interpolation.context_seconds == 60) &
        (interpolation.context_style == 'first') & interpolation.horizon_ms.isin([0, 128, 256]) &
        interpolation.method.isin(names[:4] + ['Target-stat', 'Frozen M6'])]
    interpolation = interpolation.groupby(['session_id', 'method', 'horizon_ms'], as_index=False).mean_r2.mean()
    interpolation = interpolation.merge(split[['session_id', 'date', 'elapsed_days']], on='session_id', validate='many_to_one')
    assert set(interpolation.session_id) == set(sessions)
    facts['near_far_60s'] = []
    facts['distance_reporting_scope'] = 'held_out_interpolation_without_near_far_groups'
    facts['interpolation_60s'] = interpolation.to_dict('records')
rep = csv('conditioned_representation_recovery.csv')
facts['representation_reliability'] = {'rows': len(rep), 'reliable': int(rep.behavior_conditioned_reliable.sum()), 'bins_min': int(rep.behavior_conditioned_bins_used.min()), 'bins_max': int(rep.behavior_conditioned_bins_used.max())}
facts['representation_by_budget'] = rep[rep.behavior_conditioned_reliable].groupby(['context_seconds', 'method'])[['behavior_conditioned_latent_mean_drift', 'behavior_conditioned_latent_cov_drift']].mean().reset_index().to_dict('records')
stab = csv('stability_perturbation_diagnostics.csv')
facts['stability'] = stab.groupby(['method', 'horizon_ms'])[['sensitivity', 'clean_r2', 'perturbed_r2', 'r2_drop']].mean().reset_index().to_dict('records')
facts['stability_max_abs_r2_drop'] = stab.groupby('method').r2_drop.apply(lambda x: x.abs().max()).to_dict()
abl = csv('phaseC_ablation_summary.csv')
facts['ablations_seed0_60s'] = abl[(abl.seed == 0) & (abl.context_style == 'first') & (abl.context_seconds == 60) & abl.horizon_ms.isin([0, 128, 256])].groupby(['method', 'horizon_ms']).mean_r2.mean().unstack().reset_index().to_dict('records')
basis = csv('F_basis_reconstruction.csv')
facts['basis_seed0_meta_val'] = basis[(basis.seed == 0) & basis.horizon_ms.isin([128, 256])].groupby(['K', 'horizon_ms']).agg(function_rmse=('function_rmse', 'mean'), median_recovery=('recovery', 'median'), mean_r2=('reconstructed_r2', 'mean'), undefined_recovery=('recovery', lambda x: int(x.isna().sum())), entries=('recovery', 'size')).reset_index().to_dict('records')
facts['coefficient_60s'] = csv('coefficient_consistency.csv').query('context_seconds == 60').to_dict('records')
summary = csv('phaseC_session_summary.csv')
facts['main_and_tta_curves_first'] = summary[(summary.context_style == 'first') & summary.method.isin(names + ['Target-stat', 'Frozen M6', 'Global F correction (OE)']) & summary.horizon_ms.isin([0, 128, 256])].groupby(['method', 'context_seconds', 'horizon_ms']).mean_r2.mean().reset_index().to_dict('records')
figures = sorted(root.glob('C[0-9]*.png'))
assert len(figures) == 12
facts['figures_sha256'] = {p.name: digest(p) for p in figures}
if args.protocol == 'chronological':
    for p in figures:
        target = base / p.name
        if target.exists():
            assert digest(target) == digest(p), f'Refuse to overwrite different figure: {target}'
        else:
            shutil.copyfile(p, target)
facts['created_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
# Undefined measurements are JSON null, not the non-standard NaN token.
facts = json.loads(json.dumps(facts, allow_nan=True), parse_constant=lambda _: None)
target = root / 'phaseC_report_facts.json'
assert not target.exists(), f'Refuse overwrite: {target}'
target.write_text(json.dumps(facts, indent=2, allow_nan=False) + '\n')
compact = dict(facts)
compact['posthoc_acceptance'] = {k: v for k, v in facts['posthoc_acceptance'].items() if k != 'checkpoint_hashes'}
compact.pop('split')
compact.pop('main_and_tta_curves_first')
print(json.dumps(compact, indent=2, allow_nan=False), flush=True)
