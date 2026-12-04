"""Retain seed-zero screen evidence for non-finalist E locations in the final report."""
from pathlib import Path
import pandas as pd
from src.body.data.reaching_phasec import read_json, write_json, digest
from src.body.evaluation.reaching_phasec1_probes import paired_stats, add_bh, json_finite
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    raw_path = root / 'e_adapter_v2_runs.csv'
    raw = pd.read_csv(raw_path)
    selected = raw[(raw.seed == 0) & (raw.context_seconds == 60)
                   & (raw.context_style == 'first') & (raw.horizon_ms == 0)]
    group = ['method', 'location', 'dof', 'rank', 'use_o']
    session = selected.groupby([*group, 'fold_id', 'session_id'], as_index=False).mean_r2.mean()
    scores = session.groupby(group, as_index=False).agg(mean_current_r2=('mean_r2', 'mean'),
                                                       sessions=('session_id', 'nunique'))
    if len(scores) != 72 or set(scores.sessions) != {11}:
        raise AssertionError('The complete original seed-zero location screen is required')
    scores = scores.sort_values('mean_current_r2', ascending=False)
    scores.to_csv(root / 'PART_B_ALL_LOCATIONS_SEED0.csv', index=False)
    best = scores.drop_duplicates('location').sort_values('location')
    by_budget = scores.drop_duplicates(['location', 'dof']).sort_values(['location', 'dof'])
    d_path, a_path = root / 'e_adapter_v2_representation_diagnostics.csv', root / 'gru_representation_diagnostics.csv'
    diagnostics = pd.concat([pd.read_csv(d_path), pd.read_csv(a_path)], ignore_index=True)
    diagnostics = diagnostics[(diagnostics.seed == 0) & (diagnostics.context_seconds == 60)
        & (diagnostics.context_style == 'first') & (diagnostics.horizon_ms == 0)
        & (diagnostics.behavior_conditioned_reliable == True)]
    diagnostics = diagnostics.groupby(['method', 'fold_id', 'session_id'], as_index=False).covariance_mismatch.mean()
    covariance = []
    for row in best.to_dict('records'):
        current = diagnostics[diagnostics.method == row['method']].rename(columns={'covariance_mismatch': 'mean_r2'})
        old = diagnostics[diagnostics.method == 'old_oe'].rename(columns={'covariance_mismatch': 'mean_r2'})
        result = paired_stats(current, old)
        result['inference_scope'] = 'single_seed_current_selected_development_descriptive'
        covariance.append(dict(method_a=row['method'], method_b='old_oe',
                               metric='covariance_mismatch_lower_is_better', **result))
    add_bh(covariance)
    write_json(root / 'PART_B_ALL_LOCATIONS_DESCRIPTIVE.json', json_finite(dict(at=timestamp(),
        current_best_per_location=best.to_dict('records'), current_best_per_location_and_budget=by_budget.to_dict('records'),
        covariance_of_current_selected_arms=covariance,
        selection_unchanged=read_json(root / 'E_ADAPTER_V2_SELECTION.json')['selected_arm']['id'],
        scope='seed-zero screen; only the declared finalists have three-seed confirmation within development',
        input_hashes={str(p): digest(p) for p in (raw_path, d_path, a_path)})))
    print(best.to_string(index=False), flush=True)
    for row in covariance:
        print(row['method_a'], 'covariance delta', row['mean_delta'], 'CI', row['ci_low'], row['ci_high'],
              'q', row['bh_q'], 'sessions', row['n_sessions'], flush=True)


if __name__ == '__main__':
    main()
