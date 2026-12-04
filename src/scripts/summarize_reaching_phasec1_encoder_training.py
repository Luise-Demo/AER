"""Independently reconcile every E current prediction before post-screen diagnostics."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats, add_bh, json_finite
from src.body.evaluation.report_reaching_phasec1_part_a import endpoint
from src.body.evaluation.report_reaching_phasec1_part_b import gap_closure
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    completed = read_json(root / 'PART_B_TRAINING_COMPLETED.json')
    table_path = root / 'e_adapter_v2_runs.csv'
    if digest(table_path) != completed['table_sha256']:
        raise RuntimeError('E current table changed')
    raw = pd.read_csv(table_path)
    key = ['fold_id', 'session_id', 'seed', 'method', 'context_seconds', 'context_style', 'repeat', 'horizon_ms']
    if raw.duplicated(key).any() or set(raw.horizon_ms) != {0}:
        raise RuntimeError('Invalid E current metric keys')
    matched = raw.set_index(key).mean_r2.to_dict()
    verified, maximum_error, common_truth, counts = {}, 0., {}, {}
    for name, expected in completed['checkpoint_hashes'].items():
        checkpoint = Path(name)
        if digest(checkpoint) != expected:
            raise RuntimeError('Completed E checkpoint changed')
        record = read_json(checkpoint.parent / 'completed.json')
        if not record['source_frozen'] or not record['F_adaptation_disabled'] or not record['D_frozen']:
            raise RuntimeError('E current-only fitting contract failed')
        fold, seed, arm = record['contract']['fold'], record['seed'], record['arm']
        counts[arm['id']] = record['final_modulation_audit']
        directory = root / fold / 'partB' / 'evaluations_current' / arm['id'] / f'seed{seed}'
        for marker in sorted(directory.glob('*.json')):
            saved = read_json(marker)
            path = marker.with_suffix('.npz')
            if digest(path) != saved['prediction_sha256'] or saved['model_checkpoint_sha256'] != expected:
                raise RuntimeError(f'E prediction hash mismatch: {path}')
            row = saved['rows'][0]
            with np.load(path, allow_pickle=False) as values:
                truth, prediction = values['truth'][:, 0].astype(float), values['predictions'][:, 0].astype(float)
                denominator = ((truth - truth.mean(0)) ** 2).sum(0)
                score = float((1 - ((truth - prediction) ** 2).sum(0) / denominator).mean())
                array_hash = hashlib.sha256()
                for field in ('truth', 'query_origins', 'context_intervals'):
                    array_hash.update(np.ascontiguousarray(values[field]).tobytes())
                context_key = tuple(row[k] for k in ('fold_id', 'session_id', 'context_seconds', 'context_style', 'repeat'))
                if context_key in common_truth and common_truth[context_key] != array_hash.hexdigest():
                    raise RuntimeError('E arms/seeds do not share the same truth and context/query indices')
                common_truth[context_key] = array_hash.hexdigest()
            row_key = tuple(row[k] for k in key)
            error = abs(score - matched[row_key])
            if error > 1e-8:
                raise RuntimeError(f'E R² recomputation mismatch: {path}: {error}')
            maximum_error = max(maximum_error, error)
            verified[str(path)] = saved['prediction_sha256']
        print(f'Verified E predictions: {fold} {arm["id"]} seed={seed}', flush=True)
    if len(verified) != len(raw):
        raise RuntimeError('E table/prediction count mismatch')
    summary = session_means(raw)
    means = summary[(summary.context_seconds == 60) & (summary.context_style == 'first')].groupby('method').agg(
        current_r2=('mean_r2', 'mean'), sessions=('session_id', 'nunique'), seed_count=('seed_count', 'min')).reset_index()
    shortlist = read_json(root / 'PART_B_SHORTLIST.json')
    methods = [a['id'] for a in shortlist['arms']]
    baselines = pd.read_csv(root / 'part_a_session_summary.csv')
    combined = pd.concat([summary[summary.method.isin(methods)], baselines[
        baselines.method.isin(['old_oe', 'gru_current_full_11']) & (baselines.horizon_ms == 0)]], ignore_index=True)
    stats = [dict(method_a=a, method_b=b, **paired_stats(endpoint(combined, a, 0), endpoint(combined, b, 0)))
             for a in methods for b in ('old_oe', 'gru_current_full_11')]
    add_bh(stats)
    gaps = {a: gap_closure(combined, a, samples=5000, seed=20260909) for a in methods}
    write_csv(root / 'encoder_training_interim_session_summary.csv', summary.to_dict('records'))
    write_csv(root / 'encoder_training_interim_model_summary.csv', means.to_dict('records'))
    write_json(root / 'ENCODER_TRAINING_INTERIM_VERIFICATION.json', json_finite(dict(status='verified', at=timestamp(),
        current_table_sha256=digest(table_path), models=len(completed['checkpoint_hashes']), metric_cells=len(raw),
        verified_predictions=len(verified), maximum_mean_r2_recomputation_error=maximum_error,
        shared_truth_context_query_contracts=len(common_truth), checkpoint_hashes=completed['checkpoint_hashes'],
        prediction_hashes=verified, finalist_comparisons=stats, gap_closure=gaps,
        finalist_means=means[means.method.isin(methods)].to_dict('records'), modulation_audits=counts,
        E_not_yet_locked=True, decoder_and_representation_diagnostics_still_required=True,
        old_meta_test_used=False, future_scores_used=False)))
    print(means[means.method.isin(methods)].to_string(index=False), flush=True)
    print(f'Verified {len(verified)} E predictions; maximum R² difference {maximum_error:.3g}', flush=True)


if __name__ == '__main__':
    main()
