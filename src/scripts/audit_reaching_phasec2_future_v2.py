"""Preserve strict causal checks; distinguish float32 independent readout runs."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.scripts.audit_reaching_phasec2_part_a import independent_current_r2


def verify_metrics(data, rows: pd.DataFrame, scale: np.ndarray) -> float:
    maximum = 0.
    for row in rows.itertuples():
        index = list(data['horizons_ms']).index(row.horizon_ms)
        y, predicted = data['truth'][:, index], data[row.prediction_key][:, index]
        assert y.shape == predicted.shape and len(y) == row.num_samples
        assert np.isfinite(y).all() and np.isfinite(predicted).all()
        r2 = independent_current_r2(y, predicted)
        errors = (predicted.astype(float)-y.astype(float))*scale
        rmse = np.sqrt(np.square(errors).mean(0))
        for key, value in dict(r2_x=r2[0], r2_y=r2[1], mean_r2=r2.mean(),
            rmse_x_mm_s=rmse[0], rmse_y_mm_s=rmse[1], rmse_mm_s=np.sqrt(np.square(errors).mean())).items():
            difference = abs(float(getattr(row, key))-float(value))
            maximum = max(maximum, difference)
            np.testing.assert_allclose(getattr(row, key), value, rtol=1e-9, atol=1e-9)
    return maximum


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    destination = root / 'FUTURE_INDEPENDENT_VERIFICATION.json'
    numerical_proof = root / 'H0_PRECISION_DIAGNOSIS.json'
    precision = read_json(numerical_proof)
    assert precision['status'] == 'completed' and precision['training_steps'] == 0
    verify_hashes(precision['artifacts'])
    differences = precision['pairwise_max_absolute_difference']
    assert differences['legacy_3d_strided versus saved_Part_B'] == 0
    assert differences['new_2d_contiguous versus saved_Part_C'] == 0
    assert 0 < differences['legacy_3d_strided versus new_2d_contiguous'] <= 2e-6
    assert differences['legacy_3d_strided versus new_2d_contiguous'] == differences['saved_Part_B versus saved_Part_C']
    if destination.exists():
        old = read_json(destination)
        assert old['status'] == 'passed'
        verify_hashes(old['artifact_hashes']); verify_hashes(old['checkpoint_hashes'])
        print('Existing future audit still valid', flush=True)
        return
    lock_path = root / 'FUTURE_MODEL_LOCK.json'
    lock = read_json(lock_path)
    assert lock['status'] == 'locked' and lock['no_own_fold_test_scores_used_for_selection']
    verify_hashes(lock['artifact_hashes']); verify_hashes(lock['checkpoint_hashes'])
    for name in ('FUTURE_PREDICTIONS_COMPLETED.json', 'FROZEN_FUTURE_COMPLETED.json'):
        record = read_json(root / name)
        assert record['status'] == 'completed'
        verify_hashes(record['artifact_hashes'])
    future = pd.read_csv(root / 'phaseC2_future_runs.csv')
    baseline = pd.read_csv(root / 'frozen_future_runs.csv')
    table = pd.concat((future, baseline), ignore_index=True)
    keys = ['track', 'fold_id', 'session_id', 'seed', 'method', 'context_seconds', 'context_style', 'repeat', 'horizon_ms']
    assert not table.duplicated(keys).any()
    assert set(table.evaluation_scope) == {'development'} and set(table.seed) == {0, 1, 2}
    assert len(future) == 23760 and len(baseline) == 6072
    expected_methods = {'main': {'m6_aer_identity', 'm6_aer_F0', 'm6_aer_sharedF', 'm6_aer_contextF',
        'm6_aer_gatedF', 'ldf_aer_fixed', 'ldf_aer_sharedHead', 'ldf_aer_contextHead'},
        'cross': {'m6_aer_identity', 'm6_aer_F0', 'm6_aer_sharedF', 'm6_aer_contextF',
        'ldf_aer_fixed', 'ldf_aer_sharedHead', 'ldf_aer_contextHead'}}
    for track, group in future.groupby('track'):
        assert set(group.method) == expected_methods[track]
        counts = group.groupby(['method', 'horizon_ms', 'context_seconds', 'context_style', 'repeat']).size()
        assert counts.eq(33).all() and set(group.horizon_ms) == {0, 64, 128, 192, 256, 384}
    scale = np.asarray(read_json(root / 'PHASEC2_PROVENANCE_AUDIT.json')['normalization']['velocity_std'])
    historical = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    engineering = read_json(root / 'ENGINEERING_REFERENCE_AUDIT.json')
    assert engineering['status'] == 'passed'
    selection = read_json(root / 'AER_SELECTION.json')
    maximum, artifacts, count = 0., {}, 0
    cross_stage_maximum, cross_stage_r2_maximum = 0., 0.

    def compare_independent_current(actual, previous, truth):
        nonlocal cross_stage_maximum, cross_stage_r2_maximum
        np.testing.assert_allclose(actual, previous, rtol=2e-6, atol=2e-6)
        difference = float(np.abs(actual.astype(float)-previous.astype(float)).max())
        r2_difference = float(np.abs(independent_current_r2(truth, actual)-
            independent_current_r2(truth, previous)).max())
        assert r2_difference <= 1e-6
        cross_stage_maximum = max(cross_stage_maximum, difference)
        cross_stage_r2_maximum = max(cross_stage_r2_maximum, r2_difference)
    for filename, rows in table.groupby('prediction_file'):
        path = Path(filename)
        record = read_json(path.with_suffix('.json'))
        assert record['sha256'] == digest(path) and record['at'] >= lock['at']
        row = rows.iloc[0]
        label = f'{row.session_id}_{row.context_seconds}_{row.context_style}_{row["repeat"]}.npz'
        anchor = historical / row.fold_id / 'evaluations/gru_future_full_11' / f'seed{row.seed}' / label
        assert engineering['artifact_hashes'][str(anchor)] == digest(anchor)
        with np.load(path, allow_pickle=False) as data, np.load(anchor, allow_pickle=False) as old:
            for name in ('query_origins', 'context_intervals'):
                np.testing.assert_array_equal(data[name], old[name])
            indices = [list(old['horizons_ms']).index(h) for h in data['horizons_ms']]
            np.testing.assert_array_equal(data['truth'], old['truth'][:, indices])
            maximum = max(maximum, verify_metrics(data, rows, scale))
            source_current = data['prediction_source'][:, 0]
            for name in data.files:
                if name.startswith('prediction_'):
                    np.testing.assert_array_equal(data[name][:, 0], source_current)
            if '/m6_future/' in filename:
                method = selection['selected_arms']['m6']['id']
                current_path = root / row.fold_id / 'partB/evaluations_current' / method / f'seed{row.seed}' / label
                with np.load(current_path, allow_pickle=False) as current:
                    compare_independent_current(source_current, current['predictions'][:, 0], data['truth'][:, 0])
            if '/frozen_future/' in filename:
                arm = row.current_adapter
                part = 'partA' if '_E1_' in arm else 'partB'
                current_path = root / row.fold_id / part / 'evaluations_current' / arm / f'seed{row.seed}' / label
                if not arm.startswith('ldf_'):
                    with np.load(current_path, allow_pickle=False) as current:
                        compare_independent_current(source_current, current['predictions'][:, 0], data['truth'][:, 0])
        artifacts[str(path)] = digest(path)
        artifacts[str(path.with_suffix('.json'))] = digest(path.with_suffix('.json'))
        count += 1
    # Controller checkpoints contain exactly the frozen basis used by construction.
    for filename in lock['checkpoint_hashes']:
        path = Path(filename)
        state = load_checkpoint(path, map_location='cpu', weights_only=False)['model_state']
        directory = path.parents[2]
        rank = read_json(root / 'F_BASIS_MAIN_SELECTION.json')['selected_K']
        basis_path = directory / f'basis_K{rank}.pt'
        basis = load_checkpoint(basis_path, map_location='cpu', weights_only=False)['model_state']
        assert all(torch.equal(value, state['basis.'+key]) for key, value in basis.items())
        assert not any('diagnostic' in key for key in state)
        artifacts[str(basis_path)] = digest(basis_path)
    # LDF current adaptation may change neither its own encoder nor its97 source heads.
    current_lock = read_json(root / 'LDF_CURRENT_MODEL_LOCK.json')
    verify_hashes(current_lock['checkpoint_hashes'])
    for filename in current_lock['checkpoint_hashes']:
        path = Path(filename)
        seed = int(path.parent.name[4:])
        source_path = root / 'ldf_source' / f'seed{seed}/best_checkpoint.pt'
        source = load_checkpoint(source_path, map_location='cpu', weights_only=False)['model_state']
        state = load_checkpoint(path, map_location='cpu', weights_only=False)['model_state']
        assert all(torch.equal(value, state['base.'+key]) for key, value in source.items())
        assert not any(key.startswith('dynamics.') for key in source)
    for path in (numerical_proof, root / 'FUTURE_H0_CROSSRUN_INVENTORY.json',
                 root / 'H0_NUMERICAL_AUDIT_REVISION.md', root / 'logs/future_audit_watch_v1.log',
                 Path('src/scripts/audit_reaching_phasec2_future.py').resolve(),
                 lock_path, root / 'phaseC2_future_runs.csv', root / 'frozen_future_runs.csv',
                 root / 'LDF_CURRENT_MODEL_LOCK.json', Path(__file__).resolve()):
        artifacts[str(path)] = digest(path)
    write_json(destination, dict(status='passed', at=timestamp(), prediction_files=count, metric_rows=len(table),
        maximum_independent_metric_difference=maximum, exact_historical_future_truth_and_query_pairing=True,
        h0_preserved_bitwise=True, source_and_callable_bases_frozen=True,
        bitwise_h0_scope='all future paths within each same-state prediction file',
        cross_stage_current_bitwise_equal_claimed=False,
        cross_stage_current_atol=2e-6, cross_stage_current_rtol=2e-6,
        maximum_cross_stage_current_prediction_difference=cross_stage_maximum,
        maximum_cross_stage_current_r2_difference=cross_stage_r2_maximum,
        strict_nested_group_holdout_claimed=False,
        artifact_hashes=artifacts, checkpoint_hashes=lock['checkpoint_hashes']))
    print(f'Independent future audit passed: {count} files, {len(table)} metric rows', flush=True)


if __name__ == '__main__':
    main()
