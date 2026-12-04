"""Recompute current metrics, pairing, and frozen sources for all retained AER arms."""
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


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    destination = root / 'AER_FACTORIAL_INDEPENDENT_VERIFICATION.json'
    if destination.exists():
        previous = read_json(destination)
        if previous['status'] != 'passed':
            raise RuntimeError('Prior factorial audit did not pass')
        verify_hashes(previous['artifact_hashes'])
        print('Existing independent factorial audit remains valid', flush=True)
        return
    lock_path = root / 'AER_SELECTION.json'
    lock = read_json(lock_path)
    completed_path = root / 'AER_FACTORIAL_COMPLETED.json'
    completed = read_json(completed_path)
    table_path = root / 'aer_finalists.csv'
    assert lock['status'] == 'locked' and completed['status'] == 'completed'
    assert completed['table_sha256'] == digest(table_path)
    assert completed['selection_sha256'] == digest(lock_path)
    verify_hashes(lock['artifact_hashes'])
    verify_hashes(completed['checkpoint_hashes'])
    table = pd.read_csv(table_path)
    registry = {arm['id']: arm for arm in lock['retained_arms']}
    keys = ['fold_id', 'session_id', 'seed', 'method', 'context_seconds', 'context_style', 'repeat', 'horizon_ms']
    assert set(table.method) == set(registry)
    assert len(table) == len(registry)*11*3*8 and not table.duplicated(keys).any()
    assert set(table.evaluation_scope) == {'development'} and set(table.horizon_ms) == {0}
    indexed = table.set_index(keys)
    provenance = read_json(root / 'PHASEC2_PROVENANCE_AUDIT.json')
    scale = np.asarray(provenance['normalization']['velocity_std'])
    maximum, count, artifacts = 0., 0, {}
    for key, result in indexed.iterrows():
        fold, sid, seed, method, seconds, style, repeat, _ = key
        label = f'{sid}_{seconds}_{style}_{repeat}'
        parent = root / fold / 'partB/evaluations_current' / method / f'seed{seed}'
        marker, prediction = parent / f'{label}.json', parent / f'{label}.npz'
        index = parent / 'indices' / prediction.name
        item = read_json(marker)
        checkpoint = root / fold / 'partB/models' / method / f'seed{seed}/best_checkpoint.pt'
        assert item['model_checkpoint_sha256'] == completed['checkpoint_hashes'][str(checkpoint)]
        assert item['prediction_sha256'] == digest(prediction) and item['indices_sha256'] == digest(index)
        assert item['at'] >= lock['at']
        assert len(item['rows']) == 1
        row = item['rows'][0]
        assert tuple(row[k] for k in keys) == key
        assert result.source_family == registry[method]['base']
        anchor = root / fold / 'partA/evaluations_current/m3_E1_r8_d6_o1' / f'seed{seed}' / prediction.name
        with np.load(prediction, allow_pickle=False) as a, np.load(index, allow_pickle=False) as ix, \
                np.load(anchor, allow_pickle=False) as paired:
            assert a['truth'].shape == a['predictions'].shape
            np.testing.assert_array_equal(a['horizons_ms'], [0])
            assert len(a['query_origins']) == row['num_samples'] == result.num_samples
            for name in ('context_intervals', 'query_origins'):
                np.testing.assert_array_equal(a[name], ix[name])
                np.testing.assert_array_equal(a[name], paired[name])
            np.testing.assert_array_equal(a['truth'], paired['truth'])
            r2 = independent_current_r2(a['truth'][:, 0], a['predictions'][:, 0])
            for metric, actual in [('r2_x', r2[0]), ('r2_y', r2[1]), ('mean_r2', r2.mean())]:
                maximum = max(maximum, abs(float(row[metric])-actual), abs(float(result[metric])-actual))
            error = (a['predictions'][:, 0].astype(float)-a['truth'][:, 0].astype(float))*scale
            rmse = np.sqrt(np.square(error).mean(0))
            for metric, actual in [('rmse_x_mm_s', rmse[0]), ('rmse_y_mm_s', rmse[1]),
                                   ('rmse_mm_s', np.sqrt(np.square(error).mean()))]:
                np.testing.assert_allclose([row[metric], result[metric]], actual, rtol=1e-10, atol=1e-10)
        artifacts[str(marker)] = digest(marker)
        count += 1
    assert maximum < 1e-7
    sources = {(r['model'].lower(), r['seed']): load_checkpoint(r['checkpoint'], map_location='cpu',
        weights_only=False)['model_state'] for r in provenance['models'] if r['model'] in ('M3', 'M6')}
    pair_count, episode_count = 0, 0
    for filename in completed['checkpoint_hashes']:
        path = Path(filename)
        saved = load_checkpoint(path, map_location='cpu', weights_only=False)
        method, seed = path.parent.parent.name, int(path.parent.name[4:])
        expected = sources[registry[method]['base'], seed]
        actual = {k[5:]: v for k, v in saved['model_state'].items() if k.startswith('base.')}
        assert actual.keys() == expected.keys() and all(torch.equal(actual[k], v) for k, v in expected.items())
        if not method.startswith('m3_'):
            continue
        other_method = 'm6_'+method.split('_', 1)[1]
        other = path.parent.parent.parent / other_method / path.parent.name
        shared = {p.name for p in (path.parent / 'indices').glob('*.npz')} & \
                 {p.name for p in (other / 'indices').glob('*.npz')}
        assert shared
        for name in shared:
            with np.load(path.parent / 'indices' / name, allow_pickle=False) as x, \
                    np.load(other / 'indices' / name, allow_pickle=False) as y:
                assert set(x.files) == set(y.files)
                for field in x.files:
                    np.testing.assert_array_equal(x[field], y[field])
            episode_count += 1
        pair_count += 1
    for path in (lock_path, completed_path, table_path, Path(__file__).resolve()):
        artifacts[str(path)] = digest(path)
    write_json(destination, dict(status='passed', at=timestamp(), prediction_files=count,
        maximum_r2_difference=maximum, independent_physical_rmse=True,
        exact_Part_A_context_query_truth_pairing=True, source_tensors_bitwise_unchanged=True,
        matched_source_model_pairs=pair_count, matched_common_training_episodes=episode_count,
        artifact_hashes=artifacts, checkpoint_hashes=completed['checkpoint_hashes']))
    print(f'Independent AER factorial audit passed: {count} predictions, {episode_count} episodes', flush=True)


if __name__ == '__main__':
    main()
