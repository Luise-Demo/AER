"""Independently reconcile every saved current prediction and matched episode."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def independent_current_r2(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    truth, prediction = np.asarray(truth, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != 2:
        raise ValueError('Expected paired [samples,2] velocity arrays')
    denominator = np.square(truth - truth.mean(0)).sum(0)
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all() or np.any(denominator <= 0):
        raise ValueError('Nonfinite predictions or undefined velocity R²')
    return 1 - np.square(prediction - truth).sum(0) / denominator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs/reaching/phaseC2_aer')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    record = read_json(root / 'PART_A_TRAINING_COMPLETED.json')
    table_path = root / 'm3_m6_e1_control.csv'
    if record['status'] != 'completed' or record['table_sha256'] != digest(table_path):
        raise RuntimeError('Require completed Part A predictions')
    verify_hashes(record['checkpoint_hashes'])
    table = pd.read_csv(table_path)
    keys = ['fold_id', 'session_id', 'seed', 'method', 'context_seconds', 'context_style', 'repeat', 'horizon_ms']
    assert len(table) == 1056 and not table.duplicated(keys).any()
    indexed = table.set_index(keys)
    provenance = read_json(root / 'PHASEC2_PROVENANCE_AUDIT.json')
    velocity_scale = np.asarray(provenance['normalization']['velocity_std'])
    maximum, count, anchors, artifacts = 0., 0, {}, {}
    for marker in sorted(root.glob('fold*/partA/evaluations_current/*/seed*/*.json')):
        item = read_json(marker)
        path = marker.with_suffix('.npz')
        index_path = marker.parent / 'indices' / path.name
        assert item['prediction_sha256'] == digest(path)
        assert item['indices_sha256'] == digest(index_path)
        assert item['model_checkpoint_sha256'] in record['checkpoint_hashes'].values()
        with np.load(path, allow_pickle=False) as a, np.load(index_path, allow_pickle=False) as index:
            assert a['truth'].shape == a['predictions'].shape
            np.testing.assert_array_equal(a['query_origins'], index['query_origins'])
            np.testing.assert_array_equal(a['context_intervals'], index['context_intervals'])
            np.testing.assert_array_equal(a['horizons_ms'], [0])
            assert len(item['rows']) == 1
            row = item['rows'][0]
            assert len(a['query_origins']) == a['truth'].shape[0] == row['num_samples']
            assert np.all(np.diff(a['query_origins']) > 0)
            r2 = independent_current_r2(a['truth'][:, 0], a['predictions'][:, 0])
            result = indexed.loc[tuple(row[key] for key in keys)]
            for key, actual in [('r2_x', r2[0]), ('r2_y', r2[1]), ('mean_r2', r2.mean())]:
                maximum = max(maximum, abs(float(row[key])-actual), abs(float(result[key])-actual))
            error = (a['predictions'][:, 0].astype(float)-a['truth'][:, 0].astype(float)) * velocity_scale
            rmse = np.sqrt(np.square(error).mean(0))
            for key, actual in [('rmse_x_mm_s', rmse[0]), ('rmse_y_mm_s', rmse[1]),
                                ('rmse_mm_s', np.sqrt(np.square(error).mean()))]:
                np.testing.assert_allclose([row[key], result[key]], actual, rtol=1e-10, atol=1e-10)
            pair = tuple(row[key] for key in keys if key != 'method')
            contents = (a['truth'].copy(), a['query_origins'].copy(), a['context_intervals'].copy())
            if pair in anchors:
                for old, new in zip(anchors[pair], contents):
                    np.testing.assert_array_equal(old, new)
            else:
                anchors[pair] = contents
        artifacts[str(marker)] = digest(marker)
        count += 1
    assert count == len(table) and maximum < 1e-7
    sources = {(r['model'].lower(), r['seed']): load_checkpoint(r['checkpoint'], map_location='cpu',
        weights_only=False)['model_state'] for r in provenance['models'] if r['model'] in ('M3', 'M6')}
    for filename in record['checkpoint_hashes']:
        path = Path(filename)
        saved = load_checkpoint(path, map_location='cpu', weights_only=False)
        arm_id, seed = path.parent.parent.name, int(path.parent.name[4:])
        expected = sources[arm_id.split('_')[0], seed]
        actual = {k[5:]: v for k, v in saved['model_state'].items() if k.startswith('base.')}
        assert actual.keys() == expected.keys()
        assert all(torch.equal(actual[k], v) for k, v in expected.items())
    episodes = 0
    for fold in ('fold1', 'fold2', 'fold3'):
        for seed in (0, 1, 2):
            a = root / fold / 'partA/models/m3_E1_r8_d6_o1' / f'seed{seed}/indices'
            b = root / fold / 'partA/models/m6_E1_r8_d6_o1' / f'seed{seed}/indices'
            shared = {p.name for p in a.glob('*.npz')} & {p.name for p in b.glob('*.npz')}
            assert shared
            for name in shared:
                with np.load(a / name, allow_pickle=False) as x, np.load(b / name, allow_pickle=False) as y:
                    assert set(x.files) == set(y.files)
                    for key in x.files:
                        np.testing.assert_array_equal(x[key], y[key])
                episodes += 1
    write_json(root / 'PART_A_NUMERICAL_VERIFICATION.json', dict(status='passed', at=timestamp(),
        prediction_files=count, recomputed_axis_and_mean_metrics=3*count, maximum_r2_difference=maximum,
        recomputed_physical_rmse_metrics=3*count,
        matched_training_episodes=episodes, paired_context_query_and_truth=True,
        source_tensors_bitwise_unchanged=True, table_sha256=digest(table_path),
        checkpoint_hashes=record['checkpoint_hashes'], prediction_marker_hashes=artifacts))
    print(f'Part A independent audit passed: {count} predictions, {episodes} matched episodes; max Δ={maximum:.3g}', flush=True)


if __name__ == '__main__':
    main()
