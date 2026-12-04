"""Independent CPU reconciliation of saved GPU predictions and sequential stage order."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import argparse
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.body.data.reaching_phasec import digest, read_json, write_json, assert_disjoint
from src.body.data.reaching_phasec1 import DevelopmentAccess
from src.body.evaluation.reaching_phasec1_probes import mean_r2
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs/reaching/phaseC1_encoder_adapter')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    completed = read_json(root / 'PART_C_ADAPTATION_COMPLETED.json')
    verify_hashes(completed['artifact_hashes'])
    E_lock = read_json(root / 'E_ADAPTER_V2_SELECTION.json')
    e_time = dt.datetime.fromisoformat(E_lock['at'])
    max_error, prediction_files, metrics, indices_files, constructions = 0., 0, 0, 0, []
    keys = ['fold_id', 'track', 'seed', 'session_id', 'method', 'context_seconds', 'context_style', 'repeat', 'horizon_ms']
    recomputed = []
    for fold in ('fold1', 'fold2', 'fold3'):
        access = DevelopmentAccess(root, fold)
        for seed in (0, 1, 2):
            for track in ('main', 'cross'):
                directory = root / fold / 'partC' / track / f'seed{seed}'
                basis_record = read_json(directory / 'BASIS_CONSTRUCTION_COMPLETED.json')
                verify_hashes(basis_record['artifact_hashes'])
                if basis_record['contract']['horizons_ms'] != ([64, 128, 256] if track == 'main' else [64, 128]):
                    raise AssertionError('Forbidden horizon in oracle/basis contract')
                with np.load(directory / 'function_bank.npz', allow_pickle=False) as saved:
                    if set(saved['oracle_sessions']) != set(access.sessions('train')):
                        raise AssertionError('Wrong sessions in F function targets')
                    if set(saved['state_sessions']) != set(access.sessions('source')+access.sessions('train')):
                        raise AssertionError('Held-out session entered callable function bank')
                    if not np.isfinite(saved['states']).all() or not np.isfinite(saved['corrections']).all():
                        raise AssertionError('Nonfinite function bank')
                selection = read_json(root / f'F_BASIS_{track.upper()}_SELECTION.json')
                k = selection['selected_K']
                basis_path = directory / f'basis_K{k}.pt'
                basis = load_checkpoint(basis_path, map_location='cpu', weights_only=False)
                if dt.datetime.fromisoformat(basis['at']) <= e_time:
                    raise AssertionError('New F constructed before E lock')
                if basis['model_state']['basis'].shape != (k, 17, 16):
                    raise AssertionError('Wrong callable basis shape')
                for p in directory.glob('models/*/best_checkpoint.pt'):
                    saved = load_checkpoint(p, map_location='cpu', weights_only=False)
                    if dt.datetime.fromisoformat(saved['at']) <= dt.datetime.fromisoformat(basis['at']):
                        raise AssertionError('Context-F checkpoint precedes its basis')
                    if saved['contract']['adaptation']['hashes'][str(basis_path)] != digest(basis_path):
                        raise AssertionError('Context-F used another callable basis')
                for path in directory.rglob('*indices*.npz'):
                    with np.load(path, allow_pickle=False) as saved:
                        if 'query_split' in saved and str(saved['query_split']) == 'train':
                            assert_disjoint(saved['query_origins'], saved['context_intervals'])
                    indices_files += 1
                for path in directory.glob('adaptation_cases/indices/*.npz'):
                    with np.load(path, allow_pickle=False) as saved:
                        if str(saved['query_split']) == 'train':
                            assert_disjoint(saved['query_origins'], saved['context_intervals'])
                    indices_files += 1
                for path in (directory / 'evaluations').glob('*.npz'):
                    record = read_json(path.with_suffix('.json'))
                    if record['sha256'] != digest(path):
                        raise AssertionError('Changed flow prediction file')
                    with np.load(path, allow_pickle=False) as saved:
                        truth = saved['truth']
                        horizons = list(saved['horizons_ms'])
                        identity = saved['predictions_identity']
                        np.testing.assert_array_equal(identity, np.repeat(identity[:, :1], len(horizons), axis=1))
                        for row in record['rows']:
                            kind = row['method'].removeprefix('E_v2_')
                            predictions = saved[f'predictions_{kind}']
                            np.testing.assert_allclose(predictions[:, 0], identity[:, 0], rtol=1e-6, atol=1e-6)
                            index = horizons.index(row['horizon_ms'])
                            value = mean_r2(truth[:, index], predictions[:, index])
                            error = abs(value-row['mean_r2'])
                            if not np.isfinite(value) or error > 1e-8:
                                raise AssertionError('Flow R2 does not match raw GPU predictions')
                            max_error = max(max_error, error); metrics += 1
                            recomputed.append({**{key: row[key] for key in keys}, 'mean_r2': value})
                        E_name = E_lock['selected_arm']['id']
                        previous = root / fold / 'partB/evaluations_current' / E_name / f'seed{seed}' / path.name
                        with np.load(previous, allow_pickle=False) as old:
                            np.testing.assert_array_equal(saved['query_origins'], old['query_origins'])
                            np.testing.assert_array_equal(saved['context_intervals'], old['context_intervals'])
                            np.testing.assert_allclose(identity[:, 0], old['predictions'][:, 0], rtol=1e-6, atol=1e-6)
                    prediction_files += 1
                for path in directory.glob('gru_controls/evaluations/*/seed*/*.npz'):
                    record = read_json(path.with_suffix('.json'))
                    if record['prediction_sha256'] != digest(path):
                        raise AssertionError('Changed matched GRU prediction file')
                    with np.load(path, allow_pickle=False) as saved:
                        for row in record['rows']:
                            index = list(saved['horizons_ms']).index(row['horizon_ms'])
                            value = mean_r2(saved['truth'][:, index], saved['predictions'][:, index])
                            error = abs(value-row['mean_r2'])
                            if not np.isfinite(value) or error > 1e-8:
                                raise AssertionError('Matched GRU R2 differs from raw predictions')
                            max_error = max(max_error, error); metrics += 1
                            row['track'] = track
                            recomputed.append({**{key: row[key] for key in keys}, 'mean_r2': value})
                    prediction_files += 1
                constructions.append(dict(fold=fold, seed=seed, track=track, selected_K=k,
                    bank_and_oracle_roles_valid=True, sequential_E_then_basis_then_F_verified=True))
    frame = pd.DataFrame(recomputed)
    table = pd.read_csv(root / 'e_v2_context_F_runs.csv')
    wanted = table[table.method.isin(frame.method.unique())]
    merged = frame.merge(wanted[keys+['mean_r2']], on=keys, suffixes=('_raw', '_table'), validate='one_to_one', how='outer')
    if merged[['mean_r2_raw', 'mean_r2_table']].isna().any().any():
        raise AssertionError('Raw prediction/table coverage differs')
    table_error = float((merged.mean_r2_raw-merged.mean_r2_table).abs().max())
    if prediction_files != 1584 or table_error > 1e-8 or len(completed['artifact_hashes']) != 90:
        raise AssertionError('Incomplete Part C predictions/checkpoints or table mismatch')
    result = dict(status='passed', at=timestamp(), raw_prediction_files=prediction_files,
        recomputed_metrics=metrics, maximum_raw_metric_difference=max_error,
        maximum_aggregate_table_difference=table_error, indices_files_checked=indices_files,
        constructions=constructions, audit_uses_saved_GPU_predictions_only=True,
        table_sha256=digest(root / 'e_v2_context_F_runs.csv'), source_E_current_predictions_preserved=True)
    write_json(root / 'PART_C_NUMERICAL_VERIFICATION.json', result)
    print(f'Part C audit passed: {prediction_files} saved GPU prediction files, {metrics} metric cells', flush=True)


if __name__ == '__main__':
    main()
