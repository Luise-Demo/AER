"""Reconcile frozen final-transfer tables against saved GPU predictions only."""
from __future__ import annotations
import argparse
import datetime as dt
from src.body.utils import artifact_json as json
from pathlib import Path
import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.evaluation.reaching_phasec1_probes import mean_r2
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


HORIZONS = (0, 64, 128, 192, 256, 384)
BASELINES = ('old_oe', 'frozen_m6', 'target_stat', 'gru_current_full_11',
    'gru_current_observation_only_1', 'gru_current_projection_only_11',
    'gru_future_full_11', 'gru_future_observation_only_1', 'gru_future_projection_only_11',
    'gru_main_finite_11', 'gru_main_finite_matched', 'gru_cross_finite_11', 'gru_cross_finite_matched')
METHODS = [('baseline', name) for name in BASELINES] + [
    (track, f'E_v2_{kind}') for track in ('main', 'cross')
    for kind in ('identity', 'F0', 'context', 'shared', 'gate')]
KEYS = ['session_id', 'seed', 'track', 'method', 'context_seconds',
        'context_style', 'repeat', 'horizon_ms']


def check_prediction(saved: dict, rows: list[dict], origins: np.ndarray,
                     intervals: np.ndarray) -> tuple[list[dict], float]:
    """Require complete horizon coverage and independently recompute each R²."""
    truth, predicted = saved['truth'], saved['predictions']
    horizons = list(saved['horizons_ms'])
    if truth.shape != predicted.shape or truth.shape != (len(origins), len(horizons), 2):
        raise AssertionError('Wrong final prediction axes')
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise AssertionError('Nonfinite final prediction or truth')
    np.testing.assert_array_equal(saved['query_origins'], origins)
    np.testing.assert_array_equal(saved['context_intervals'], intervals)
    expected = [0] if rows[0]['method'].startswith('gru_current_') else list(HORIZONS)
    if horizons != expected or sorted(r['horizon_ms'] for r in rows) != expected:
        raise AssertionError('Missing or duplicate final horizons')
    output, maximum = [], 0.
    for row in rows:
        i = horizons.index(row['horizon_ms'])
        value = mean_r2(truth[:, i], predicted[:, i])
        difference = abs(value-row['mean_r2'])
        if not np.isfinite(value) or difference > 1e-8 or row['num_samples'] != len(origins):
            raise AssertionError('Final metric disagrees with saved GPU prediction')
        maximum = max(maximum, difference)
        output.append({**{k: row[k] for k in KEYS}, 'mean_r2': value})
    return output, maximum


def audit_cohort(root: Path, scope: str, filename: str, lock_hash: str) -> dict:
    directory = root / 'final_transfer' / scope
    marker = read_json(directory / 'COMPLETED.json')
    if marker['lock_sha256'] != lock_hash:
        raise AssertionError('Final cohort has a different model lock')
    verify_hashes(marker['artifact_hashes'])
    if marker['status'] == 'not_evaluable':
        compatibility = read_json(root / 'LOCO_COMPATIBILITY.json')
        if any(r['compatible'] for r in compatibility['sessions']):
            raise AssertionError('Compatible Loco sessions were skipped')
        return dict(status='not_evaluable', sessions=0, raw_prediction_files=0, recomputed_metrics=0)
    sessions = marker['sessions']
    recomputed, max_error, files, records = [], 0., 0, []
    for seed in (0, 1, 2):
        for sid in sessions:
            for seconds in (30, 60):
                for style, repeats in (('first', 1), ('random', 3)):
                    for repeat in range(repeats):
                        label = f'{sid}_{seconds}_{style}_{repeat}'
                        local = directory / f'seed{seed}'
                        record_path = local / f'{label}.json'
                        record = read_json(record_path)
                        if record['lock_sha256'] != lock_hash or len(record['artifact_hashes']) != 23:
                            raise AssertionError('Incomplete final context record')
                        verify_hashes(record['artifact_hashes'])
                        records.append(record_path)
                        with np.load(local / 'indices' / f'{label}.npz', allow_pickle=False) as indices:
                            origins, intervals = indices['query_origins'], indices['context_intervals']
                            if (str(indices['context_split']) != 'train' or str(indices['query_split']) != 'test'
                                    or str(indices['session_id']) != sid
                                    or float(indices['context_seconds']) != seconds):
                                raise AssertionError('Wrong final context/query split metadata')
                            if int(np.diff(intervals, axis=1).sum()) != seconds*250:
                                raise AssertionError('Wrong context duration')
                        local_rows = record['rows']
                        pairs = {(r['track'], r['method']) for r in local_rows}
                        if pairs != set(METHODS) or len(local_rows) != 123:
                            raise AssertionError('Missing final model/horizon cells')
                        full_truth, current = None, None
                        for track, method in METHODS:
                            rows = [r for r in local_rows if r['track'] == track and r['method'] == method]
                            for r in rows:
                                for key, wanted in dict(session_id=sid, seed=seed, context_seconds=seconds,
                                        context_style=style, repeat=repeat, evaluation_scope=scope, fold_id='fold3').items():
                                    if r[key] != wanted:
                                        raise AssertionError('Final metric assigned to another context/model')
                            suffix = method if track == 'baseline' else f'{track}_{method}'
                            path = local / f'{label}_{suffix}.npz'
                            if (record['artifact_hashes'].get(str(path)) != digest(path)
                                    or marker['artifact_hashes'].get(str(path)) != digest(path)):
                                raise AssertionError('Prediction missing from final manifests')
                            with np.load(path, allow_pickle=False) as saved:
                                values, error = check_prediction(saved, rows, origins, intervals)
                                recomputed.extend(values); max_error = max(max_error, error)
                                if full_truth is None:
                                    full_truth = saved['truth'].copy()
                                np.testing.assert_array_equal(saved['truth'], full_truth[:, :len(saved['horizons_ms'])])
                                if track != 'baseline':
                                    if current is None:
                                        current = saved['predictions'][:, 0].copy()
                                    np.testing.assert_allclose(saved['predictions'][:, 0], current, rtol=1e-6, atol=1e-6)
                                    if method == 'E_v2_identity':
                                        np.testing.assert_array_equal(saved['predictions'],
                                            np.repeat(saved['predictions'][:, :1], 6, axis=1))
                            files += 1
    raw, table = pd.DataFrame(recomputed), pd.read_csv(root / filename)
    joined = raw.merge(table[KEYS+['mean_r2']], on=KEYS, how='outer',
                       suffixes=('_prediction', '_table'), validate='one_to_one')
    if joined.isna().any().any() or files != len(sessions)*552 or len(joined) != len(sessions)*2952:
        raise AssertionError('Incomplete final table/prediction coverage')
    table_error = float((joined.mean_r2_prediction-joined.mean_r2_table).abs().max())
    if table_error > 1e-8:
        raise AssertionError('Final aggregate table disagrees with predictions')
    return dict(status='passed', sessions=len(sessions), raw_prediction_files=files,
        recomputed_metrics=len(joined), maximum_raw_metric_difference=max_error,
        maximum_aggregate_table_difference=table_error, paired_current_identity_verified=True,
        separate_train_context_test_query_indices_verified=True,
        context_record_hashes={str(p): digest(p) for p in records}, table_sha256=digest(root / filename))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs/reaching/phaseC1_encoder_adapter')
    root = Path(parser.parse_args().root).resolve()
    lock_path = root / 'RETROSPECTIVE_MODEL_LOCK.json'
    lock, completed = read_json(lock_path), read_json(root / 'FINAL_TRANSFER_COMPLETED.json')
    verify_hashes(lock['artifact_hashes'])
    lock_hash = digest(lock_path)
    if completed['status'] != 'completed' or completed['final_lock_sha256'] != lock_hash:
        raise AssertionError('Complete the frozen final campaign before its audit')
    definitions = [('previously_exposed_non_confirmatory', 'retrospective_old_metatest.csv'),
                   ('locally_reserved_cross_animal_confirmatory_transfer', 'loco_reserved_confirmatory.csv')]
    cohorts = {scope: audit_cohort(root, scope, filename, lock_hash) for scope, filename in definitions}
    allowed = {scope: set(read_json(root / 'final_transfer' / scope / 'COMPLETED.json').get('sessions', []))
               for scope, _ in definitions}
    allowed['locally_reserved_Loco_compatibility'] = set(read_json(root / 'LOCO_RESERVATION.json')['no_local_usage_evidence_found'])
    entries = [json.loads(line) for line in (root / 'final_session_access.jsonl').read_text().splitlines()]
    for row in entries:
        if (row['session_id'] not in allowed.get(row['scope'], set())
                or row['purpose'] != 'locked_final_evaluation' or row['final_lock_sha256'] != lock_hash
                or dt.datetime.fromisoformat(row['at']) < dt.datetime.fromisoformat(lock['at'])):
            raise AssertionError('Final access violates locked purpose, time or session boundary')
    compatibility = read_json(root / 'LOCO_COMPATIBILITY.json')
    verify_hashes(compatibility['input_hashes'])
    write_json(root / 'FINAL_TRANSFER_NUMERICAL_VERIFICATION.json', dict(status='passed', at=timestamp(),
        cohorts=cohorts, final_access_records_checked=len(entries), final_lock_sha256=lock_hash,
        audit_uses_saved_GPU_predictions_only=True, reserved_raw_behavior_reopened=False,
        audit_code_sha256=digest(Path(__file__))))
    print('Final transfer prediction, pairing, scope and table reconciliation passed', flush=True)


if __name__ == '__main__':
    main()
