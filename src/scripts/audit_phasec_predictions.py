"""Independent acceptance audit of a completed, locked Phase C prediction campaign.

Reads saved arrays only; does not import experiment code, load models, or run inference.
Run after MAIN_PREDICTIONS_COMPLETED.json, in a separate CPU tmux session.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
from src.body.utils import artifact_json as json
from pathlib import Path

import numpy as np

METRICS = ('r2_x', 'r2_y', 'mean_r2', 'rmse_x_mm_s', 'rmse_y_mm_s', 'rmse_mm_s',
           'pearson_r_x', 'pearson_r_y', 'mean_pearson_r')


def coefficient_digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def metric_key(row):
    return (int(row['seed']), row['session_id'], float(row['context_seconds']),
            row['context_style'], int(row['context_repeat']), row['method'], int(row['horizon_ms']))


def audit(root: Path, protocol: str) -> dict:
    output = root / protocol
    marker_path = output / 'MAIN_PREDICTIONS_COMPLETED.json'
    # Refuse to inspect partial test predictions.
    require(marker_path.exists(), 'Main prediction campaign is incomplete; audit must wait')
    marker, lock = read(marker_path), read(output / 'FINAL_MODEL_LOCK.json')
    spec = read(root / 'resolved_protocol.json')['config']['phaseC']
    provenance = read(root / 'provenance_audit.json')
    lock_hash = digest(output / 'FINAL_MODEL_LOCK.json')
    require(marker['model_lock_sha256'] == lock_hash, 'Main marker does not match model lock')
    for name, expected in lock['artifact_hashes'].items():
        require(digest(Path(name)) == expected, f'Locked artifact changed: {name}')
    for record in provenance['models']:
        for field in ('checkpoint', 'metrics'):
            require(digest(Path(record[field])) == record[field + '_sha256'],
                    f'Original {field} changed: {record[field]}')
    for name, expected in provenance['reports'].items():
        require(digest(Path(name)) == expected, f'Historical report changed: {name}')

    manifest_name = 'phaseC_session_split.csv' if protocol == 'chronological' else 'phaseC_session_split_time_stratified.csv'
    with (root / manifest_name).open() as handle:
        sessions = [r['session_id'] for r in csv.DictReader(handle) if r['role'] == 'meta_test']
    require(set(sessions) == set(lock['test_sessions']) == set(marker['test_sessions']), 'Test session manifest mismatch')
    require(set(lock['arms']) == {str(s) for s in spec['seeds']}, 'Seed coverage mismatch')
    require(lock['contexts'] == spec['context_seconds'], 'Context budget lock mismatch')
    require(lock['random_context_repeats'] == spec['context_repeats'], 'Random-context repeat mismatch')
    require(lock['selection']['meta_test_used'] is False, 'Selection declares meta-test usage')
    completed_at = dt.datetime.fromisoformat(marker['completed_at']).timestamp()

    expected_rows, expected_coefficients = {}, {}
    shared_contexts, shared_queries = {}, {}
    conditions = prediction_files = 0
    maximum_metric_difference = 0.
    for seed in spec['seeds']:
        methods = set(lock['arms'][str(seed)])
        require(len(methods) == len(lock['arms'][str(seed)]), 'Duplicate locked method names')
        for sid in sessions:
            for seconds in spec['context_seconds']:
                for style in ('first', 'random'):
                    repeats = 1 if style == 'first' else spec['context_repeats']
                    for repeat in range(repeats):
                        directory = output / 'final_episodes' / f'seed{seed}' / sid / f'{seconds}s_{style}_{repeat}'
                        index_path = directory / 'indices.npz'
                        with np.load(index_path, allow_pickle=False) as arrays:
                            origins = arrays['query_origins'].copy()
                            intervals = arrays['context_intervals'].copy()
                            require(str(arrays['session_id']) == sid, f'Wrong index session: {directory}')
                            require(str(arrays['context_split']) == 'train' and str(arrays['query_split']) == 'test',
                                    f'Context/query split violation: {directory}')
                            require(float(arrays['context_seconds']) == seconds, f'Wrong context duration: {directory}')
                            for field, expected in [('count_lookback_steps', 7), ('history_steps', 100),
                                                    ('max_future_steps', 96), ('label_support_extra_steps', 15)]:
                                require(int(arrays[field]) == expected, f'Raw support mismatch: {directory}/{field}')
                        require(origins.ndim == 1 and len(origins) > 1 and origins[0] >= 106,
                                f'Invalid query origins: {directory}')
                        require(np.all(np.diff(origins) == spec['evaluation_sample_step']), f'Query grid gap: {directory}')
                        require(intervals.ndim == 2 and intervals.shape[1] == 2 and np.all(intervals[:, 0] >= 0),
                                f'Invalid context intervals: {directory}')
                        require(np.all(intervals[:, 1] > intervals[:, 0]), f'Empty context interval: {directory}')
                        ordered = intervals[np.argsort(intervals[:, 0])]
                        require(np.all(ordered[1:, 0] >= ordered[:-1, 1]), f'Context intervals overlap: {directory}')
                        require(np.isclose(np.sum(intervals[:, 1] - intervals[:, 0]) * .004, seconds),
                                f'Observed context budget differs: {directory}')
                        if style == 'first':
                            require(ordered[0, 0] == 0 and np.all(ordered[1:, 0] == ordered[:-1, 1]),
                                    f'First-context condition is not the first contiguous duration: {directory}')
                        context_key = (sid, seconds, style, repeat)
                        fingerprint = hashlib.sha256(intervals.tobytes() + origins.tobytes()).hexdigest()
                        require(shared_contexts.setdefault(context_key, fingerprint) == fingerprint,
                                f'Context/query changes between seeds: {directory}')
                        query_hash = hashlib.sha256(origins.tobytes()).hexdigest()
                        require(shared_queries.setdefault(sid, query_hash) == query_hash,
                                f'Query changes between conditions: {directory}')
                        require(index_path.stat().st_mtime <= completed_at + 1, f'Index changed after main completion: {directory}')
                        index_hash = digest(index_path)

                        records = {}
                        for path in directory.glob('arm_*.json'):
                            record = read(path)
                            name = record['coefficients']['method']
                            require(name not in records, f'Duplicate method: {directory}/{name}')
                            records[name] = (path, record)
                        require(set(records) == methods, f'Incomplete/extra method coverage: {directory}')
                        reference_truth = None
                        reference_horizons = None
                        for name in sorted(methods, key=lambda x: (x != 'Frozen M6', x)):
                            path, record = records[name]
                            require(record['lock_sha256'] == lock_hash, f'Wrong episode lock: {path}')
                            require(record['indices_sha256'] == index_hash, f'Index hash mismatch: {path}')
                            prediction_path = path.with_name(path.stem + '_predictions.npz')
                            require(digest(prediction_path) == record['predictions_sha256'], f'Prediction hash mismatch: {path}')
                            require(max(path.stat().st_mtime, prediction_path.stat().st_mtime) <= completed_at + 1,
                                    f'Prediction changed after main completion: {path}')
                            with np.load(prediction_path, allow_pickle=False) as arrays:
                                require(np.array_equal(arrays['origins'], origins), f'Prediction query mismatch: {path}')
                                truth, prediction, horizons = arrays['truth'], arrays['predictions'], arrays['horizons']
                            expected_horizons = [0] if name in ('Context-GRU-current', 'Frozen GRU-current') else [0, 16, 32, 64]
                            require(horizons.tolist() == expected_horizons, f'Wrong horizons: {path}')
                            require(truth.shape == prediction.shape == (len(origins), len(horizons), 2), f'Wrong array shape: {path}')
                            require(np.isfinite(truth).all() and np.isfinite(prediction).all(), f'Nonfinite array: {path}')
                            if reference_truth is None:
                                reference_truth, reference_horizons = truth, horizons.tolist()
                            positions = [reference_horizons.index(h) for h in horizons]
                            require(np.array_equal(truth, reference_truth[:, positions]), f'Unmatched truth across methods: {path}')
                            require(len(record['rows']) == len(horizons), f'Metric/horizon count mismatch: {path}')
                            for index, (h, row) in enumerate(zip(horizons, record['rows'])):
                                required = dict(protocol=protocol, session_id=sid, seed=seed, method=name,
                                                context_seconds=seconds, context_style=style, context_repeat=repeat,
                                                query_split='test', analysis_only=False, horizon_steps=int(h), horizon_ms=int(h) * 4)
                                require(all(row[k] == v for k, v in required.items()), f'Metric metadata mismatch: {path}')
                                require(int(row['num_samples']) == len(origins), f'Metric sample count mismatch: {path}')
                                target = truth[:, index].astype(np.float64)
                                estimate = prediction[:, index].astype(np.float64)
                                denominator = np.square(target - target.mean(axis=0)).sum(axis=0)
                                numerator = np.square(target - estimate).sum(axis=0)
                                require(np.all(denominator > 0), f'Constant target needs explicit metric review: {path}')
                                r2 = 1 - numerator / denominator
                                scales = np.asarray(provenance['normalization']['velocity_std'])
                                rmse_axes = np.sqrt(numerator / len(origins)) * scales
                                centered_target = target - target.mean(axis=0)
                                centered_estimate = estimate - estimate.mean(axis=0)
                                target_sd, estimate_sd = target.std(axis=0) * scales, estimate.std(axis=0) * scales
                                correlation = np.full(2, np.nan)
                                for axis in range(2):
                                    if target_sd[axis] > 1e-12 and estimate_sd[axis] > 1e-12:
                                        correlation[axis] = np.sum(centered_target[:, axis] * centered_estimate[:, axis]) / np.sqrt(
                                            np.sum(centered_target[:, axis] ** 2) * np.sum(centered_estimate[:, axis] ** 2))
                                finite_correlation = correlation[np.isfinite(correlation)]
                                actual = np.array([np.nan if row[k] is None else row[k] for k in METRICS])
                                recomputed = np.array([r2[0], r2[1], r2.mean(), rmse_axes[0], rmse_axes[1],
                                                        np.sqrt(np.mean(rmse_axes ** 2)), correlation[0], correlation[1],
                                                        finite_correlation.mean() if len(finite_correlation) else np.nan])
                                difference = float(np.max(np.abs(actual[:3] - recomputed[:3])))
                                maximum_metric_difference = max(maximum_metric_difference, difference)
                                require(np.allclose(actual, recomputed, rtol=2e-6, atol=2e-6, equal_nan=True),
                                        f'Physical metrics do not match saved arrays: {path}')
                                key = metric_key(row)
                                require(key not in expected_rows, f'Duplicate metric key: {key}')
                                expected_rows[key] = actual
                            expected_coefficients[key[:-1]] = coefficient_digest(record['coefficients'])
                            prediction_files += 1
                        conditions += 1
            print(f'Audited predictions {protocol} seed={seed} {sid}; conditions={conditions}', flush=True)

    seen = set()
    with (output / 'phaseC_runs_long.csv').open() as handle:
        for row in csv.DictReader(handle):
            key = metric_key(row)
            require(key in expected_rows and key not in seen, f'Unexpected/duplicate CSV row: {key}')
            require(np.allclose([float(row[k]) if row[k] else np.nan for k in METRICS], expected_rows[key],
                                rtol=1e-12, atol=1e-12, equal_nan=True),
                    f'CSV differs from saved prediction metrics: {key}')
            seen.add(key)
    require(seen == set(expected_rows), 'CSV does not cover every saved prediction metric')
    require(marker['rows'] == len(seen), 'Main marker row count is incorrect')
    require(len(list((output / 'final_episodes').glob('seed*/*/*/indices.npz'))) == conditions,
            'Unexpected episode directories outside the locked campaign')
    coefficients = read(output / 'context_F_coefficients.json')
    require(len(coefficients) == prediction_files, 'Coefficient table coverage mismatch')
    seen_coefficients = set()
    for record in coefficients:
        key = metric_key(dict(record, horizon_ms=0))[:-1]
        require(key not in seen_coefficients and key in expected_coefficients, f'Unexpected/duplicate coefficient row: {key}')
        require(coefficient_digest(record) == expected_coefficients[key], f'Coefficient table differs from prediction record: {key}')
        seen_coefficients.add(key)
    require(seen_coefficients == set(expected_coefficients), 'Missing coefficient rows')
    return dict(status='passed', protocol=protocol, conditions=conditions, prediction_files=prediction_files,
                metric_rows=len(seen), seeds=spec['seeds'], test_sessions=sessions,
                maximum_r2_absolute_difference=maximum_metric_difference,
                checks=['locked_and_original_hashes', 'all_declared_conditions_and_methods', 'shared_query_and_truth',
                        'context_budget_and_recorded_raw_support', 'prediction_and_index_hashes',
                        'finite_arrays', 'independent_r2_rmse_correlation_recomputation',
                        'long_csv_and_coefficients_match_prediction_records'],
                model_lock_sha256=lock_hash, main_marker_sha256=digest(marker_path),
                auditor_sha256=digest(Path(__file__).resolve()),
                completed_at=dt.datetime.now(dt.timezone.utc).isoformat())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('outputs/reaching/phaseC'))
    parser.add_argument('--protocol', choices=('chronological', 'time_stratified'), required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve(), args.protocol)
    destination = args.root / args.protocol / 'PREDICTION_INTEGRITY_AUDIT.json'
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(destination)
    print(json.dumps(result, indent=2), flush=True)
