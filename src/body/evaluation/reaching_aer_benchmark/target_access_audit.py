"""Independently reconcile neural prediction ledgers with registered budgets."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

from src.body.data.reaching_aer_benchmark.contracts import assert_contained, digest, timestamp, write_json


def expected_context(start, seconds):
    return [[start + offset, start + min(seconds, offset + 4)] for offset in range(0, seconds, 4)]


def check_entries(entries, job, data, group, model_locked_at):
    if group not in ('core', 'external'):
        raise ValueError('Unknown neural prediction group')
    references = {}
    for sid in job['train']:
        animal = data[sid]['animal']
        if animal not in references:
            references[animal] = sid
    reference_ids = list(references.values()) if group == 'core' else job['train'][:1]
    expected_order = [(sid, 'context', bounds) for sid in reference_ids
        for bounds in expected_context(data[sid]['metadata']['recording_start_s'], 32)]
    query_purpose = 'frozen_query_inference' if group == 'core' else 'frozen_external_query'
    for sid in job['test']:
        meta = data[sid]['metadata']
        start, stop = meta['recording_start_s'], meta['recording_end_s']
        expected_order.extend((sid, 'context', bounds) for seconds in (30, 60)
                              for bounds in expected_context(start, seconds))
        expected_order.append((sid, query_purpose, [start + 60, stop]))
    if len(entries) != len(expected_order):
        raise AssertionError('Missing/extra neural ledger entries: ' + job['id'])
    for row, (sid, purpose, allowed) in zip(entries, expected_order):
        expected_role = 'test' if sid in job['test'] else ('train' if group == 'core' else 'source')
        if (row['session'] != sid or row['scope'] != job['scope'] or row['role'] != expected_role
                or row['kind'] != 'neural' or row['purpose'] != purpose):
            raise PermissionError('Neural access identity/order/kind mismatch')
        if row['at_utc'] < model_locked_at:
            raise PermissionError('Prediction access preceded final model lock')
        np.testing.assert_allclose(row['permitted_s'], allowed, rtol=0, atol=1e-9)
        assert_contained(np.asarray([row['interval_s']]), tuple(allowed))
    return dict(job_id=job['id'], group=group, entries=len(entries),
        target_sessions=len(job['test']), source_reference_sessions=len(reference_ids),
        target_context_entries=23 * len(job['test']), target_query_entries=len(job['test']))


def audit(root: Path):
    data = {row['session']: row for row in json.loads((root/'manifests/data_qc.json').read_text())}
    rows, fingerprints = [], {}
    for group, directory, marker_dir, lock in [
        ('core', 'prediction_access', 'prediction_complete', 'CORE_FINAL_MODEL_LOCK'),
        ('external', 'external_prediction_access', 'external_prediction_complete', 'EXTERNAL_FINAL_MODEL_LOCK')]:
        jobs = json.loads((root/'manifests'/f'{group}_jobs.json').read_text())
        locked_at = json.loads((root/'locks'/f'{lock}.json').read_text())['at_utc']
        paths = sorted((root/'runs'/directory).glob('*.jsonl'))
        if {path.stem for path in paths} != {job['id'] for job in jobs}:
            raise AssertionError('Prediction ledger job coverage is incomplete')
        for job in jobs:
            marker = json.loads((root/'runs'/marker_dir/f'{job["id"]}.json').read_text())
            if marker['status'] != 'completed' or marker['job'] != job:
                raise AssertionError('Incomplete or mismatched prediction job')
            path = root/'runs'/directory/f'{job["id"]}.jsonl'
            entries = [json.loads(line) for line in path.read_text().splitlines()]
            rows.append(check_entries(entries, job, data, group, locked_at))
            fingerprints[str(path)] = digest(path)
    result = dict(status='passed', at_utc=timestamp(), jobs=rows,
        job_counts=dict(Counter(row['group'] for row in rows)),
        total_entries=sum(row['entries'] for row in rows), ledger_sha256=fingerprints,
        interpretation='Application access logs reconcile with source32s, target30/60s and post60s frozen query; no behavior entries in these prediction ledgers',
        limitation='This verifies registered application reads, not an OS sandbox or timestamp metadata probes')
    write_json(root/'report/TARGET_ACCESS_AUDIT.json', result)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    result = audit(parser.parse_args().root)
    print(json.dumps({key: result[key] for key in ('status', 'job_counts', 'total_entries')}))
