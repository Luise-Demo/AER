"""Whole-task source cost, including archived interrupted attempts and loading."""
from collections import Counter
import json
import math
from pathlib import Path

from src.body.data.reaching_aer_benchmark.contracts import digest, write_json


def summarize_attempts(jobs, completed, interrupted):
    by_id = {job['id']: job for job in jobs}
    if len(by_id) != len(jobs):
        raise ValueError('Duplicate registered source job')
    if Counter(row['job']['id'] for row in completed) != Counter(by_id.keys()):
        raise ValueError('Completed source coverage differs from registered jobs')
    if any(row['status'] != 'completed' for row in completed):
        raise ValueError('Source training is incomplete')
    if any(row['status'] != 'interrupted_for_cpu_reassignment' for row in interrupted):
        raise ValueError('Unexpected archived attempt status')
    rows = []
    for row in [*completed, *interrupted]:
        if row['job'] != by_id.get(row['job']['id']):
            raise ValueError('Source attempt identity mismatch')
        if row['status'] not in ('completed', 'interrupted_for_cpu_reassignment'):
            raise ValueError('Unexpected source attempt status')
        if not math.isfinite(row['elapsed_s']) or row['elapsed_s'] < 0:
            raise ValueError('Negative measured source time')
    for job in jobs:
        done = next(row for row in completed if row['job']['id'] == job['id'])
        prior = [row for row in interrupted if row['job']['id'] == job['id']]
        rows.append(dict(job_id=job['id'], scope=job['scope'], seed=job['seed'],
            final_attempt_seconds=done['elapsed_s'],
            archived_attempt_seconds=sum(row['elapsed_s'] for row in prior),
            whole_task_occupied_seconds=done['elapsed_s'] + sum(row['elapsed_s'] for row in prior),
            archived_attempts=len(prior)))
    return rows


def collect(root: Path):
    jobs = json.loads((root/'manifests/core_jobs.json').read_text())
    paths = [root/'runs/core'/job['id']/'status.json' for job in jobs]
    archives = sorted((root/'runs/postprocess_workers').glob('interrupted_core_*/status.json'))
    completed = [json.loads(path.read_text()) for path in paths]
    interrupted = [json.loads(path.read_text()) for path in archives]
    rows = summarize_attempts(jobs, completed, interrupted)
    grouped = {(row['scope'], row['seed']): row for row in rows}
    comparisons = []
    for fold in range(5):
        for seed in (0, 1, 2):
            specialist = sum(grouped[f'C/{fold}/specialist_{animal}', seed]['whole_task_occupied_seconds']
                             for animal in ('indy', 'loco'))
            for budget in ('fixed_total', 'fixed_per_animal'):
                for design in ('shared_joint', 'animal_input_joint'):
                    joint = grouped[f'C/{fold}/{budget}/{design}', seed]['whole_task_occupied_seconds']
                    comparisons.append(dict(fold=fold, seed=seed, budget=budget, design=design,
                        two_specialists_seconds=specialist, one_joint_seconds=joint,
                        joint_over_two_specialists=joint/specialist))
    result = dict(scope='A/B/C source training, whole tasks with every archived interrupted attempt',
        stage_scope='All stages assigned to each task; C always includes base and AER',
        measured_time='Occupied worker wall time, including data loading, validation and interrupted work',
        phase_time='Original phase elapsed times retain resumed checkpoint timing; they can omit unsaved replay',
        device='CPU; no model-specific GPU memory or GPU latency measured',
        concurrency='2 threads per worker; concurrency changed from 4 core + up to8 external to12 core',
        attribution='Whole-task timing cannot be split exactly into base/AER/loading; original stage timings remain separate',
        source_status_sha256={str(path): digest(path) for path in paths + archives},
        total_worker_hours=sum(row['whole_task_occupied_seconds'] for row in rows)/3600,
        tasks=rows, joint_vs_two_specialists=comparisons)
    write_json(root/'tables/occupied_source_training_costs.json', result)
    import pandas as pd
    pd.DataFrame(rows).to_csv(root/'tables/occupied_source_training_costs.csv', index=False)
    pd.DataFrame(comparisons).to_csv(root/'tables/joint_occupied_training_costs.csv', index=False)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    print(json.dumps(collect(parser.parse_args().root), ensure_ascii=False))
