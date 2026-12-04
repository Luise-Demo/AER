"""Bounded CPU workers and manifest-owned completion; never auto-score during fits."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback

from src.body.data.reaching_aer_benchmark.contracts import digest, seal, timestamp, verify_seal, write_json
from .workflow import fit_scope


def worker(root: str, job: dict) -> dict:
    directory = Path(root)/'runs/core'/job['id']
    directory.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    write_json(directory/'status.json', dict(status='running', job=job, at_utc=timestamp(), pid=os.getpid()))
    with (directory/'run.log').open('a', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            result = fit_scope(Path(root), job, 'cpu')
            status = dict(status='completed', job=job, at_utc=timestamp(), elapsed_s=time.perf_counter()-start,
                          exitcode=0, checkpoints=result['checkpoints'])
        except Exception as e:
            traceback.print_exc()
            status = dict(status='failed', job=job, at_utc=timestamp(), elapsed_s=time.perf_counter()-start,
                          exitcode=1, error=repr(e))
    write_json(directory/'status.json', status)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not os.environ.get('TMUX') or not 1 <= args.workers <= 4:
        raise RuntimeError('Run inside tmux with 1-4 workers')
    verify_seal(args.root/'locks/CORE_TRAINING_LOCK.json', 'training')
    jobs = json.loads((args.root/'manifests/core_jobs.json').read_text())
    statuses = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        pending = {pool.submit(worker, str(args.root), job): job for job in jobs}
        for future in as_completed(pending):
            status = future.result()
            statuses.append(status)
            write_json(args.root/'runs/core_progress.json', dict(total=len(jobs), finished=len(statuses),
                completed=sum(s['status']=='completed' for s in statuses),
                failed=sum(s['status']=='failed' for s in statuses), at_utc=timestamp()))
            print(json.dumps(dict(id=status['job']['id'], scope=status['job']['scope'],
                                  seed=status['job']['seed'], status=status['status'])), flush=True)
    if any(s['status']!='completed' for s in statuses):
        raise RuntimeError('One or more core jobs failed; model lock not created')
    files = [args.root/'locks/CORE_TRAINING_LOCK.json', args.root/'manifests/core_jobs.json']
    for job in jobs:
        p = args.root/'runs/core'/job['id']
        files += [p/'scope_complete.json', p/'normalization.json', p/'base/best.pt']
        for kind in job['adapters']:
            files.append(p/kind/'best.pt')
        if 'aer' in job['adapters']:
            files.append(p/'aer/code_bank.pt')
    seal(args.root/'locks/CORE_FINAL_MODEL_LOCK.json', 'final_model', files,
         both_cross_directions_locked=True, outer_test_behavior_scores_read=False,
         scope='A_B_C_only_external_models_separately_locked')


if __name__=='__main__':
    main()
