"""Wait for E training to finish before querying a GPU for the locked diagnostics."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.evaluation.run_reaching_phasec1_encoder_diagnostics import require_B_training
from src.body.trainers.reaching_phasec1 import timestamp


def check_hashes(hashes: dict) -> None:
    for path, expected in hashes.items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f'E diagnostic ready artifact changed: {path}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--proof', default='CPU_E_DIAGNOSTIC_VERIFICATION.v1.json')
    parser.add_argument('--queue-name', default='partB_diagnostics_v1')
    args = parser.parse_args()
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    if Path(args.queue_name).name != args.queue_name or args.queue_name in ('.', '..'):
        raise ValueError('One plain queue directory name is required')
    queue = root / 'queues' / args.queue_name
    queue.mkdir(parents=True, exist_ok=True)
    lock = (queue / 'dependency_watcher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    proof = read_json(root / args.proof)
    if proof['status'] != 'passed' or proof['tests_run'] != 8:
        raise RuntimeError('Eight E diagnostic contract tests must pass')
    hashes = dict(proof['artifact_hashes'])
    hashes[str(root / args.proof)] = digest(root / args.proof)
    check_hashes(hashes)
    state_path = queue / 'dependency_state.json'
    manifest = queue / 'DEPENDENCY_WAIT_READY.json'
    contract = dict(artifact_hashes=hashes, dependency_poll_seconds=1200, gpu_poll_seconds=1800,
                    training_marker=str(root / 'PART_B_TRAINING_COMPLETED.json'))
    if manifest.exists():
        if read_json(manifest) != contract:
            raise RuntimeError('Existing E dependency watcher changed')
    else:
        write_json(manifest, contract)
    write_json(state_path, dict(status='waiting_for_E_training', at=timestamp(),
                               dependency_poll_seconds=1200, gpu_queries_before_training_complete=False))
    print('Waiting for all E training; dependency checks every 1200 s; no GPU query before completion.', flush=True)
    training_state = root / 'queues/partB_training_v1/gpu_waiter_state.json'
    while True:
        state = read_json(training_state) if training_state.exists() else {}
        if state.get('status') == 'failed':
            write_json(state_path, dict(status='upstream_E_training_failed', at=timestamp(), details=state))
            raise RuntimeError('E training failed; preserve results and recover before diagnostics')
        if state.get('status') == 'completed' and (root / 'PART_B_TRAINING_COMPLETED.json').exists():
            break
        time.sleep(1200)
    check_hashes(hashes)
    completed = require_B_training(root)
    hashes.update(completed['checkpoint_hashes'])
    for path in (root / 'PART_B_TRAINING_COMPLETED.json', root / 'PART_B_SHORTLIST.json', root / 'e_adapter_v2_runs.csv'):
        hashes[str(path)] = digest(path)
    check_hashes(hashes)
    ready = dict(tests_passed=True, cwd=str(Path.cwd().resolve()), artifact_hashes=hashes,
        command=['bash', str(Path('src/scripts/run_reaching_phasec1_part_b_diagnostics.sh').resolve())],
        created_at=timestamp(), scope='E representation and decoder diagnostics; Part B figures/report and final E lock only')
    ready_path = queue / 'FORMAL_RUN_READY.json'
    if ready_path.exists():
        if read_json(ready_path)['artifact_hashes'] != hashes:
            raise RuntimeError('Existing E diagnostic formal readiness changed')
    else:
        write_json(ready_path, ready)
    first = dt.datetime.fromtimestamp(max(time.time(), dt.datetime.fromisoformat(state['checked_at']).timestamp() + 1800), dt.timezone.utc).isoformat()
    write_json(state_path, dict(status='gpu_queue_ready', at=timestamp(), first_gpu_query_at=first))
    result = subprocess.run([sys.executable, 'src/scripts/wait_phasec_gpu.py', '--root', str(queue), '--first-query-at', first])
    final = read_json(queue / 'gpu_waiter_state.json')
    if result.returncode or final['status'] != 'completed' or not (root / 'E_ADAPTER_V2_SELECTION.json').exists():
        raise RuntimeError(f'E diagnostic campaign failed: {final}')
    write_json(state_path, dict(status='E_diagnostics_and_lock_completed', at=timestamp(),
                               E_lock_sha256=digest(root / 'E_ADAPTER_V2_SELECTION.json')))


if __name__ == '__main__':
    main()
