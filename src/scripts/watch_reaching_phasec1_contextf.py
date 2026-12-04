"""Launch frozen-E flow adaptation only after complete new basis construction."""
from __future__ import annotations
import datetime as dt
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    queue = root / 'queues/partC_contextf_v2'
    queue.mkdir(parents=True, exist_ok=True)
    lock = (queue / 'dependency_watcher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    proof = root / 'CPU_CONTEXT_F_VERIFICATION.v2.json'
    record = read_json(proof)
    if record['status'] != 'passed' or record['tests_run'] != 11:
        raise RuntimeError('All eleven Context-F contracts must pass')
    hashes = dict(record['artifact_hashes'])
    for p in (proof, Path(__file__).resolve(), Path('src/scripts/wait_phasec_gpu.py').resolve()):
        hashes[str(p)] = digest(p)
    verify_hashes(hashes)
    contract = dict(artifact_hashes=hashes, dependency_poll_seconds=1200, gpu_poll_seconds=1800)
    ready = queue / 'DEPENDENCY_WAIT_READY.json'
    if ready.exists() and read_json(ready) != contract:
        raise RuntimeError('Existing Context-F watcher contract changed')
    write_json(ready, contract)
    state_path = queue / 'dependency_state.json'
    write_json(state_path, dict(status='waiting_for_new_F_bases', at=timestamp(),
                               dependency_poll_seconds=1200, gpu_queries_before_basis_complete=False))
    print('Waiting for all 18 fold/seed/track basis constructions; checking every 1200 s.', flush=True)
    while True:
        upstream = root / 'queues/partC_basis_v2/gpu_waiter_state.json'
        state = read_json(upstream) if upstream.exists() else {}
        if state.get('status') == 'failed':
            write_json(state_path, dict(status='upstream_basis_failed', at=timestamp(), upstream=state))
            raise RuntimeError('New F basis stage failed; retain outputs for diagnosis')
        if state.get('status') == 'completed' and (root / 'PART_C_BASIS_COMPLETED.json').exists():
            break
        time.sleep(1200)
    verify_hashes(hashes)
    completed = read_json(root / 'PART_C_BASIS_COMPLETED.json')
    verify_hashes(completed['artifact_hashes'])
    for marker_path in completed['artifact_hashes']:
        marker = read_json(Path(marker_path))
        verify_hashes(marker['artifact_hashes'])
        hashes.update(marker['artifact_hashes'])
        hashes[marker_path] = digest(Path(marker_path))
    for p in (root / 'PART_C_BASIS_COMPLETED.json', root / 'F_BASIS_MAIN_SELECTION.json', root / 'F_BASIS_CROSS_SELECTION.json'):
        hashes[str(p)] = digest(p)
    write_json(queue / 'FORMAL_RUN_READY.json', dict(tests_passed=True, artifact_hashes=hashes,
        at=timestamp(), cwd=str(Path.cwd().resolve()),
        command=['bash', str(Path('src/scripts/run_reaching_phasec1_contextf.sh').resolve())]))
    first = dt.datetime.fromtimestamp(max(time.time(), dt.datetime.fromisoformat(state['checked_at']).timestamp()+1800),
                                      dt.timezone.utc).isoformat()
    write_json(state_path, dict(status='waiting_for_idle_GPU', at=timestamp(), first_gpu_query_at=first))
    result = subprocess.run([sys.executable, 'src/scripts/wait_phasec_gpu.py', '--root', str(queue), '--first-query-at', first])
    final = read_json(queue / 'gpu_waiter_state.json')
    if result.returncode or final['status'] != 'completed' or not (root / 'PART_C_ADAPTATION_COMPLETED.json').exists():
        raise RuntimeError(f'Context-F campaign incomplete: {final}')
    write_json(state_path, dict(status='Context_F_and_matched_GRU_completed', at=timestamp()))


if __name__ == '__main__':
    main()
