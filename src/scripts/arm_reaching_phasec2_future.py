"""Seal reviewed future execution and wait30minutes between GPU idle checks."""
from __future__ import annotations

import datetime as dt
from pathlib import Path
import subprocess
import sys
import time

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    previous = read_json(root / 'queues/aer_followup_v1/gpu_waiter_state.json')
    assert previous['status'] == 'completed' and previous['returncode'] == 0
    subprocess.run([sys.executable, '-m', 'src.scripts.verify_reaching_phasec2_future_cpu', '--seal'], check=True)
    proof = root / 'FUTURE_CPU_VERIFICATION.json'
    saved = read_json(proof)
    assert saved['status'] == 'passed' and saved['sealed']
    verify_hashes(saved['artifact_hashes'])
    hashes = dict(saved['artifact_hashes'])
    hashes[str(proof)] = digest(proof)
    hashes[str(Path(__file__).resolve())] = digest(Path(__file__))
    queue = root / 'queues/future_v1'
    ready = queue / 'FORMAL_RUN_READY.json'
    if ready.exists():
        verify_hashes(read_json(ready)['artifact_hashes'])
    else:
        write_json(ready, dict(tests_passed=True, created_at=timestamp(), artifact_hashes=hashes,
            cwd=str(Path.cwd().resolve()), idle_poll_seconds=1800, progress_poll_seconds=1800,
            command=[sys.executable, '-u', '-m', 'src.body.trainers.run_reaching_phasec2_future', '--stage', 'all'],
            scope='new LDF3 sources/9 AER fits;36 paired basis builds;81 future fits;locked GPU timing/predictions'))
    first = max(time.time(), dt.datetime.fromisoformat(previous['checked_at']).timestamp()+1800)
    first_at = dt.datetime.fromtimestamp(first, dt.timezone.utc).isoformat()
    subprocess.run([sys.executable, '-u', '-m', 'src.scripts.wait_phasec_gpu', '--root', str(queue),
                    '--first-query-at', first_at], check=True)


if __name__ == '__main__':
    main()
