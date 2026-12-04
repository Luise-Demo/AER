"""Seal base-screen tests and wait for an idle server GPU at 30-minute intervals."""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import subprocess
import sys
import time
import unittest

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromName(name)
        for name in ('tests.test_reaching_phasec2_aer', 'tests.test_reaching_phasec2_selection')])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun != 11:
        raise RuntimeError('All eleven AER operator and selection tests must pass')
    verify_hashes(read_json(root / 'PHASEC2_PROTOCOL_LOCK.json')['artifact_hashes'])
    verify_hashes(read_json(root / 'PART_A_REPORT_COMPLETED.json')['artifact_hashes'])
    verify_hashes(read_json(root / 'PHASEC2_PROVENANCE_AUDIT.json')['artifact_hashes'])
    files = ['configs/reaching/phaseC2_part_b.yaml', 'src/body/models/reaching_phasec2_aer.py',
        'src/body/trainers/reaching_phasec2_aer.py', 'src/body/trainers/run_reaching_phasec2_aer_screen.py',
        'src/body/evaluation/reaching_phasec2_selection.py', 'tests/test_reaching_phasec2_aer.py',
        'tests/test_reaching_phasec2_selection.py', 'src/scripts/arm_reaching_phasec2_aer_screen.py',
        'src/body/trainers/reaching_phasec1_encoder.py', 'src/body/trainers/reaching_phasec1.py',
        'src/body/trainers/reaching_phasec2_e1.py', 'src/body/models/reaching_context_adaptation.py',
        'src/body/trainers/reaching_phasec.py', 'src/scripts/wait_phasec_gpu.py']
    hashes = {str(Path(p).resolve()): digest(Path(p)) for p in files}
    for name in ('PART_A_REVIEW.md', 'AER_EXECUTION_PROTOCOL.md', 'PHASEC2_PROTOCOL_LOCK.json',
                 'PHASEC2_PROVENANCE_AUDIT.json', 'PART_A_REPORT_COMPLETED.json'):
        hashes[str(root / name)] = digest(root / name)
    proof = root / 'AER_BASE_CPU_VERIFICATION_V2.json'
    if proof.exists():
        if read_json(proof)['artifact_hashes'] != hashes:
            raise RuntimeError('Preserve the prior CPU proof after code changes')
    else:
        write_json(proof, dict(status='passed', at=timestamp(), tests_run=11, artifact_hashes=hashes))
    hashes[str(proof)] = digest(proof)
    queue = root / 'queues/aer_base_screen_v2'
    ready = queue / 'FORMAL_RUN_READY.json'
    if ready.exists():
        verify_hashes(read_json(ready)['artifact_hashes'])
    else:
        write_json(ready, dict(tests_passed=True, created_at=timestamp(), artifact_hashes=hashes,
            cwd=str(Path.cwd().resolve()), idle_poll_seconds=1800, progress_poll_seconds=1800,
            command=[sys.executable, '-u', '-m', 'src.body.trainers.run_reaching_phasec2_aer_screen'],
            scope='78 seed0 current-only AER base fits; no fold-test scores and no combination models'))
    previous = read_json(root / 'queues/partA_representation_v1/gpu_waiter_state.json')
    first = max(time.time(), dt.datetime.fromisoformat(previous['checked_at']).timestamp()+1800)
    first_at = dt.datetime.fromtimestamp(first, dt.timezone.utc).isoformat()
    print(f'AER base screen sealed; first idle GPU check at {first_at}', flush=True)
    subprocess.run([sys.executable, '-u', '-m', 'src.scripts.wait_phasec_gpu', '--root', str(queue),
                    '--first-query-at', first_at], check=True)


if __name__ == '__main__':
    main()
