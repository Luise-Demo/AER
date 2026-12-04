"""Test and hash-seal the matched-E1 command before the 30-minute GPU waiter."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import unittest

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--queue-name', default='partA_v1')
    args = parser.parse_args()
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    provenance = root / 'PHASEC2_PROVENANCE_AUDIT.json'
    verify_hashes(read_json(provenance)['artifact_hashes'])
    suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_reaching_phasec2_e1')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun != 5:
        raise RuntimeError('All five matched-E1 contracts must pass')
    files = ['configs/reaching/phaseC2_aer.yaml', 'src/body/trainers/reaching_phasec2_e1.py',
        'src/body/trainers/run_reaching_phasec2_part_a.py', 'src/scripts/arm_reaching_phasec2_part_a.py',
        'src/scripts/audit_reaching_phasec2_sources.py', 'tests/test_reaching_phasec2_e1.py',
        'src/body/trainers/reaching_phasec1_encoder.py', 'src/body/trainers/reaching_phasec1.py',
        'src/body/models/reaching_phasec1_encoder.py', 'src/body/models/reaching_context_adaptation.py',
        'src/body/trainers/reaching_phasec.py', 'src/scripts/wait_phasec_gpu.py']
    hashes = {str(Path(p).resolve()): digest(Path(p)) for p in files}
    hashes[str(provenance)] = digest(provenance)
    proof = root / 'PART_A_CPU_VERIFICATION.json'
    if proof.exists():
        record = read_json(proof)
        if record['artifact_hashes'] != hashes:
            raise RuntimeError('Preserve prior proof when code changes')
    else:
        write_json(proof, dict(status='passed', at=timestamp(), tests_run=result.testsRun, artifact_hashes=hashes))
    hashes[str(proof)] = digest(proof)
    queue = root / 'queues' / args.queue_name
    ready = queue / 'FORMAL_RUN_READY.json'
    if ready.exists():
        verify_hashes(read_json(ready)['artifact_hashes'])
        print(f'Reusing armed queue: {queue}', flush=True)
        return
    write_json(ready, dict(tests_passed=True, created_at=timestamp(), cwd=str(Path.cwd().resolve()),
        artifact_hashes=hashes, command=[sys.executable, '-u', '-m', 'src.body.trainers.run_reaching_phasec2_part_a'],
        idle_poll_seconds=1800, progress_poll_seconds=1800,
        scope='Part A only: matched M3/M6 E1 current fits and frozen baselines; all later C.2 stages remain'))
    print(f'Armed verified Part A queue: {queue}', flush=True)


if __name__ == '__main__':
    main()
