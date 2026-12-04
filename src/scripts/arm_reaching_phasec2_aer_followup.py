"""Seal post-gate contracts and acquire an idle server GPU at30-minute intervals."""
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
    modules = ['tests.test_reaching_phasec2_aer_extended', 'tests.test_reaching_phasec2_aer_operator_gradients',
               'tests.test_reaching_phasec2_mechanism', 'tests.test_reaching_phasec2_capture_mechanism',
               'tests.test_reaching_phasec2_representation_statistics']
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromName(name) for name in modules))
    if not result.wasSuccessful() or result.testsRun != 9:
        raise RuntimeError('All9 new post-gate/diagnostic tests must pass')
    files = [Path(name).resolve() for name in (
        'src/body/models/reaching_phasec2_aer_extended.py',
        'src/body/trainers/reaching_phasec2_aer_extended_contract.py',
        'src/body/trainers/run_reaching_phasec2_aer_followup.py',
        'src/body/evaluation/reaching_phasec2_capture_mechanism.py',
        'src/body/evaluation/reaching_phasec2_mechanism.py',
        'src/body/evaluation/reaching_phasec2_benchmark.py',
        'src/body/evaluation/run_reaching_phasec2_current_benchmark.py',
        'src/body/evaluation/reaching_phasec2_representation_statistics.py',
        'src/body/evaluation/reaching_phasec2_current_statistics.py',
        'src/body/evaluation/run_reaching_phasec2_representation.py',
        'src/scripts/audit_reaching_phasec2_aer_factorial.py',
        'src/scripts/arm_reaching_phasec2_aer_followup.py')]
    files.extend(Path(name.replace('.', '/')+'.py').resolve() for name in modules)
    for name in ('AER_BASE_CPU_VERIFICATION_V2.json', 'AER_FOLLOWUP_PLAN_CPU_VERIFICATION.json',
                 'AER_BASE_SCREEN_SELECTION.json', 'AER_BASE_INDEPENDENT_VERIFICATION.json'):
        record = read_json(root / name)
        verify_hashes(record['artifact_hashes'])
        if 'checkpoint_hashes' in record:
            verify_hashes(record['checkpoint_hashes'])
        files.append(root / name)
    files.append(root / 'AER_BASE_REVIEW.md')
    hashes = {str(path): digest(path) for path in files}
    proof = root / 'AER_EXTENDED_CPU_VERIFICATION.json'
    if proof.exists():
        assert read_json(proof)['artifact_hashes'] == hashes
    else:
        write_json(proof, dict(status='passed', at=timestamp(), tests_run=9, artifact_hashes=hashes,
            actual_component_gate_reviewed=True, source_base_code_unchanged=True))
    hashes[str(proof)] = digest(proof)
    queue = root / 'queues/aer_followup_v1'
    ready = queue / 'FORMAL_RUN_READY.json'
    if ready.exists():
        verify_hashes(read_json(ready)['artifact_hashes'])
    else:
        write_json(ready, dict(tests_passed=True, created_at=timestamp(), artifact_hashes=hashes,
            cwd=str(Path.cwd().resolve()), idle_poll_seconds=1800, progress_poll_seconds=1800,
            command=[sys.executable, '-u', '-m', 'src.body.trainers.run_reaching_phasec2_aer_followup'],
            scope='450 retained fits including30 reused; current lock, paired GPU timing/current factorial/representation'))
    previous = read_json(root / 'queues/aer_base_screen_v2/gpu_waiter_state.json')
    assert previous['status'] == 'completed' and previous['returncode'] == 0
    first = max(time.time(), dt.datetime.fromisoformat(previous['checked_at']).timestamp()+1800)
    first_at = dt.datetime.fromtimestamp(first, dt.timezone.utc).isoformat()
    print(f'Extended AER sealed; first idle check at{first_at}', flush=True)
    subprocess.run([sys.executable, '-u', '-m', 'src.scripts.wait_phasec_gpu', '--root', str(queue),
                    '--first-query-at', first_at], check=True)


if __name__ == '__main__':
    main()
