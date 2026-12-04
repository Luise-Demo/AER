"""Continue Part A audits and guarded GPU extraction after its training queue exits."""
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
    queue = root / 'queues/partA_v1'
    destination = root / 'queues/partA_representation_v1'
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromName(name)
        for name in ('tests.test_reaching_phasec2_audit', 'tests.test_reaching_phasec1_probes')])
    results = unittest.TextTestRunner(verbosity=2).run(suite)
    if not results.wasSuccessful() or results.testsRun != 13:
        raise RuntimeError('All independent metric and source-probe CPU tests must pass')
    files = ['src/scripts/audit_reaching_phasec2_part_a.py',
        'src/body/evaluation/run_reaching_phasec2_representation.py',
        'src/body/evaluation/run_reaching_phasec1_diagnostics.py',
        'src/body/evaluation/reaching_phasec1_probes.py',
        'configs/reaching/phaseC1_diagnostics.yaml', 'tests/test_reaching_phasec2_audit.py',
        'tests/test_reaching_phasec1_probes.py',
        '/home/liudemao/work project/third_party/latent_validation/validate_latent_bundle.py']
    hashes = {str(Path(p).resolve()): digest(Path(p)) for p in files}
    proof = root / 'PART_A_DIAGNOSTIC_CPU_VERIFICATION.json'
    if proof.exists():
        previous = read_json(proof)
        if previous['artifact_hashes'] != hashes:
            raise RuntimeError('Diagnostic code changed after its prior CPU proof')
    else:
        write_json(proof, dict(status='passed', tests_run=13, at=timestamp(), artifact_hashes=hashes))
    write_json(root / 'PART_A_DIAGNOSTIC_WATCHER.json', dict(status='waiting_for_part_a_gpu',
        at=timestamp(), local_progress_poll_seconds=1800, GPU_idle_queries_while_training=False))
    while True:
        state_path = queue / 'gpu_waiter_state.json'
        state = read_json(state_path) if state_path.exists() else {}
        if state.get('status') == 'failed':
            raise RuntimeError('Part A training queue failed; preserve its log and repair before diagnostics')
        if state.get('status') == 'completed':
            if state.get('returncode') != 0 or not (root / 'PART_A_TRAINING_COMPLETED.json').exists():
                raise RuntimeError('Part A queue ended without completed coverage')
            break
        time.sleep(1800)
    verify_hashes(hashes)
    audit_log = root / 'logs/part_a_numerical_audit_v1.log'
    with audit_log.open('a') as handle:
        subprocess.run([sys.executable, '-u', '-m', 'src.scripts.audit_reaching_phasec2_part_a'],
            stdout=handle, stderr=subprocess.STDOUT, check=True)
    if read_json(root / 'PART_A_NUMERICAL_VERIFICATION.json')['status'] != 'passed':
        raise RuntimeError('Part A numerical audit is required')
    hashes.update(read_json(queue / 'FORMAL_RUN_READY.json')['artifact_hashes'])
    for name in ('PART_A_TRAINING_COMPLETED.json', 'PART_A_NUMERICAL_VERIFICATION.json', proof.name):
        hashes[str(root / name)] = digest(root / name)
    hashes.update(read_json(root / 'PART_A_TRAINING_COMPLETED.json')['checkpoint_hashes'])
    ready = destination / 'FORMAL_RUN_READY.json'
    if ready.exists():
        verify_hashes(read_json(ready)['artifact_hashes'])
    else:
        write_json(ready, dict(tests_passed=True, created_at=timestamp(), artifact_hashes=hashes,
            cwd=str(Path.cwd().resolve()), idle_poll_seconds=1800, progress_poll_seconds=1800,
            command=[sys.executable, '-u', '-m', 'src.body.evaluation.run_reaching_phasec2_representation',
                     '--stage', 'partA'], scope='Part A source-relative representations after sealed predictions'))
    first = max(time.time(), dt.datetime.fromisoformat(state['checked_at']).timestamp()+1800)
    first_at = dt.datetime.fromtimestamp(first, dt.timezone.utc).isoformat()
    write_json(root / 'PART_A_DIAGNOSTIC_WATCHER.json', dict(status='armed_representation_queue',
        at=timestamp(), first_gpu_query_at=first_at, numerical_audit='passed'))
    print(f'Part A raw predictions verified; representation queue first GPU check {first_at}', flush=True)
    subprocess.run([sys.executable, '-u', '-m', 'src.scripts.wait_phasec_gpu', '--root', str(destination),
        '--first-query-at', first_at], check=True)
    final = read_json(destination / 'gpu_waiter_state.json')
    if final.get('status') != 'completed' or final.get('returncode') != 0:
        raise RuntimeError('Representation queue failed; inspect preserved formal.log')
    completed = read_json(root / 'PARTA_REPRESENTATION_COMPLETED.json')
    verify_hashes(completed['artifact_hashes'])
    write_json(root / 'PART_A_DIAGNOSTIC_WATCHER.json', dict(status='completed', at=timestamp(),
        numerical_audit='passed', canonical_methods=completed['canonical_methods'],
        next_required='Part A statistics, visual/scientific review; then AER implementation'))
    print('Part A numerical audit and GPU representations completed; scientific review remains', flush=True)


if __name__ == '__main__':
    main()
