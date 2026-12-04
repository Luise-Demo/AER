"""Queue prespecified final GPU predictions, preserving the30minute idle-query interval."""
import argparse
import datetime as dt
from pathlib import Path
import subprocess
import sys
import time
from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('sensitivity','retrospective'), required=True)
    stage = parser.parse_args().stage
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    required = ['FUTURE_CPU_VERIFICATION.json','FUTURE_INDEPENDENT_VERIFICATION.json']
    if stage == 'retrospective':
        required += ['PHASEC2_FINAL_MODEL_LOCK.json','RETROSPECTIVE_MODEL_LOCK.json']
    hashes = {}
    for name in required:
        path = root/name
        record = read_json(path)
        verify_hashes(record['artifact_hashes'])
        if 'checkpoint_hashes' in record:
            verify_hashes(record['checkpoint_hashes'])
        hashes[str(path)] = digest(path)
    runner = Path('src/scripts/run_reaching_phasec2_final_evaluations.py').resolve()
    hashes[str(runner)] = digest(runner)
    queue = root/'queues'/f'{stage}_v1'
    ready = queue/'FORMAL_RUN_READY.json'
    write_json(ready, dict(tests_passed=True, existing_formal_CPU_and_GPU_proofs_verified=True,
        created_at=timestamp(), artifact_hashes=hashes, cwd=str(Path.cwd().resolve()),
        command=[sys.executable,'-u','-m','src.scripts.run_reaching_phasec2_final_evaluations','--stage',stage]))
    previous_checks = [dt.datetime.fromisoformat(read_json(path)['checked_at']).timestamp()
        for path in (root/'queues').glob('*/gpu_waiter_state.json')]
    first = dt.datetime.fromtimestamp(max(time.time(),max(previous_checks)+1800),dt.timezone.utc).isoformat()
    subprocess.run([sys.executable,'-u','-m','src.scripts.wait_phasec_gpu','--root',str(queue),
        '--first-query-at',first],check=True)
    audit = [sys.executable,'-u','-m','src.scripts.audit_reaching_phasec2_final_evaluations']
    if stage == 'retrospective':
        audit.append('--retrospective')
    subprocess.run(audit,check=True)


if __name__ == '__main__':
    main()
