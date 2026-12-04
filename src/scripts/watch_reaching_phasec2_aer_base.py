"""Run the CPU independent audit after the base GPU queue, without GPU polling."""
from pathlib import Path
import subprocess
import sys
import time
from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    state_path = root / 'queues/aer_base_screen_v2/gpu_waiter_state.json'
    while True:
        state = read_json(state_path)
        if state.get('status') == 'failed':
            raise RuntimeError('Base AER GPU queue failed; retain its log and repair before proceeding')
        if state.get('status') == 'completed':
            assert state['returncode'] == 0
            break
        time.sleep(1800)
    with (root / 'logs/aer_base_independent_audit_v1.log').open('a') as output:
        subprocess.run([sys.executable, '-u', '-m', 'src.scripts.audit_reaching_phasec2_aer_base'],
                       stdout=output, stderr=subprocess.STDOUT, check=True)
    audit = root / 'AER_BASE_INDEPENDENT_VERIFICATION.json'
    assert read_json(audit)['status'] == 'passed'
    write_json(root / 'AER_BASE_READY_FOR_REVIEW.json', dict(status='ready_for_review', at=timestamp(),
        audit_sha256=digest(audit), selection_sha256=digest(root / 'AER_BASE_SCREEN_SELECTION.json'),
        next_required='inspect the actual registered gate, then implement only eligible combinations'))
    print('AER base screen and independent audit completed; review gate before building combinations', flush=True)


if __name__ == '__main__':
    main()
