"""Audit completed AER results without polling GPU computation."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    destination = root / 'AER_READY_FOR_REVIEW.json'
    if destination.exists():
        verify_hashes(read_json(destination)['artifact_hashes'])
        return
    state_path = root / 'queues/aer_followup_v1/gpu_waiter_state.json'
    while True:
        state = read_json(state_path) if state_path.exists() else {}
        if state.get('status') == 'failed':
            raise RuntimeError('The formal AER followup queue failed; inspect its saved log')
        if (root / 'AER_FACTORIAL_COMPLETED.json').exists():
            if not (root / 'AER_FACTORIAL_INDEPENDENT_VERIFICATION.json').exists():
                with (root / 'logs/aer_factorial_independent_audit_v1.log').open('a') as handle:
                    subprocess.run([sys.executable, '-u', '-m', 'src.scripts.audit_reaching_phasec2_aer_factorial'],
                                   stdout=handle, stderr=subprocess.STDOUT, check=True)
            if not (root / 'AER_CURRENT_STATISTICS.json').exists():
                with (root / 'logs/aer_current_statistics_v1.log').open('a') as handle:
                    subprocess.run([sys.executable, '-u', '-m', 'src.body.evaluation.reaching_phasec2_current_statistics'],
                                   stdout=handle, stderr=subprocess.STDOUT, check=True)
            if (root / 'AER_REPRESENTATION_COMPLETED.json').exists():
                with (root / 'logs/aer_representation_statistics_v1.log').open('a') as handle:
                    subprocess.run([sys.executable, '-u', '-m', 'src.body.evaluation.reaching_phasec2_representation_statistics'],
                                   stdout=handle, stderr=subprocess.STDOUT, check=True)
                files = [root / name for name in ('AER_SELECTION.json', 'AER_FACTORIAL_COMPLETED.json',
                    'AER_FACTORIAL_INDEPENDENT_VERIFICATION.json', 'AER_CURRENT_STATISTICS.json',
                    'AER_REPRESENTATION_COMPLETED.json', 'AER_REPRESENTATION_STATISTICS.json',
                    'AER_CURRENT_BENCHMARK_COMPLETED.json')]
                write_json(destination, dict(status='ready_for_scientific_and_visual_review', at=timestamp(),
                    artifact_hashes={str(path): digest(path) for path in files},
                    PhaseC2_task_completed=False, future_structural_experiments_pending=True))
                print('AER current/representation/timing and independent audit ready; PartC still required', flush=True)
                return
        time.sleep(1800)


if __name__ == '__main__':
    main()
