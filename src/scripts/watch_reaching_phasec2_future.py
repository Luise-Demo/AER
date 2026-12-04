"""Quiet half-hour completion checks; no GPU availability polling or neural forward."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    while True:
        ready = root / 'FUTURE_READY_FOR_REVIEW.json'
        if ready.exists():
            return
        if all((root / name).exists() for name in ('FUTURE_PREDICTIONS_COMPLETED.json',
                                                  'FROZEN_FUTURE_COMPLETED.json', 'FUTURE_GPU_BENCHMARK_COMPLETED.json')):
            for module in ('src.scripts.audit_reaching_phasec2_future',
                           'src.body.evaluation.report_reaching_phasec2_future',
                           'src.body.evaluation.reaching_phasec2_future_costs'):
                subprocess.run([sys.executable, '-u', '-m', module], check=True)
            names = ('FUTURE_INDEPENDENT_VERIFICATION.json', 'FUTURE_STATISTICS_AND_FIGURES_COMPLETED.json',
                     'FUTURE_COST_ACCOUNTING_COMPLETED.json')
            write_json(ready, dict(status='ready_for_review', at=timestamp(),
                artifact_hashes={str(root/name): digest(root/name) for name in names},
                visual_and_scientific_review_pending=True, full_phaseC2_completed=False,
                duration_sensitivity_and_retrospective_pending=True))
            print('Future analyses ready for actual visual/scientific review; C.2 remains active', flush=True)
            return
        queue = root / 'queues/future_v1/gpu_waiter_state.json'
        if queue.exists():
            state = read_json(queue)
            if state.get('status') == 'failed':
                raise RuntimeError('Formal future queue failed; inspect its log')
        time.sleep(1800)


if __name__ == '__main__':
    main()
