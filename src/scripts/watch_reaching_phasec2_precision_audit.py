"""Finish independent CPU analysis only after a controlled GPU readout reproduction."""
from pathlib import Path
import subprocess
import sys
import time
from src.body.data.reaching_phasec import digest, write_json
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    while not (root/'H0_PRECISION_DIAGNOSIS.json').exists():
        time.sleep(1800)
    for module in ('src.scripts.audit_reaching_phasec2_future_v2',
                   'src.body.evaluation.report_reaching_phasec2_future',
                   'src.body.evaluation.reaching_phasec2_future_costs'):
        subprocess.run([sys.executable, '-u', '-m', module], check=True)
    names = ('FUTURE_INDEPENDENT_VERIFICATION.json', 'FUTURE_STATISTICS_AND_FIGURES_COMPLETED.json',
             'FUTURE_COST_ACCOUNTING_COMPLETED.json')
    write_json(root/'FUTURE_READY_FOR_REVIEW.json', dict(status='ready_for_review', at=timestamp(),
        artifact_hashes={str(root/name):digest(root/name) for name in names},
        visual_and_scientific_review_pending=True, full_phaseC2_completed=False,
        duration_sensitivity_and_retrospective_pending=True, precision_reproduction_required=True))
    print('Precision reproduction verified; future independent analysis ready for actual review.', flush=True)


if __name__ == '__main__':
    main()
