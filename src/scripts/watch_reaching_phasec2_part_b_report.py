"""Produce the Part B cost report after the independent audit finishes."""
from pathlib import Path
import subprocess
import sys
import time


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    while not (root / 'AER_READY_FOR_REVIEW.json').exists():
        time.sleep(1800)
    for module, marker in (
        ('src.body.evaluation.reaching_phasec2_aer_costs', 'AER_DETAILED_COST_AUDIT.json'),
        ('src.body.evaluation.report_reaching_phasec2_part_b', 'PART_B_REPORT_COMPLETED.json'),
    ):
        if not (root / marker).exists():
            subprocess.run([sys.executable, '-u', '-m', module], check=True)
    print('Part B report generated; actual scientific/visual review remains required.', flush=True)


if __name__ == '__main__':
    main()
