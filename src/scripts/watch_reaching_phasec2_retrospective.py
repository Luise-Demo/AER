"""Lock reviewed models after sensitivity audit, then perform the authorized late evaluation."""
from pathlib import Path
import subprocess
import sys
import time


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    while not (root/'CONTEXT_DURATION_INDEPENDENT_VERIFICATION.json').exists():
        time.sleep(1800)
    subprocess.run([sys.executable,'-u','-m','src.scripts.run_reaching_phasec2_final_evaluations',
        '--stage','lock'],check=True)
    subprocess.run([sys.executable,'-u','-m','src.scripts.arm_reaching_phasec2_final_stage',
        '--stage','retrospective'],check=True)
    print('Locked retrospective predictions and independent audit finished; final report remains.',flush=True)


if __name__ == '__main__':
    main()
