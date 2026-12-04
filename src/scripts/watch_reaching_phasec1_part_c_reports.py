"""Run CPU reconciliation after the current GPU campaign, without GPU polling."""
import os
from pathlib import Path
import subprocess
import sys
import time
from src.body.data.reaching_phasec import read_json


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    state_path = root / 'queues/partC_contextf_v2/gpu_waiter_state.json'
    while True:
        state = read_json(state_path)
        if state['status'] == 'completed':
            break
        if state['status'] == 'failed':
            raise RuntimeError('GPU campaign failed; inspect its formal.log before reporting')
        time.sleep(1200)
    if not (root / 'PART_C_ADAPTATION_COMPLETED.json').exists():
        raise RuntimeError('GPU command finished without its complete adaptation manifest')
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    modules = ('src.body.evaluation.integrate_reaching_phasec1_baselines',
               'src.scripts.audit_reaching_phasec1_part_c',
               'src.body.evaluation.reaching_phasec1_old_state_attribution',
               'src.body.evaluation.reaching_phasec1_flow_costs',
               'src.body.evaluation.report_reaching_phasec1_part_c')
    for module in modules:
        print(f'CPU postprocessing: {module}', flush=True)
        subprocess.run([sys.executable, '-m', module], env=environment, check=True)
    print('Part C tables, audits and figures ready for review; final transfer remains unarmed', flush=True)


if __name__ == '__main__':
    main()
