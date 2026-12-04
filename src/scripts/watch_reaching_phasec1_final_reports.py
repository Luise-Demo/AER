"""Audit saved final GPU predictions and report each cohort after successful exit."""
import os
from pathlib import Path
import subprocess
import sys
import time
from src.body.data.reaching_phasec import read_json


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    state_path = root / 'queues/final_transfer_v1/gpu_waiter_state.json'
    while True:
        state = read_json(state_path)
        if state['status'] == 'completed':
            break
        if state['status'] == 'failed':
            raise RuntimeError('Final GPU campaign failed; inspect it without tuning on final results')
        time.sleep(1200)
    if read_json(root / 'FINAL_TRANSFER_COMPLETED.json')['status'] != 'completed':
        raise RuntimeError('Final transfer completion proof required')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    for module in ('src.scripts.audit_reaching_phasec1_final_transfer',
                   'src.body.evaluation.report_reaching_phasec1_final_transfer'):
        print(f'Final CPU postprocessing: {module}', flush=True)
        subprocess.run([sys.executable, '-m', module], env=env, check=True)
    print('Final cohort statistics ready; overall report and claim review still required', flush=True)


if __name__ == '__main__':
    main()
