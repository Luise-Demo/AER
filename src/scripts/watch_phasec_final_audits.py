"""Run the required CPU audits when a specific live final campaign seals results.

This watcher never launches or restarts training, and never accepts a missing
completion marker merely because its observed process exits.
"""
from __future__ import annotations

import argparse
import datetime as dt
from src.body.utils import artifact_json as json
import os
from pathlib import Path
import subprocess
import sys
import time

WORK = Path(__file__).resolve().parents[2]
BASE = WORK / 'outputs/reaching/phaseC'


def announce(message):
    print(f'{dt.datetime.now(dt.timezone.utc).isoformat()} {message}', flush=True)


def process_identity(pid):
    proc = Path('/proc') / str(pid)
    try:
        # Fields after the final ')' begin with stat field 3; index 19 is starttime.
        start = proc.joinpath('stat').read_text().rsplit(')', 1)[1].split()[19]
        command = proc.joinpath('cmdline').read_bytes().replace(b'\0', b' ').decode()
        return start, command
    except FileNotFoundError:
        return None


def run(protocol, pid, poll_seconds):
    root = BASE / protocol
    assert poll_seconds >= 60, 'Completion polling must be at least 60 seconds'
    identity = process_identity(pid)
    assert identity is not None, f'Observed final process {pid} is absent'
    assert '--stage final' in identity[1] and f'--protocol {protocol}' in identity[1]
    announce(f'Watching existing final process {pid}, protocol={protocol}, '
             f'starttime={identity[0]}, poll_seconds={poll_seconds}')

    def wait_for(name):
        marker = root / name
        while not marker.is_file():
            if process_identity(pid) != identity:
                # Allow a marker written just before the process exited to win.
                if marker.is_file():
                    break
                raise RuntimeError(f'Observed process exited or changed before {name}; no restart attempted')
            time.sleep(poll_seconds)
        record = json.loads(marker.read_text())
        assert record.get('status', 'completed') == 'completed', f'Non-completed marker: {marker}'
        announce(f'Observed {name}')

    def execute(script, log_name, result_name, status_key=None):
        destination = root / result_name
        if destination.exists():
            raise RuntimeError(f'Audit already exists; requires direct review instead of overwrite: {destination}')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                   PYTHONPYCACHEPREFIX='/tmp/phasec-audit-pycache')
        announce(f'Starting CPU {script}')
        with (root / log_name).open('x') as handle:
            subprocess.run([sys.executable, '-u', str(WORK / 'src/scripts' / script),
                            '--protocol', protocol], cwd=WORK, env=env,
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
        result = json.loads(destination.read_text())
        if status_key:
            result = result[status_key]
        assert result['status'] == 'passed', f'Audit did not pass: {destination}'
        announce(f'Passed {result_name}')

    wait_for('MAIN_PREDICTIONS_COMPLETED.json')
    execute('audit_phasec_predictions.py', 'prediction_integrity_audit.log',
            'PREDICTION_INTEGRITY_AUDIT.json')
    wait_for('FINAL_EVALUATION_COMPLETED.json')
    execute('audit_phasec_posthoc.py', 'report_facts.log', 'phaseC_report_facts.json',
            'posthoc_acceptance')
    announce('Required CPU audits completed; manual figure and scientific report review remain required')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', required=True, choices=['chronological', 'time_stratified'])
    parser.add_argument('--pid', required=True, type=int)
    parser.add_argument('--poll-seconds', type=int, default=600)
    args = parser.parse_args()
    run(args.protocol, args.pid, args.poll_seconds)
