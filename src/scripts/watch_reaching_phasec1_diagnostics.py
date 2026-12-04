"""Wait quietly for sealed Part A training, then enter the 30-minute GPU queue."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.evaluation.run_reaching_phasec1_diagnostics import require_part_a_training
from src.body.trainers.reaching_phasec1 import timestamp


def check_hashes(hashes: dict[str,str]) -> None:
    for path,expected in hashes.items():
        if digest(Path(path))!=expected:
            raise RuntimeError(f'Diagnostic queue artifact changed: {path}')


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--verification',default='CPU_PROBE_VERIFICATION.v4.json')
    parser.add_argument('--queue-name',default='partA_diagnostics_v2')
    args=parser.parse_args()
    root=Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    if Path(args.queue_name).name!=args.queue_name or args.queue_name in ('.','..'):
        raise ValueError('Queue name must be one plain directory name')
    queue=root/'queues'/args.queue_name; queue.mkdir(parents=True,exist_ok=True)
    lock=(queue/'dependency_watcher.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    proof_path=root/args.verification; proof=read_json(proof_path)
    if proof['status']!='passed' or proof['tests_run']!=11:
        raise RuntimeError('Eleven diagnostic contract tests must pass first')
    hashes=dict(proof['artifact_hashes'])
    hashes.update(read_json(root/'queues/partA/FORMAL_RUN_READY.json')['artifact_hashes'])
    for path in [proof_path,Path(__file__).resolve(),Path('src/scripts/run_reaching_phasec1_diagnostics.sh').resolve(),
                 root/'PART_A_DIAGNOSTIC_PROTOCOL.md']:
        hashes[str(path)]=digest(path)
    check_hashes(hashes)
    subprocess.run(['bash','-n','src/scripts/run_reaching_phasec1_diagnostics.sh'],check=True)
    manifest=queue/'DEPENDENCY_WAIT_READY.json'
    contract=dict(artifact_hashes=hashes,training_marker=str(root/'PART_A_TRAINING_COMPLETED.json'),
                  dependency_poll_seconds=600,gpu_poll_seconds=1800)
    if manifest.exists():
        if read_json(manifest)!=contract:
            raise RuntimeError('Existing dependency watcher contract changed')
    else:
        write_json(manifest,contract)
    progress=queue/'dependency_state.json'
    write_json(progress,dict(status='waiting_for_part_a_training',at=timestamp(),
        dependency_poll_seconds=600,gpu_queries_before_training_complete=False))
    print('Waiting for Part A training completion; dependency checks every 600 s; no GPU queries yet.',flush=True)
    while not (root/'PART_A_TRAINING_COMPLETED.json').exists():
        training=read_json(root/'queues/partA/gpu_waiter_state.json')
        if training.get('status')=='failed':
            write_json(progress,dict(status='upstream_training_failed',at=timestamp(),details=training))
            raise RuntimeError('Part A training failed; preserve outputs and recover it before diagnostics')
        time.sleep(600)
    check_hashes(hashes)
    dependencies=require_part_a_training(root)
    hashes.update(dependencies)
    for stage in ('RESTRICTED','DOF','CAPACITY','OBJECTIVE'):
        hashes.update(read_json(root/f'PART_A_{stage}_COMPLETED.json')['checkpoint_hashes'])
    for path in [root/'SMALL_BACKBONE_SELECTION.json',root/'context_gru_knockout.csv']:
        hashes[str(path)]=digest(path)
    check_hashes(hashes)
    ready=dict(tests_passed=True,cwd=str(Path.cwd().resolve()),artifact_hashes=hashes,
        command=['bash',str(Path('src/scripts/run_reaching_phasec1_diagnostics.sh').resolve())],
        scope='Part A GPU representation extraction and CPU statistics/advantage report only',created_at=timestamp())
    ready_path=queue/'FORMAL_RUN_READY.json'
    if ready_path.exists():
        existing=read_json(ready_path)
        if existing['artifact_hashes']!=hashes:
            raise RuntimeError('Diagnostic readiness changed')
    else:
        write_json(ready_path,ready)
    last=read_json(root/'queues/partA/gpu_waiter_state.json')
    last_check=dt.datetime.fromisoformat(last['checked_at']).timestamp()
    first=dt.datetime.fromtimestamp(max(time.time(),last_check+1800),dt.timezone.utc).isoformat()
    write_json(progress,dict(status='gpu_queue_ready',at=timestamp(),first_gpu_query_at=first))
    print(f'Part A training verified; diagnostic GPU queue starts no earlier than {first}',flush=True)
    result=subprocess.run([sys.executable,'src/scripts/wait_phasec_gpu.py','--root',str(queue),'--first-query-at',first])
    state=read_json(queue/'gpu_waiter_state.json')
    if result.returncode or state['status']!='completed' or not (root/'PART_A_DECISIONS.json').exists():
        raise RuntimeError(f'Diagnostic campaign failed: {state}')
    write_json(progress,dict(status='part_a_report_completed',at=timestamp(),
                            report=str(root/'CONTEXT_GRU_ADVANTAGE_REPORT.md')))


if __name__=='__main__':
    main()
