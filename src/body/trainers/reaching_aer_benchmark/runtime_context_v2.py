"""CPU scheduling after the joint-context training repair; prior modules remain sealed."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time
from src.body.data.reaching_aer_benchmark.contracts import digest,seal,timestamp,verify_seal,write_json
from src.body.evaluation.reaching_aer_benchmark.resources import guard


def processes(root):
    records=[];parents=set();children=set()
    for path in (root/'runs/core').glob('*/status.json'):
        row=json.loads(path.read_text())
        if row['status']!='running':continue
        pid=row['pid'];proc=Path('/proc')/str(pid)
        if not proc.exists():continue
        fields={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in (proc/'status').read_text().splitlines() if ':' in line}
        parent=int(fields['PPid']);parent_proc=Path('/proc')/str(parent)
        cmd=(parent_proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
        if 'src.body.trainers.reaching_aer_benchmark.dispatch' not in cmd or str(root) not in cmd:
            raise PermissionError('Refusing to terminate a worker without this exact task dispatcher parent')
        if int(fields['Uid'].split()[0])!=os.getuid():raise PermissionError('Foreign process owner')
        parents.add(parent);children.add(pid);records.append(dict(status_path=str(path),status=row))
    return dict(parents=sorted(parents),workers=sorted(children),records=records)


def stop_own_dispatch(root, tag='cpu_reassignment_v2'):
    snapshot=processes(root)
    if len(snapshot['parents'])!=1 or not snapshot['workers']:
        raise RuntimeError('Expected one active original core dispatcher; manual audit required')
    write_json(root/'runs'/f'{tag}_takeover_processes.json',dict(at_utc=timestamp(),**snapshot),exclusive=True)
    # Parent first prevents further queue admissions; worker checkpoints are
    # atomic and contain exact optimizer/RNG state at registered100-step boundaries.
    for pid in snapshot['parents']+snapshot['workers']:
        try:os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:pass
    for _ in range(100):
        alive=[]
        for pid in snapshot['parents']+snapshot['workers']:
            path=Path('/proc')/str(pid)/'status'
            if path.exists() and 'State:\tZ' not in path.read_text():alive.append(pid)
        if not alive:break
        time.sleep(.1)
    else:raise RuntimeError('Own dispatcher did not stop; do not start duplicate workers')
    now=datetime.now(timezone.utc)
    archived=[]
    for path in (root/'runs/core').glob('*/status.json'):
        row=json.loads(path.read_text())
        if row['status']!='running':continue
        elapsed=max(0.,(now-datetime.fromisoformat(row['at_utc'])).total_seconds())
        archive=root/'runs/postprocess_workers'/('interrupted_core_'+tag+'_'+row['job']['id'])/'status.json'
        write_json(archive,dict(row,status='interrupted_for_cpu_reassignment',elapsed_s=elapsed,
            original_status_sha256=digest(path),at_utc=timestamp()),exclusive=True)
        for log in path.parent.glob('*_sampling.jsonl'):
            for line in log.read_text().splitlines():json.loads(line)
        write_json(path,dict(row,status='not_run',elapsed_s=0.,resume_required=True,
            previous_attempt_archive=str(archive),at_utc=timestamp()))
        archived.append(str(archive))
    return archived


def worker(root,job):
    from .dispatch_context_v2 import worker as registered_worker
    guard(Path(root))
    return registered_worker(root,job)


def complete_core(root,workers):
    verify_seal(root/'locks/CORE_TRAINING_LOCK.json','training')
    verify_seal(root/'locks/JOINT_CONTEXT_TRAINING_LOCK.json','training')
    if (root/'locks/CORE_FINAL_MODEL_LOCK.json').exists():return
    if not processes(root)['workers']:
        for _ in range(100):
            if (root/'locks/CORE_FINAL_MODEL_LOCK.json').exists():return
            time.sleep(.1)
        raise RuntimeError('No original running workers or completed core lock; manual audit required')
    stop_own_dispatch(root)
    jobs=json.loads((root/'manifests/core_jobs.json').read_text())
    completed=[];pending=[]
    for job in jobs:
        path=root/'runs/core'/job['id']/'status.json'
        status=json.loads(path.read_text()) if path.exists() else None
        if status and status['status']=='completed':completed.append(status)
        else:pending.append(job)
    statuses=list(completed)
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(worker,str(root),job) for job in pending]
        for future in as_completed(futures):
            row=future.result();statuses.append(row)
            progress=dict(total=len(jobs),finished=len(statuses),completed=sum(r['status']=='completed' for r in statuses),
                failed=sum(r['status']=='failed' for r in statuses),at_utc=timestamp(),scheduler='CPU_reassignment')
            write_json(root/'runs/core_progress.json',progress);print(json.dumps(progress),flush=True)
    if any(r['status']!='completed' for r in statuses):raise RuntimeError('Core continuation failed; no model lock')
    from src.body.evaluation.reaching_aer_benchmark.joint_context_audit import audit_joint_training
    audit_joint_training(root)
    files=[root/'locks/CORE_TRAINING_LOCK.json',root/'locks/JOINT_CONTEXT_TRAINING_LOCK.json',root/'locks/RUNTIME_CONTEXT_V2_LOCK.json',root/'runs/joint_context_training_audit.json',root/'manifests/core_jobs.json']
    for job in jobs:
        task=root/'runs/core'/job['id'];files.extend([task/'scope_complete.json',task/'normalization.json',task/'base/best.pt'])
        for adapter in job['adapters']:files.append(task/adapter/'best.pt')
        if 'aer' in job['adapters']:files.append(task/'aer/code_bank.pt')
    seal(root/'locks/CORE_FINAL_MODEL_LOCK.json','final_model',files,both_cross_directions_locked=True,
        outer_test_behavior_scores_read=False,scope='A_B_C_only_external_models_separately_locked',
        exact_checkpoint_continuation=True,operational_worker_reassignment=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--dry-run',action='store_true');args=parser.parse_args();root=args.root
    if args.dry_run:print(json.dumps(processes(root),indent=2));return
    if not os.environ.get('TMUX'):raise RuntimeError('Runtime scheduling requires tmux')
    verify_seal(root/'locks/RUNTIME_CONTEXT_V2_LOCK.json','runtime')
    while not (root/'locks/EXTERNAL_FINAL_MODEL_LOCK.json').exists():
        code=root/'runs/external_fit_exitcode.txt'
        if code.exists() and code.read_text().strip()!='0':raise RuntimeError('External source failure; no continuation/scoring')
        write_json(root/'runs/runtime_scheduler_status.json',dict(status='waiting_for_external_source_lock',at_utc=timestamp()))
        time.sleep(60)
    verify_seal(root/'locks/EXTERNAL_FINAL_MODEL_LOCK.json','final_model')
    write_json(root/'runs/runtime_scheduler_status.json',dict(status='core_continuation',at_utc=timestamp()))
    complete_core(root,12)
    from src.body.evaluation.reaching_aer_benchmark.joint_context_audit import audit_joint_training
    audit_joint_training(root)
    from .finish import run
    write_json(root/'runs/runtime_scheduler_status.json',dict(status='fixed_inference_and_analysis',at_utc=timestamp()))
    run(root,workers=12)
    write_json(root/'runs/runtime_scheduler_status.json',dict(status='completed',at_utc=timestamp()))


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        # Preserve a terminal status instead of leaving a dead aggregation
        # worker accumulating apparent CPU time indefinitely.
        import sys
        if '--root' in sys.argv:
            root=Path(sys.argv[sys.argv.index('--root')+1])
            aggregation=root/'runs/postprocess_workers/aggregation/status.json'
            if aggregation.exists():
                row=json.loads(aggregation.read_text())
                if row['status']=='running':
                    elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(row['at_utc'])).total_seconds()
                    row.update(status='failed',exitcode=1,elapsed_s=elapsed,error=repr(error),at_utc=timestamp())
                    write_json(aggregation,row)
            write_json(root/'runs/runtime_scheduler_status.json',dict(status='failed',error=repr(error),at_utc=timestamp()))
        raise
