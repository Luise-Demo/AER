"""Bounded external workers; source fits and target predictions are separate phases."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import redirect_stdout,redirect_stderr
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
from src.body.data.reaching_aer_benchmark.contracts import seal,timestamp,verify_seal,write_json
from src.body.evaluation.reaching_aer_benchmark.resources import guard


def worker(root,job,phase):
    root=Path(root);task=root/'runs/external'/job['id'];task.mkdir(parents=True,exist_ok=True)
    guard(root)
    started=time.perf_counter()
    status=dict(phase=phase,status='running',job=job,at_utc=timestamp(),pid=os.getpid())
    write_json(task/f'{phase}_status.json',status)
    with (task/f'{phase}_run.log').open('a',buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
        try:
            if phase=='fit':
                from .experiment import fit_job
                fit_job(root,job)
            else:
                from .predict import predict_job
                predict_job(root,job)
            status.update(status='completed',exitcode=0)
        except Exception as error:
            traceback.print_exc()
            status.update(status='failed',exitcode=1,error=repr(error))
    status.update(at_utc=timestamp(),seconds=time.perf_counter()-started)
    write_json(task/f'{phase}_status.json',status)
    return status


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['fit','predict'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if not os.environ.get('TMUX') or not 1<=args.workers<=8:
        raise RuntimeError('Formal external execution requires tmux with bounded workers')
    verify_seal(args.root/'locks/EXTERNAL_TRAINING_LOCK.json','training')
    jobs=json.loads((args.root/'manifests/external_jobs.json').read_text())
    statuses=[]
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(worker,str(args.root),job,args.phase) for job in jobs]
        for future in as_completed(futures):
            status=future.result();statuses.append(status)
            write_json(args.root/'runs'/f'external_{args.phase}_progress.json',dict(total=len(jobs),finished=len(statuses),
                completed=sum(r['status']=='completed' for r in statuses),failed=sum(r['status']=='failed' for r in statuses),at_utc=timestamp()))
            print(json.dumps(dict(id=status['job']['id'],method=status['job']['method'],phase=args.phase,status=status['status'])),flush=True)
    if any(r['status']!='completed' for r in statuses):
        raise RuntimeError('External failures require explicit audit; no partial ranking or final-model certificate')
    if args.phase=='fit':
        files=[args.root/'locks/EXTERNAL_TRAINING_LOCK.json',args.root/'manifests/external_jobs.json']
        for job in jobs:
            task=args.root/'runs/external'/job['id']
            record=json.loads((task/'complete.json').read_text())
            files.extend([task/'complete.json',task/'normalization.json',*map(Path,record['checkpoints'])])
        seal(args.root/'locks/EXTERNAL_FINAL_MODEL_LOCK.json','final_model',files,
             scope='Indy_external_source_models',outer_test_behavior_scores_read=False)
    else:
        from src.body.evaluation.reaching_aer_benchmark.scoring import completed_files,score_group
        markers=[args.root/'runs/external_prediction_complete'/f'{job["id"]}.json' for job in jobs]
        score_group(args.root,'external',completed_files(args.root,markers),args.root/'locks/EXTERNAL_FINAL_MODEL_LOCK.json')


if __name__=='__main__':
    main()
