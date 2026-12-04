"""After source locks, execute the fixed matrix and only then score/report/audit."""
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
from src.body.data.reaching_aer_benchmark.contracts import verify_seal,write_json,timestamp,identity
from src.body.evaluation.reaching_aer_benchmark.resources import guard,usage


def worker(root,group,job):
    root=Path(root);key=group+'_'+(job['id'] if 'id' in job else identity(job)[:20])
    directory=root/'runs/postprocess_workers'/key;directory.mkdir(parents=True,exist_ok=True)
    previous=directory/'status.json'
    if previous.exists() and json.loads(previous.read_text())['status']=='completed':
        return json.loads(previous.read_text())
    guard(root)
    started=time.perf_counter()
    status=dict(status='running',group=group,job=job,at_utc=timestamp(),pid=os.getpid())
    write_json(previous,status)
    with (directory/'run.log').open('a',buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            if group=='core':
                from src.body.evaluation.reaching_aer_benchmark.predict import predict_job
                predict_job(root,job)
            elif group=='external':
                from src.body.evaluation.reaching_aer_benchmark.inference_bridge import predict_external
                predict_external(root,job)
            elif group=='diagnostics':
                from .diagnostics import run_job
                run_job(root,job)
            elif group=='same_session':
                from .same_session import fit_session
                fit_session(root,job['row'],job['seed'])
            else:
                raise ValueError(group)
            status.update(status='completed',exitcode=0)
        except Exception as error:
            traceback.print_exc();status.update(status='failed',exitcode=1,error=repr(error))
    status.update(elapsed_s=time.perf_counter()-started,at_utc=timestamp())
    write_json(previous,status)
    return status


def run(root:Path,workers=8):
    verify_seal(root/'locks/INFERENCE_ANALYSIS_LOCK.json','analysis')
    for name in ('CORE_FINAL_MODEL_LOCK','EXTERNAL_FINAL_MODEL_LOCK'):
        verify_seal(root/'locks'/f'{name}.json','final_model')
    core=json.loads((root/'manifests/core_jobs.json').read_text())
    external=json.loads((root/'manifests/external_jobs.json').read_text())
    rows=[r for r in json.loads((root/'manifests/data_qc.json').read_text()) if r['animal']=='loco' and r['eligible']]
    diagnostics=[j for j in core if j['scope'].startswith('B/') and j['scope'].endswith('/natural')]
    # Start long external target tasks first; all queues share one bounded pool.
    work=[('external',j) for j in external]+[('diagnostics',j) for j in diagnostics]+[('core',j) for j in core]
    work += [('same_session',dict(row=row,seed=seed)) for row in rows for seed in (0,1,2)]
    results=[]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(worker,str(root),group,job) for group,job in work]
        for future in as_completed(futures):
            result=future.result();results.append(result)
            progress=dict(total=len(work),finished=len(results),completed=sum(r['status']=='completed' for r in results),
                failed=sum(r['status']=='failed' for r in results),at_utc=timestamp(),resources=usage(root))
            write_json(root/'runs/postprocess_progress.json',progress)
            print(json.dumps(dict(group=result['group'],status=result['status'],**progress)),flush=True)
    if any(r['status']!='completed' for r in results):
        raise RuntimeError('Incomplete registered predictions: scientific aggregation has not started')
    aggregation_started=time.perf_counter()
    aggregation_status=root/'runs/postprocess_workers/aggregation/status.json'
    write_json(aggregation_status,dict(status='running',at_utc=timestamp(),pid=os.getpid(),
        group='independent_scoring_statistics_report_audit'))
    from src.body.evaluation.reaching_aer_benchmark.scoring import score_group,completed_files
    from src.body.evaluation.reaching_aer_benchmark.execution import verify_coverage
    markers=dict(core=[root/'runs/prediction_complete'/f'{j["id"]}.json' for j in core],
        external=[root/'runs/external_prediction_complete'/f'{j["id"]}.json' for j in external],
        diagnostics=[root/'runs/diagnostic_complete'/f'{j["id"]}.json' for j in diagnostics],
        same_session=[root/'runs/same_session'/f'{r["session"]}_{seed}'/'complete.json' for r in rows for seed in (0,1,2)])
    for group,paths in markers.items():
        lock=root/'locks'/('EXTERNAL_FINAL_MODEL_LOCK.json' if group=='external' else 'CORE_FINAL_MODEL_LOCK.json')
        scores=score_group(root,group,completed_files(root,paths),lock)
        verify_coverage(root,group,scores)
    from src.body.evaluation.reaching_aer_benchmark.statistics import summarize
    from src.body.evaluation.reaching_aer_benchmark.auxiliary_statistics import external_statistics,diagnostic_statistics
    from src.body.evaluation.reaching_aer_benchmark.capacity import run as capacity
    from src.body.evaluation.reaching_aer_benchmark.costs import collect
    from src.body.evaluation.reaching_aer_benchmark.report import render
    from src.body.evaluation.reaching_aer_benchmark.audit import audit
    summarize(root);external_statistics(root);diagnostic_statistics(root);capacity(root)
    verify_coverage(root,'capacity',json.loads((root/'scores/capacity_scores.json').read_text()))
    collect(root);render(root)
    result=audit(root,final=True)
    if result['status']!='completed':
        raise RuntimeError('Final audit did not pass; see COMPLETION_AUDIT.json')
    write_json(aggregation_status,dict(status='completed',at_utc=timestamp(),exitcode=0,
        elapsed_s=time.perf_counter()-aggregation_started,group='independent_scoring_statistics_report_audit'))
    write_json(root/'runs/finish_complete.json',dict(status='completed',at_utc=timestamp(),resources=usage(root)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8);args=parser.parse_args()
    if not os.environ.get('TMUX') or not 1<=args.workers<=8:
        raise RuntimeError('Formal finish workflow requires tmux and1..8 workers')
    try:
        run(args.root,args.workers)
    except Exception as error:
        from datetime import datetime,timezone
        aggregation=args.root/'runs/postprocess_workers/aggregation/status.json'
        if aggregation.exists():
            record=json.loads(aggregation.read_text())
            if record['status']=='running':
                elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(record['at_utc'])).total_seconds()
                record.update(status='failed',exitcode=1,error=repr(error),elapsed_s=elapsed,at_utc=timestamp())
                write_json(aggregation,record)
        write_json(args.root/'runs/finish_failure.json',dict(status='failed',error=repr(error),at_utc=timestamp()))
        raise
