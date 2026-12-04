"""Parallel cross-session cases with current/shared/gate/locked-test barriers."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import unittest
import pandas as pd
import torch
from src.body.data.reaching_phasec import read_json,write_json,write_csv,digest
from src.body.data.reaching_phasec3_cross import cross_configuration,prepare_cross_contract,verify_lock
from src.body.trainers.reaching_phasec3 import now
from src.body.trainers.reaching_phasec3_aer import CrossExperiment
from src.body.trainers.reaching_phasec3_future import CrossFutureExperiment
from src.body.evaluation.reaching_phasec3_cross import context_gate,evaluate_case
from src.scripts.run_reaching_phasec3_cross import case_grid,source_paths,lock_models
from src.scripts.run_reaching_phasec3_parallel_history import spawn_workers


def case_owner(encoder: str,family: str,seed: int,workers: int) -> int:
    # A source checkpoint's frozen context cache has exactly one writer across folds.
    return (seed+('GRU','TCN').index(encoder)+('D','F').index(family))%workers


def worker(kind: str,queue_name: str,phase: str,slot: int,workers: int) -> None:
    config,root=cross_configuration();parents={}
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    for fold,encoder,family,_,seed in case_grid(kind):
        if case_owner(encoder,family,seed,workers)!=slot:
            continue
        if phase=='context' and not read_json(root/f'{kind.upper()}_CONTEXT_GATE.json')['eligible'][encoder]:
            continue
        if fold not in parents:
            parents[fold]=CrossExperiment(config,root,fold)
        parent=parents[fold]
        write_json(root.parent/'queues'/queue_name/f'{phase}_worker_{slot}.json',dict(status='running',
            at=now(),fold=fold,encoder=encoder,family=family,seed=seed,
            cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES']))
        if phase=='current':
            parent.fit(encoder,family,kind,seed)
        else:
            future=CrossFutureExperiment(parent,encoder,family,kind,seed)
            if phase=='shared':
                future.build_basis();future.fit_controller(contextual=False)
                if family=='F':
                    future.validation_gate_rows()
            elif phase=='context':
                future.fit_controller(contextual=True)
            else:
                evaluate_case(future)
            del future
        torch.cuda.empty_cache()
    write_json(root.parent/'queues'/queue_name/f'{phase}_worker_{slot}.json',dict(status='completed',at=now()))


def prepare(kind: str,queue_name: str) -> None:
    _,root=cross_configuration();prepare_cross_contract()
    names=('tests.test_reaching_phasec3_aer','tests.test_reaching_phasec3_future',
        'tests.test_reaching_phasec3_cross_gate','tests.test_reaching_phasec3_cross_summary',
        'tests.test_reaching_phasec3_parallel_cross')
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromName(name) for name in names));assert result.wasSuccessful()
    paths=source_paths()+[Path(__file__),Path('src/scripts/run_reaching_phasec3_parallel_history.py'),
        Path('src/scripts/wait_reaching_phasec3_gpus.py'),Path('src/scripts/summarize_reaching_phasec3_cross.py'),
        Path('tests/test_reaching_phasec3_parallel_cross.py'),Path('tests/test_reaching_phasec3_cross_summary.py'),
        root/'CROSS_EXECUTION_LOCK.json',root.parent/'MECHANISM_REVIEW_LOCK.json']
    hashes={str(path.resolve()):digest(path) for path in paths};queue=root.parent/'queues'/queue_name
    write_json(queue/'CPU_VERIFICATION.json',dict(status='passed',at=now(),tests_run=result.testsRun,
        artifact_hashes=hashes,adapter_stage=kind,scheduling_only=True,formal_cross_performance_read=False))
    hashes[str((queue/'CPU_VERIFICATION.json').resolve())]=digest(queue/'CPU_VERIFICATION.json')
    write_json(queue/'FORMAL_RUN_READY.json',dict(tests_passed=True,artifact_hashes=hashes,cwd=str(Path.cwd()),
        command=[sys.executable,'-u','-m','src.scripts.run_reaching_phasec3_parallel_cross',
            '--run','--kind',kind,'--queue',queue_name]))


def run(kind: str,queue_name: str) -> None:
    config,root=cross_configuration();queue=root.parent/'queues'/queue_name
    verify_lock(queue/'CPU_VERIFICATION.json','passed');verify_lock(root/'CROSS_EXECUTION_LOCK.json','locked')
    if kind=='native':
        verify_lock(root/'COMMON_CROSS_EVALUATION_COMPLETE.json','completed')
    module='src.scripts.run_reaching_phasec3_parallel_cross';arguments=['--kind',kind,'--queue',queue_name]
    spawn_workers(module,arguments,queue,'current')
    # No future objective or oracle may begin until all36 current-only models are frozen.
    for fold,encoder,family,_,seed in case_grid(kind):
        current=root/fold/f'{encoder}_{family}_{kind}'/f'seed{seed}'/'current_adapter'
        report=read_json(current/'FIT_COMPLETE.json');assert report['status']=='completed'
        assert report['checkpoint_sha256']==digest(current/'best_checkpoint.pt')
    spawn_workers(module,arguments,queue,'shared')
    gate_paths=[]
    for fold,encoder,family,_,seed in case_grid(kind):
        if family=='F':
            gate_paths.append(root/fold/f'{encoder}_{family}_{kind}'/f'seed{seed}'/'future'/'context_gate_validation.csv')
    gate_path=root/f'{kind.upper()}_CONTEXT_GATE.json'
    if gate_path.exists():
        gate=verify_lock(gate_path,'locked')
    else:
        gate=context_gate(pd.concat([pd.read_csv(path) for path in gate_paths],ignore_index=True),config)
        gate['artifact_hashes']={str(path):digest(path) for path in gate_paths};write_json(gate_path,gate)
    spawn_workers(module,arguments,queue,'context')
    lock_models(config,root,kind)
    spawn_workers(module,arguments,queue,'evaluate')
    rows=[];markers=[]
    for fold,encoder,family,_,seed in case_grid(kind):
        directory=root/fold/f'{encoder}_{family}_{kind}'/f'seed{seed}'/'evaluation'
        marker=directory/'EVALUATION_COMPLETE.json';verify_lock(marker,'completed')
        rows+=pd.read_csv(directory/'performance.csv').to_dict('records');markers.append(marker)
    path=root.parent/f'{kind}_AER_cross_session.csv';write_csv(path,rows)
    write_json(root/f'{kind.upper()}_CROSS_EVALUATION_COMPLETE.json',dict(status='completed',at=now(),
        model_cases=36,adapter_stage=kind,rows=len(rows),context_gate=gate['eligible'],
        artifact_hashes={str(item):digest(item) for item in markers+[path]},
        outer_test_locked_before_inference=True,scheduling='separate_stage_barriers_multi_GPU'))


def main() -> None:
    parser=argparse.ArgumentParser();actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare',action='store_true');actions.add_argument('--run',action='store_true')
    actions.add_argument('--worker',type=int);parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--phase',choices=('current','shared','context','evaluate'))
    parser.add_argument('--kind',choices=('common','native'),required=True);parser.add_argument('--queue',required=True)
    args=parser.parse_args()
    if args.prepare:
        prepare(args.kind,args.queue)
    elif args.run:
        run(args.kind,args.queue)
    else:
        assert args.phase is not None;worker(args.kind,args.queue,args.phase,args.worker,args.workers)


if __name__=='__main__':
    main()
