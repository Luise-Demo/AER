"""Complete common AER first, then the prespecified native sensitivity."""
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
from src.body.trainers.reaching_phasec3 import now,fit_path
from src.body.trainers.reaching_phasec3_aer import CrossExperiment
from src.body.trainers.reaching_phasec3_future import CrossFutureExperiment
from src.body.evaluation.reaching_phasec3_cross import context_gate,evaluate_case


def case_grid(kind: str):
    for fold in ('fold1','fold2','fold3'):
        for seed in (0,1,2):
            for encoder in ('GRU','TCN'):
                for family in ('D','F'):
                    yield fold,encoder,family,kind,seed


def source_paths() -> list[Path]:
    return [Path(name) for name in ('src/scripts/run_reaching_phasec3_cross.py',
        'src/body/data/reaching_phasec3_cross.py','src/body/models/reaching_phasec3_aer.py',
        'src/body/models/reaching_phasec3_future.py','src/body/trainers/reaching_phasec3_aer.py',
        'src/body/trainers/reaching_phasec3_future.py','src/body/evaluation/reaching_phasec3_cross.py',
        'src/body/models/reaching_phasec3.py','src/body/models/reaching_decoders.py',
        'src/body/models/reaching_context_adaptation.py','src/body/models/reaching_phasec2_aer.py',
        'src/body/data/reaching_phasec.py','configs/reaching/phaseC3_cross_session.yaml',
        'tests/test_reaching_phasec3_aer.py','tests/test_reaching_phasec3_future.py',
        'tests/test_reaching_phasec3_cross_gate.py')]


def prepare(kind: str,queue_name: str) -> None:
    config,root=cross_configuration()
    prepare_cross_contract()
    suites=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in
        ('tests.test_reaching_phasec3_aer','tests.test_reaching_phasec3_future','tests.test_reaching_phasec3_cross_gate'))
    result=unittest.TextTestRunner(verbosity=2).run(suites)
    if not result.wasSuccessful():
        raise RuntimeError('Cross-session contracts failed')
    paths=source_paths()+[root/'CROSS_EXECUTION_LOCK.json',root.parent/'MECHANISM_REVIEW_LOCK.json']
    hashes={str(path.resolve()):digest(path) for path in paths}
    queue=root.parent/'queues'/queue_name
    write_json(queue/'CPU_VERIFICATION.json',dict(status='passed',at=now(),tests_run=result.testsRun,
        adapter_stage=kind,artifact_hashes=hashes,formal_cross_performance_read=False))
    hashes[str((queue/'CPU_VERIFICATION.json').resolve())]=digest(queue/'CPU_VERIFICATION.json')
    write_json(queue/'FORMAL_RUN_READY.json',dict(tests_passed=True,artifact_hashes=hashes,
        cwd=str(Path.cwd()),command=[sys.executable,'-u','-m','src.scripts.run_reaching_phasec3_cross',
            '--run','--kind',kind,'--queue',queue_name]))


def lock_models(config: dict,root: Path,kind: str) -> None:
    path=root/f'{kind.upper()}_CROSS_MODELS_LOCK.json'
    if path.exists():
        verify_lock(path,'locked');return
    gate=read_json(root/f'{kind.upper()}_CONTEXT_GATE.json')
    files=source_paths()+[root/'CROSS_EXECUTION_LOCK.json',root/f'{kind.upper()}_CONTEXT_GATE.json']
    for fold,encoder,family,_,seed in case_grid(kind):
        directory=root/fold/f'{encoder}_{family}_{kind}'/f'seed{seed}'
        current=directory/'current_adapter';future=directory/'future'
        for prefix in (current,future/'shared')+((future/'context',) if gate['eligible'][encoder] else ()):
            marker=prefix/'FIT_COMPLETE.json';report=read_json(marker)
            assert report['status']=='completed' and report['checkpoint_sha256']==digest(prefix/'best_checkpoint.pt')
            files += [marker,prefix/'best_checkpoint.pt']
        basis=read_json(future/'BASIS_COMPLETE.json')
        assert basis['status']=='completed' and basis['checkpoint_sha256']==digest(future/'basis_K4.pt')
        files += [future/'BASIS_COMPLETE.json',future/'basis_K4.pt',future/'function_bank.npz']
        files.append(fit_path(root.parent,'indy_20160411_02',encoder,family,seed,400)/'best_checkpoint.pt')
    write_json(path,dict(status='locked',at=now(),adapter_stage=kind,current_models=36,shared_future_models=36,
        context_models=sum(18 for encoder in ('GRU','TCN') if gate['eligible'][encoder]),
        artifact_hashes={str(item.resolve()):digest(item) for item in files},
        outer_fold_test_used_for_this_stage=False,source_mechanism_locked=True))


def run(kind: str,queue_name: str) -> None:
    config,root=cross_configuration();queue=root.parent/'queues'/queue_name
    verify_lock(queue/'CPU_VERIFICATION.json','passed');verify_lock(root/'CROSS_EXECUTION_LOCK.json','locked')
    if kind=='native':
        completed=read_json(root/'COMMON_CROSS_EVALUATION_COMPLETE.json')
        assert completed['status']=='completed','Native stage follows the completed common stage'
        for path,expected in completed['artifact_hashes'].items():
            assert digest(Path(path))==expected
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    if not torch.cuda.is_available():
        raise RuntimeError('Formal cross-session stage requires a reserved GPU')
    parents={fold:CrossExperiment(config,root,fold) for fold in ('fold1','fold2','fold3')}
    # AER is selected only by current behavior. No future branch participates here.
    count=0
    for fold,encoder,family,_,seed in case_grid(kind):
        parents[fold].fit(encoder,family,kind,seed);count+=1
        write_json(root/f'{kind.upper()}_CROSS_PROGRESS.json',dict(at=now(),stage='current_AER',completed=count,total=36))
    count=0;gate_rows=[];gate_paths=[]
    for fold,encoder,family,_,seed in case_grid(kind):
        future=CrossFutureExperiment(parents[fold],encoder,family,kind,seed)
        future.build_basis();future.fit_controller(contextual=False)
        if family=='F':
            gate_rows += future.validation_gate_rows();gate_paths.append(future.output/'context_gate_validation.csv')
        count+=1
        write_json(root/f'{kind.upper()}_CROSS_PROGRESS.json',dict(at=now(),stage='shared_future',completed=count,total=36))
        del future;torch.cuda.empty_cache()
    gate_path=root/f'{kind.upper()}_CONTEXT_GATE.json'
    if gate_path.exists():
        verify_lock(gate_path,'locked');gate=read_json(gate_path)
    else:
        gate=context_gate(pd.DataFrame(gate_rows),config)
        gate['artifact_hashes']={str(path):digest(path) for path in gate_paths}
        write_json(gate_path,gate)
    for fold,encoder,family,_,seed in case_grid(kind):
        if gate['eligible'][encoder]:
            future=CrossFutureExperiment(parents[fold],encoder,family,kind,seed)
            future.fit_controller(contextual=True);del future;torch.cuda.empty_cache()
    lock_models(config,root,kind)
    rows=[];markers=[]
    for fold,encoder,family,_,seed in case_grid(kind):
        future=CrossFutureExperiment(parents[fold],encoder,family,kind,seed)
        rows+=evaluate_case(future);markers.append(future.current_dir.parent/'evaluation'/'EVALUATION_COMPLETE.json')
        del future;torch.cuda.empty_cache()
    path=root.parent/f'{kind}_AER_cross_session.csv';write_csv(path,rows)
    artifacts={str(item):digest(item) for item in markers+[path]}
    write_json(root/f'{kind.upper()}_CROSS_EVALUATION_COMPLETE.json',dict(status='completed',at=now(),
        model_cases=36,artifact_hashes=artifacts,adapter_stage=kind,rows=len(rows),
        context_gate=gate['eligible'],outer_test_locked_before_inference=True))


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true')
    parser.add_argument('--kind',choices=('common','native'),required=True);parser.add_argument('--queue',required=True)
    args=parser.parse_args()
    if args.prepare==args.run:
        parser.error('Choose exactly one action')
    prepare(args.kind,args.queue) if args.prepare else run(args.kind,args.queue)


if __name__=='__main__':
    main()
