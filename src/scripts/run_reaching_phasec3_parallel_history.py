"""Parallel history fits, then a strict all-models-complete extraction barrier."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
import unittest
from src.body.data.reaching_phasec import digest,read_json,write_json
from src.body.data.reaching_phasec3 import configuration,panel,load_panel_data
from src.body.data.reaching_phasec3_cross import verify_lock
from src.body.trainers.reaching_phasec3 import train_source,fit_path,now
from src.body.evaluation.reaching_phasec3_extract import extract_source
from src.scripts.run_reaching_phasec3_parallel_sources import exclusive_fit,verify_completed


def history_tasks(config: dict) -> list[tuple]:
    return [(session,encoder,family,0,history) for session in panel(config)
        for history in (64,128,256) for family in ('C','D','F') for encoder in ('GRU','TCN')]


def spawn_workers(module: str,arguments: list[str],queue: Path,phase: str) -> None:
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');handles=[];processes=[]
    assert len(devices)==len(set(devices)) and all(device.startswith('GPU-') for device in devices)
    try:
        for slot,device in enumerate(devices):
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=device
            handle=(queue/f'{phase}_worker_{slot}.log').open('a');handles.append(handle)
            command=[sys.executable,'-u','-m',module,*arguments,'--worker',str(slot),
                '--workers',str(len(devices)),'--phase',phase]
            processes.append(subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT))
        codes=[process.wait() for process in processes]
        if any(codes):
            raise RuntimeError(f'{phase} workers failed:{codes}; completed checkpoints retained')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
        for handle in handles:
            handle.close()


def worker(phase: str,queue_name: str,slot: int) -> None:
    config,root=configuration();data=None;cached=None
    if phase=='extract':
        assert read_json(root/'HISTORY_TRAINING_COMPLETE.json')['status']=='completed'
    for session,encoder,family,seed,history in history_tasks(config):
        directory=fit_path(root,session,encoder,family,seed,history)
        with exclusive_fit(directory) as acquired:
            if not acquired:
                continue
            done=verify_completed(directory)
            if phase=='train' and done is not None:
                continue
            if phase=='extract':
                assert done is not None
                marker=directory/'extracted'/'EXTRACTION_COMPLETE.json'
                if marker.exists():
                    report=read_json(marker)
                    assert report['checkpoint_sha256']==done['checkpoint_sha256']
                    assert report['extractor_sha256']==digest(Path('src/body/evaluation/reaching_phasec3_extract.py'))
                    for path,expected in report['artifact_hashes'].items():
                        assert digest(Path(path))==expected
                    continue
            if cached!=session:
                data=load_panel_data(config,session);cached=session
            write_json(root/'queues'/queue_name/f'{phase}_worker_{slot}.json',dict(status='running',at=now(),
                session_id=session,encoder=encoder,family=family,history_ms=history,seed=0,
                cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES']))
            if phase=='train':
                train_source(config,data,encoder,family,seed,history)
            else:
                extract_source(config,data,encoder,family,seed,history)
    write_json(root/'queues'/queue_name/f'{phase}_worker_{slot}.json',dict(status='completed',at=now()))


def prepare(queue_name: str) -> None:
    _,root=configuration();verify_lock(root/'MAIN_FACTORIAL_REVIEW_LOCK.json','reviewed_and_locked')
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in
        ('tests.test_reaching_phasec3_parallel','tests.test_reaching_phasec3_training','tests.test_reaching_phasec3_diagnostics'))
    result=unittest.TextTestRunner(verbosity=2).run(suite);assert result.wasSuccessful()
    paths=[Path(name) for name in ('src/scripts/run_reaching_phasec3_parallel_history.py',
        'src/scripts/run_reaching_phasec3_parallel_sources.py','src/scripts/wait_reaching_phasec3_gpus.py',
        'src/body/trainers/reaching_phasec3.py','src/body/models/reaching_phasec3.py',
        'src/body/data/reaching_phasec3.py','src/body/evaluation/reaching_phasec3_extract.py',
        'configs/reaching/phaseC3_encoder_F_audit.yaml')]+[root/'MAIN_FACTORIAL_REVIEW_LOCK.json']
    queue=root/'queues'/queue_name;hashes={str(path.resolve()):digest(path) for path in paths}
    write_json(queue/'CPU_VERIFICATION.json',dict(status='passed',at=now(),tests_run=result.testsRun,
        artifact_hashes=hashes,unchanged_source_training_contract=True,history400_reuses_main=True))
    hashes[str((queue/'CPU_VERIFICATION.json').resolve())]=digest(queue/'CPU_VERIFICATION.json')
    write_json(queue/'FORMAL_RUN_READY.json',dict(tests_passed=True,artifact_hashes=hashes,cwd=str(Path.cwd()),
        command=[sys.executable,'-u','-m','src.scripts.run_reaching_phasec3_parallel_history','--run','--queue',queue_name]))


def run(queue_name: str) -> None:
    config,root=configuration();queue=root/'queues'/queue_name
    verify_lock(queue/'CPU_VERIFICATION.json','passed')
    verify_lock(root/'MAIN_FACTORIAL_REVIEW_LOCK.json','reviewed_and_locked')
    module='src.scripts.run_reaching_phasec3_parallel_history';arguments=['--queue',queue_name]
    spawn_workers(module,arguments,queue,'train')
    reports=[]
    for session,encoder,family,seed,history in history_tasks(config):
        report=verify_completed(fit_path(root,session,encoder,family,seed,history))
        assert report is not None;reports.append(report)
    assert len(reports)==216
    write_json(root/'HISTORY_TRAINING_COMPLETE.json',dict(status='completed',at=now(),fits=216,
        history400_reuses_main=True,test_performance_read=False,
        checkpoint_hashes=[dict(session_id=r['session_id'],encoder=r['encoder'],family=r['family'],
            history_ms=r['history_ms'],sha256=r['checkpoint_sha256']) for r in reports]))
    spawn_workers(module,arguments,queue,'extract')
    hashes={}
    for session,encoder,family,seed,history in history_tasks(config):
        directory=fit_path(root,session,encoder,family,seed,history)
        report=read_json(directory/'extracted'/'EXTRACTION_COMPLETE.json');assert report['status']=='completed'
        hashes.update(report['artifact_hashes'])
    write_json(root/'HISTORY_EXTRACTION_COMPLETE.json',dict(status='completed',at=now(),fits=216,
        artifact_hashes=hashes,scheduling='all216fits_before_any_history_test_extraction'))


def main() -> None:
    parser=argparse.ArgumentParser();actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare',action='store_true');actions.add_argument('--run',action='store_true')
    actions.add_argument('--worker',type=int);parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--phase',choices=('train','extract'));parser.add_argument('--queue',required=True)
    args=parser.parse_args()
    if args.prepare:
        prepare(args.queue)
    elif args.run:
        run(args.queue)
    else:
        assert args.phase is not None;worker(args.phase,args.queue,args.worker)


if __name__=='__main__':
    main()
