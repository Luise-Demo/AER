"""Schedule unchanged source fits on separately reserved GPUs with exclusive fit locks."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import unittest
from src.body.data.reaching_phasec import digest,read_json,write_json,write_csv
from src.body.data.reaching_phasec3 import configuration,panel,load_panel_data
from src.body.trainers.reaching_phasec3 import train_source,fit_path,now
from src.scripts.run_reaching_phasec3_sources import verify_manifest


@contextmanager
def exclusive_fit(path: Path):
    path.mkdir(parents=True,exist_ok=True)
    with (path/'parallel_fit.lock').open('a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.flock(handle,fcntl.LOCK_UN)


def tasks(config: dict,stage: str) -> list[tuple]:
    return [(session,encoder,stage,seed,400) for session in panel(config)
            for seed in config['phaseC3']['seeds'] for encoder in config['phaseC3']['encoders']]


def verify_completed(destination: Path) -> dict|None:
    path=destination/'FIT_COMPLETE.json'
    if not path.exists():
        return None
    report=read_json(path)
    assert report['status']=='completed'
    assert report['contract_sha256']==digest(destination/'contract.json')
    assert report['checkpoint_sha256']==digest(destination/'best_checkpoint.pt')
    return report


def worker(stage: str,queue_name: str,slot: int) -> None:
    config,root=configuration();data=None;cached=None
    for session,encoder,family,seed,history in tasks(config,stage):
        destination=fit_path(root,session,encoder,family,seed,history)
        with exclusive_fit(destination) as acquired:
            if not acquired or verify_completed(destination) is not None:
                continue
            if cached!=session:
                data=load_panel_data(config,session);cached=session
            write_json(root/'queues'/queue_name/f'worker_{slot}.json',dict(status='training',at=now(),
                session_id=session,encoder=encoder,family=family,seed=seed,history_ms=history,
                cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES']))
            train_source(config,data,encoder,family,seed,history)
    write_json(root/'queues'/queue_name/f'worker_{slot}.json',dict(status='completed',at=now()))


def prepare(stage: str,queue_name: str) -> None:
    _,root=configuration()
    verify_manifest(root/'queues'/'sources_C_v1'/'CPU_VERIFICATION.json')
    suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_reaching_phasec3_parallel')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()
    paths=[Path(__file__),Path('src/scripts/wait_reaching_phasec3_gpus.py'),
           Path('tests/test_reaching_phasec3_parallel.py'),
           root/'queues'/'sources_C_v1'/'CPU_VERIFICATION.json']
    original=read_json(paths[-1]);hashes=original['artifact_hashes'].copy()
    hashes.update({str(path.resolve()):digest(path) for path in paths})
    queue=root/'queues'/queue_name
    write_json(queue/'CPU_VERIFICATION.json',dict(status='passed',at=now(),tests_run=result.testsRun,
        artifact_hashes=hashes,unchanged_model_trainer_and_config=True,stage=stage,
        scheduling_only=True,checkpoint_resume='unchanged trainer; last completed epoch'))
    hashes[str((queue/'CPU_VERIFICATION.json').resolve())]=digest(queue/'CPU_VERIFICATION.json')
    write_json(queue/'FORMAL_RUN_READY.json',dict(tests_passed=True,artifact_hashes=hashes,
        cwd=str(Path.cwd()),command=[sys.executable,'-u','-m',__name__ if __name__!='__main__' else
        'src.scripts.run_reaching_phasec3_parallel_sources','--run','--stage',stage,'--queue',queue_name]))


def run(stage: str,queue_name: str) -> None:
    config,root=configuration();queue=root/'queues'/queue_name
    verify_manifest(queue/'CPU_VERIFICATION.json')
    if stage!='C':
        review=read_json(root/'CURRENT_LATENT_REVIEW_LOCK.json')
        assert review['status']=='reviewed_and_locked'
        for path,expected in review['artifact_hashes'].items():
            assert digest(Path(path))==expected
    if stage=='F':
        assert read_json(root/'SOURCE_D_TRAINING_COMPLETE.json')['status']=='completed'
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(devices)==len(set(devices)) and all(d.startswith('GPU-') for d in devices)
    handles=[];processes=[]
    try:
        for slot,device in enumerate(devices):
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=device
            handle=(queue/f'worker_{slot}.log').open('a');handles.append(handle)
            command=[sys.executable,'-u','-m','src.scripts.run_reaching_phasec3_parallel_sources',
                '--worker',str(slot),'--stage',stage,'--queue',queue_name]
            processes.append(subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT))
        codes=[process.wait() for process in processes]
        if any(codes):
            raise RuntimeError(f'GPU workers failed: {codes}; preserve epoch checkpoints for recovery')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
        for handle in handles:
            handle.close()
    rows=[];hashes={}
    for session,encoder,family,seed,history in tasks(config,stage):
        destination=fit_path(root,session,encoder,family,seed,history)
        item=verify_completed(destination);assert item is not None
        rows.append(dict(session_id=session,encoder=encoder,family=stage,seed=seed,history_ms=400,
            path={'C':'current','D':'direct','F':'learned'}[stage],horizon_ms=0,split='validation',
            **item['validation_current']))
        hashes[str(destination/'FIT_COMPLETE.json')]=digest(destination/'FIT_COMPLETE.json')
    assert len(rows)==72
    write_csv(root/f'source_{stage}_validation_current.csv',rows)
    write_json(root/f'SOURCE_{stage}_TRAINING_PROGRESS.json',dict(at=now(),completed=72,total=72,
        test_performance_read=False,scheduling='exclusive_fit_multi_GPU'))
    write_json(root/f'SOURCE_{stage}_TRAINING_COMPLETE.json',dict(status='completed',at=now(),fits=72,
        family=stage,artifact_hashes=hashes,test_performance_read=False,queue=queue_name,
        scheduling='exclusive_fit_multi_GPU',gpu_uuids=devices))


def main() -> None:
    parser=argparse.ArgumentParser();actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare',action='store_true');actions.add_argument('--run',action='store_true')
    actions.add_argument('--worker',type=int);parser.add_argument('--stage',choices=('C','D','F'),required=True)
    parser.add_argument('--queue',required=True);args=parser.parse_args()
    if args.prepare:
        prepare(args.stage,args.queue)
    elif args.run:
        run(args.stage,args.queue)
    else:
        worker(args.stage,args.queue,args.worker)


if __name__=='__main__':
    main()
