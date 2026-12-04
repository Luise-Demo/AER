"""Persistent tmux queue. One device snapshot per half-hour while waiting."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib.metadata import version
import fcntl
import platform
import queue
import shlex
import subprocess
import sys
import time
from .common import *
from src.scripts.wait_phasec_gpu import snapshot
from src.scripts.wait_reaching_phasec3_gpus import idle_devices


def main(a):
    out=a.out; q=out/'queue';q.mkdir(exist_ok=True); guard=(q/'worker.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not os.environ.get('TMUX'):raise RuntimeError('Persistent tmux required')
    lock=protocol(out); cfg=inputs(out);state=q/'state.json'
    base_env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(q/'mpl'),PYTHONUNBUFFERED='1')
    envinfo=dict(host=platform.node(),python=sys.version,executable=sys.executable,packages={k:version(k) for k in ('torch','numpy','scipy','h5py','pandas','matplotlib')},tz=os.environ.get('TZ','host'),tmux=os.environ['TMUX'],protocol=lock,command=sys.orig_argv,torch_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    event(q/'starts.jsonl',**envinfo)
    if (q/'verified_delivery.json').exists():return
    due=datetime.fromisoformat(a.first_check).timestamp() if a.first_check else 0.
    checks=q/'gpu_checks.jsonl'
    if checks.exists(): due=max(due,float(json.loads(checks.read_text().splitlines()[-1])['checked_unix'])+1800)
    while True:
        write_json(state,dict(status='waiting_for_gpu',next_check_unix=due,utc=timestamp()))
        while time.time()<due: time.sleep(min(60,max(0,due-time.time())))
        now=time.time();cards=[]
        try:
            cards=snapshot();idle=idle_devices(cards);error=None
        except (subprocess.SubprocessError,OSError,ValueError) as e:
            idle=[];error=str(e)
        event(checks,checked_unix=now,cards=cards,error=error,selected=idle)
        if idle: break
        due=now+1800
    write_json(q/'devices.json',dict(host=platform.node(),cuda_index_per_worker=0,selected=idle,utc=timestamp(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()))
    def invoke(module,options,card=None):
        argv=[sys.executable,'-m','src.scripts.indy_context_calibration.'+module,'--run-id',a.run_id,*options]
        env=base_env.copy();env['CUDA_VISIBLE_DEVICES']=card['uuid'] if card else ''
        label='_'.join([module,*[s.strip('-') for s in options]]);log=q/(label+'.log');events=q/(label+'_attempts.jsonl');start=time.time()
        event(events,stage='start',argv=argv,cwd=str(ROOT),uuid=env['CUDA_VISIBLE_DEVICES'],physical_index=card['index'] if card else None)
        with log.open('a') as f: result=subprocess.run(argv,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        event(events,stage='exit',returncode=result.returncode,seconds=time.time()-start,argv=argv,uuid=env['CUDA_VISIBLE_DEVICES'])
        if result.returncode: raise RuntimeError(f'{label} exited {result.returncode}. See {log}')
    def gpu_batch(module,jobs):
        pending=queue.Queue()
        for options in jobs: pending.put(options)
        def worker(card):
            while True:
                try: options=pending.get_nowait()
                except queue.Empty:return
                invoke(module,options,card)
        with ThreadPoolExecutor(max_workers=len(idle)) as executor:
            list(executor.map(worker,idle))
    try:
        write_json(state,dict(status='training',utc=timestamp(),devices=idle))
        if not (out/'queue/gpu_pilot.json').exists():
            invoke('pilot',['--gpu-check'],idle[0])
        if not (out/'models_sealed.json').exists():gpu_batch('train',[['--seed',str(i)] for i in cfg['seeds']]);invoke('seal',['models'])
        write_json(state,dict(status='predicting',utc=timestamp(),devices=idle))
        if not (out/'predictions_sealed.json').exists():
            gpu_batch('predict',[['--part',p,'--seed',str(i)] for p in ('A','B') for i in cfg['seeds']]);invoke('seal',['predictions'])
        write_json(state,dict(status='scoring',utc=timestamp()));invoke('score',[]);invoke('report',[])
        from .seal import verify_files
        audit=read(a.report/'completion_audit.json');assert audit['status']=='complete';verify_files(audit)
        write_json(q/'verified_delivery.json',dict(status='complete',exit_code=0,utc=timestamp(),report_sha256=digest(a.report/'REPORT.md'),audit_sha256=digest(a.report/'completion_audit.json')))
        write_json(state,dict(status='complete',utc=timestamp()))
    except BaseException as e:
        write_json(state,dict(status='failed',utc=timestamp(),error=str(e)));raise


if __name__=='__main__': main(arguments('Wait for available GPUs and execute through delivery verification',lambda p:p.add_argument('--first-check')))
