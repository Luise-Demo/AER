"""Single persistent GPU dispatcher with checkpoint recovery and two global barriers."""
import fcntl
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from src.scripts.wait_phasec_gpu import snapshot
from src.scripts.wait_reaching_phasec3_gpus import idle_devices
from .spec import *

def run(a):
    out=a.out;q=out/'queue';q.mkdir(exist_ok=True)
    if not os.environ.get('TMUX'):raise RuntimeError('tmux required')
    guard=(q/'worker.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (q/'verified_delivery.json').exists():return
    verify(out/'implementation_lock.json')
    verify(out/'models/implementation_recovery.json')
    state=lambda status,**kw:write_json(q/'state.json',dict(status=status,utc=timestamp(),**kw))
    event(q/'controller.jsonl',action='start',tmux=os.environ['TMUX'],command=sys.orig_argv,cwd=str(ROOT))
    checks=q/'gpu_checks.jsonl'
    due=datetime.fromisoformat(a.first_check).timestamp() if a.first_check else time.time()
    restarting_failure=(q/'state.json').exists() and read(q/'state.json')['status']=='failed'
    if checks.exists() and not restarting_failure:due=max(due,read_last(checks)['unix']+1800)
    try:
        while True:
            state('waiting_for_gpu',next_check_unix=due)
            while time.time()<due:time.sleep(min(60,max(0,due-time.time())))
            now=time.time()
            try:cards=snapshot();idle=idle_devices(cards);error=None
            except (OSError,ValueError,subprocess.SubprocessError) as e:cards=[];idle=[];error=str(e)
            event(checks,unix=now,cards=cards,selected=idle,error=error)
            if idle:break
            due=now+1800
        write_json(q/'devices.json',dict(cards=idle,utc=timestamp(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()))
        def invoke(module,options=(),card=None):
            argv=[sys.executable,'-m','src.scripts.indy_code_teacher.'+module,'--run-id',a.run_id,*options]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'] if card else '',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1',MPLCONFIGDIR=str(q/'mpl'))
            label='_'.join((module,*(s.lstrip('-') for s in options)));file=q/(label+'.log')
            for attempt in range(1,4):
                start=time.time()
                event(q/'processes.jsonl',action='start',job=label,argv=argv,attempt=attempt,uuid=env['CUDA_VISIBLE_DEVICES'],physical=card['index'] if card else None)
                with file.open('a') as f: res=subprocess.run(argv,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
                event(q/'processes.jsonl',action='exit',job=label,argv=argv,attempt=attempt,uuid=env['CUDA_VISIBLE_DEVICES'],seconds=time.time()-start,exit_code=res.returncode)
                if not res.returncode:return
                log=file.read_text(errors='replace')[-6000:].lower()
                retry=(res.returncode<0 or any(x in log for x in ('out of memory','temporarily unavailable','input/output error','device lost')))
                if not retry or attempt==3:raise RuntimeError(f'{label} exited {res.returncode}: {file}')
                time.sleep(5)
        def batch(module,options):
            tasks=queue.Queue()
            for b in BRANCHES:
                for z in SEEDS:tasks.put(['--branch',b,'--seed',str(z),*options])
            def worker(card):
                while True:
                    try:job=tasks.get_nowait()
                    except queue.Empty:return
                    invoke(module,job,card)
            with ThreadPoolExecutor(max_workers=len(idle)) as e:list(e.map(worker,idle))
        if not (out/'models_sealed.json').exists():
            state('gpu_pilot',devices=idle)
            for card in idle:invoke('gpu_smoke',card=card)
            state('training',devices=idle);batch('train_receipt_fix',[])
            state('source_validation');batch('predict',['--stage','select']);invoke('seals',['select'])
        if not (out/'predictions_sealed.json').exists():
            state('source_diagnosis');batch('predict',['--stage','late'])
            state('neural_test');batch('predict',['--stage','test']);invoke('seals',['predictions'])
        state('neural_replay');batch('replay',[])
        state('scoring');invoke('score')
        state('analysis');invoke('analyze');invoke('budget');invoke('report');invoke('audit')
        assert read(a.report/'completion_audit.json')['status']=='passed'
        write_json(q/'verified_delivery.json',dict(status='passed',exit_code=0,report=digest(a.report/'REPORT.md'),audit=digest(a.report/'completion_audit.json'),utc=timestamp()))
        state('complete');event(q/'controller.jsonl',action='exit',exit_code=0)
    except BaseException as e:
        state('failed',error=str(e));event(q/'controller.jsonl',action='exit',exit_code=1,error=str(e));raise

def read_last(path):
    import json
    return json.loads(path.read_text().splitlines()[-1])
if __name__=='__main__':run(args(__doc__,lambda p:p.add_argument('--first-check')))
