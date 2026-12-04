"""One persistent, exclusive worker for the additional frozen forwards."""
import fcntl
import os
import subprocess
import sys
import time
from src.scripts.wait_phasec_gpu import snapshot
from src.scripts.wait_reaching_phasec3_gpus import idle_devices
from src.body.data.reaching_aer_benchmark.contracts import timestamp
from .core import *

def run(a):
    q=a.out/'gpu';q.mkdir(exist_ok=True)
    if not os.environ.get('TMUX'):raise RuntimeError('Persistent tmux required')
    lock=(q/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (a.out/'perturb/complete.json').exists():return
    verify(a.out/'perturbation_source_lock.json');log=q/'processes.jsonl'
    due=datetime.fromisoformat(a.first_check).timestamp() if a.first_check else time.time()
    state=q/'state.json'
    if state.exists() and read(state)['status']=='waiting':due=max(due,read(state)['next_check'])
    while True:
        write_json(state,dict(status='waiting',next_check=due,utc=timestamp()))
        while time.time()<due:time.sleep(min(60,max(0,due-time.time())))
        at=time.time()
        try:cards=snapshot();free=idle_devices(cards);error=''
        except (OSError,ValueError,subprocess.SubprocessError) as exc:cards=[];free=[];error=str(exc)
        event(q/'cards.jsonl',cards=cards,selected=free,error=error,unix=at)
        if free:break
        due=at+1800
    card=free[0];env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'],OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
    argv=[sys.executable,'-m','src.scripts.indy_distribution_drift.perturb','--run-id',a.run_id]
    write_json(state,dict(status='running',device=card,argv=argv,utc=timestamp()))
    event(log,action='start',device=card,argv=argv,tmux=os.environ['TMUX'])
    start=time.monotonic()
    with (q/'perturb.log').open('a') as f:r=subprocess.run(argv,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    event(log,action='exit',exit_code=r.returncode,seconds=time.monotonic()-start,device=card,argv=argv)
    write_json(state,dict(status='complete' if r.returncode==0 else 'failed',exit_code=r.returncode,utc=timestamp()))
    if r.returncode:raise SystemExit(r.returncode)
if __name__=='__main__':run(args(__doc__,lambda p:p.add_argument('--first-check')))
