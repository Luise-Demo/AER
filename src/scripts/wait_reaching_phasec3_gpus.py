"""One global availability query per 30 minutes; use each currently idle GPU once."""
from __future__ import annotations
import argparse
import datetime as dt
import fcntl
import os
from pathlib import Path
import subprocess
import time
from src.body.data.reaching_phasec import digest,read_json,write_json
from src.scripts.wait_phasec_gpu import snapshot


def latest_query(root: Path) -> float:
    values=[]
    for path in (root/'queues').glob('*/gpu_waiter_state.json'):
        record=read_json(path)
        if 'checked_at' in record:
            values.append(dt.datetime.fromisoformat(record['checked_at']).timestamp())
    return max(values,default=0.)


def idle_devices(records: list[dict]) -> list[dict]:
    return [g for g in records if g['utilization']<=10 and g['used_mb']<=2048 and
            g['total_mb']-g['used_mb']>=20000 and not g['compute_process']]


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True)
    parser.add_argument('--first-query-at',required=True);args=parser.parse_args()
    queue=Path(args.root).resolve();root=queue.parent.parent
    lock=(queue/'gpu_waiter.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    earliest=dt.datetime.fromisoformat(args.first_query_at).timestamp()
    global_lock=(root/'GPU_QUERY_SCHEDULE.lock').open('a')
    state_path=queue/'gpu_waiter_state.json'
    while True:
        fcntl.flock(global_lock,fcntl.LOCK_EX)
        next_query=max(earliest,latest_query(root)+1800)
        if time.time()<next_query:
            fcntl.flock(global_lock,fcntl.LOCK_UN)
            time.sleep(min(60,next_query-time.time()));continue
        ready=read_json(queue/'FORMAL_RUN_READY.json')
        assert ready['tests_passed'] is True
        for path,expected in ready['artifact_hashes'].items():
            assert digest(Path(path))==expected,f'Changed readiness: {path}'
        checked=dt.datetime.now(dt.timezone.utc)
        state=dict(checked_at=checked.isoformat(),next_query_at=(checked+dt.timedelta(seconds=1800)).isoformat())
        try:
            state['gpus']=snapshot();idle=idle_devices(state['gpus'])
            state.update(status='running' if idle else 'waiting_for_gpu',selected_gpus=idle)
        except (subprocess.SubprocessError,OSError,ValueError) as error:
            idle=[];state.update(status='query_error',error=str(error))
        write_json(state_path,state);fcntl.flock(global_lock,fcntl.LOCK_UN)
        if not idle:
            continue
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=','.join(g['uuid'] for g in idle),
            OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
            MPLCONFIGDIR='/tmp/phasec3-mpl',PYTHONUNBUFFERED='1')
        with (queue/'formal.log').open('a') as handle:
            result=subprocess.run(ready['command'],cwd=ready['cwd'],env=env,stdout=handle,stderr=subprocess.STDOUT)
        state.update(status='completed' if result.returncode==0 else 'failed',returncode=result.returncode,
            finished_at=dt.datetime.now(dt.timezone.utc).isoformat())
        write_json(state_path,state);return


if __name__=='__main__':
    main()
