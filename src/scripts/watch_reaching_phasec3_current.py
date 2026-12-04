"""Hourly stage monitoring; reserve GPU once for extraction, then CPU diagnostics."""
from __future__ import annotations
import datetime as dt
import argparse
import ctypes
import os
from pathlib import Path
import select
import subprocess
import sys
import time
from src.body.data.reaching_phasec import read_json,write_json
from src.body.data.reaching_phasec3 import configuration


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--source-queue',default='sources_C_v1')
    args=parser.parse_args()
    _,root=configuration();state_path=root/'queues'/args.source_queue/'gpu_waiter_state.json'
    destination=root/'CURRENT_STAGE_WATCHER.json'
    # Completion events advance stages promptly without querying training/GPU progress.
    libc=ctypes.CDLL(None,use_errno=True)
    descriptor=libc.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
    if descriptor<0:
        raise OSError(ctypes.get_errno(),'Cannot watch experiment completion events')
    mask=0x00000008|0x00000080  # CLOSE_WRITE and MOVED_TO
    for directory in (root,state_path.parent):
        if libc.inotify_add_watch(descriptor,os.fsencode(directory),mask)<0:
            raise OSError(ctypes.get_errno(),'Cannot watch stage directory')
    first=True;next_progress=time.monotonic()+3600
    while True:
        if not first:
            available,_,_=select.select([descriptor],[],[],max(0,next_progress-time.monotonic()))
            if available:
                events=os.read(descriptor,1024*1024)
                if b'gpu_waiter_state.json' not in events and b'SOURCE_C_TRAINING_COMPLETE.json' not in events:
                    continue
            elif time.monotonic()>=next_progress:
                next_progress=time.monotonic()+3600
        first=False
        if not state_path.exists():
            continue
        state=read_json(state_path)
        if state['status']=='failed':
            write_json(destination,dict(status='source_training_failed',source_state=state));return
        if state['status']!='completed':
            write_json(destination,dict(status='waiting_for_source_training',
                at=dt.datetime.now(dt.timezone.utc).isoformat(),poll_seconds=3600));continue
        assert read_json(root/'SOURCE_C_TRAINING_COMPLETE.json')['status']=='completed'
        from src.scripts.wait_reaching_phasec3_gpus import latest_query
        earliest=dt.datetime.fromtimestamp(latest_query(root)+1800,dt.timezone.utc)
        earliest=max(earliest,dt.datetime.now(dt.timezone.utc))
        env=os.environ.copy();env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
        with (root/'logs'/'extract_C_waiter_v1.log').open('a') as handle:
            command=[sys.executable,'-u','-m','src.scripts.wait_phasec_gpu',
                '--root',str(root/'queues'/'extract_C_v1'),'--first-query-at',earliest.isoformat()]
            subprocess.run(command,env=env,stdout=handle,stderr=subprocess.STDOUT,check=True)
        extraction=read_json(root/'queues'/'extract_C_v1'/'gpu_waiter_state.json')
        if extraction['status']!='completed':
            write_json(destination,dict(status='extraction_failed',extraction_state=extraction));return
        with (root/'logs'/'diagnose_C_v1.log').open('a') as handle:
            command=[sys.executable,'-u','-m','src.scripts.diagnose_reaching_phasec3_sources','--family','C']
            result=subprocess.run(command,env=env,stdout=handle,stderr=subprocess.STDOUT)
        write_json(destination,dict(status='ready_for_actual_current_review' if result.returncode==0 else
            'diagnostics_failed',returncode=result.returncode,at=dt.datetime.now(dt.timezone.utc).isoformat()))
        return


if __name__=='__main__':
    main()
