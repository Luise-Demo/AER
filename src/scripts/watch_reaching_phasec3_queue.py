"""Wake a tmux waiter on a terminal queue event; never queries GPU utilization."""
from __future__ import annotations
import argparse
import ctypes
import datetime as dt
from src.body.utils import artifact_json as json
import os
from pathlib import Path
import select
import subprocess
from src.body.data.reaching_phasec import read_json


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--queue',required=True)
    parser.add_argument('--channel',required=True);args=parser.parse_args()
    directory=Path(args.queue).resolve();path=directory/'gpu_waiter_state.json'
    libc=ctypes.CDLL(None,use_errno=True);fd=libc.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
    if fd<0 or libc.inotify_add_watch(fd,os.fsencode(directory),0x00000008|0x00000080)<0:
        raise OSError(ctypes.get_errno(),'Could not register completion event')
    first=True;previous=None
    while True:
        if not first:
            readable,_,_=select.select([fd],[],[],3600)
            if readable and path.name.encode() not in os.read(fd,1024*1024):
                continue
        first=False
        if not path.exists():
            continue
        state=read_json(path);serialized=json.dumps(state,sort_keys=True)
        if serialized!=previous:
            with (directory/'observed_gpu_states.jsonl').open('a') as handle:
                handle.write(json.dumps(dict(observed_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                    queue=directory.name,state=state))+'\n')
            previous=serialized
        if state['status'] in ('completed','failed'):
            subprocess.run(['tmux','wait-for','-S',args.channel],check=True)
            return


if __name__=='__main__':
    main()
