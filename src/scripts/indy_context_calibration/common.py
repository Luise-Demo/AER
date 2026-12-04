from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from dataclasses import asdict
import numpy as np
import torch
from src.body.data.reaching_aer_benchmark.contracts import (TimeContract, AccessLedger, identity, digest, timestamp, write_json)
from src.scripts.indy_aer_diagnosis import PROJECT as ROOT, ORIGINAL as O, DEFAULT as D, MOMENTS

TC = TimeContract()
GROUPS = {1:'G1_static', 2:'G2_joint_source_raw', 3:'G3_fixed_source_raw',
          4:'G4_fixed_source_mask', 5:'G5_fixed_self_mask', 6:'G6_joint_self_mask'}
ARCH = ('six_context_full','six_context_residual')
SOURCES = ['indy_20160407_02','indy_20160411_01','indy_20160418_01','indy_20160419_01','indy_20160420_01','indy_20160426_01']


def arguments(description, extra=None):
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument('--run-id', default='20261125')
    if extra:
        extra(parser)
    args=parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.run_id):
        raise ValueError('Invalid run id')
    args.out=ROOT/'outputs/reaching'/('indy_context_calibration_'+args.run_id)
    args.report=ROOT/'reports'/args.out.name
    return args


def read(path):
    return json.loads(Path(path).read_text())


def rel(path):
    return str(Path(path).relative_to(ROOT))


def table(path, rows):
    rows=list(rows)
    if not rows:
        raise ValueError(f'Empty table {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.csv.tmp')
    with temp.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]); w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})
    temp.replace(path)


def event(path, **values):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(dict(utc=timestamp(),**values),allow_nan=False)+'\n')


def confirmed(path, content):
    if path.exists():
        if read(path)!=content: raise ValueError(f'Resumed artifact differs {path}')
    else: write_json(path,content,exclusive=True)


def tensor_hash(state):
    h=hashlib.sha256()
    for name,t in sorted(state.items()):
        v=t.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name,str(v.dtype),v.shape]).encode()); h.update(v.tobytes())
    return h.hexdigest()


def cuda(training):
    if not os.environ.get('TMUX') or not torch.cuda.is_available():
        raise RuntimeError('Formal calculation requires CUDA in tmux')
    torch.cuda.set_device(0); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.enabled=training; torch.backends.cudnn.benchmark=False
    torch.cuda.reset_peak_memory_stats()
    return torch.device('cuda:0')


def resources(start):
    torch.cuda.synchronize()
    return dict(device='cuda:0',uuid=os.environ['CUDA_VISIBLE_DEVICES'],name=torch.cuda.get_device_name(),
                cudnn=torch.backends.cudnn.enabled,tf32=False,seconds=time.perf_counter()-start,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                torch=torch.__version__,cuda=torch.version.cuda,command=[sys.executable,*sys.orig_argv[1:]])


def inputs(out):
    return read(out/'config.json')


def bkeys():
    keys=['Frozen','Moments']
    for n in (1,6):
        keys.append(f'n{n}.G1_static.one.static')
        for i in range(2,7):
            for gate in (('native','one') if i in (2,6) else ('one',)):
                for code in ('day','zero','mean'):
                    keys.append(f'n{n}.{GROUPS[i]}.{gate}.{code}')
        keys.append(f'n{n}.{GROUPS[5]}.one.wrong')
    assert len(keys)==48
    return keys


def akeys():
    return [f'{name}.{gate}.{code}' for name in ARCH for gate in (('native','one') if name==ARCH[0] else ('one',)) for code in ('day','zero','mean')]


def pred_path(out,part,job,sid,key):
    return out/part/'predictions'/job/sid/(key+'.npz')


def protocol(out):
    lock=read(out/'protocol_lock.json')
    if lock['status']!='locked': raise PermissionError('Protocol lock missing')
    for p,sha in lock['files'].items():
        if digest(ROOT/p)!=sha: raise PermissionError(f'Protocol changed: {p}')
    return digest(out/'protocol_lock.json')


def dataset(sid):
    return ROOT/'data/raw/odoherty_sabes_reaching'/(sid+'.mat')


def locate_archive(name):
    path=Path(name)
    if path.is_relative_to(ROOT): return path
    for marker in ('outputs','src','reports','data','configs'):
        if marker in path.parts: return ROOT.joinpath(*path.parts[path.parts.index(marker):])
    raise ValueError(name)
