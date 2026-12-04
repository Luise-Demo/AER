"""Registered roles, conditions, and content-addressed artifacts."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import numpy as np
from src.scripts.indy_context_calibration.common import (
    ROOT, O, TC, confirmed as _confirmed, dataset, digest, event, identity, read, rel,
    table, tensor_hash, timestamp, write_json,
)

INTERVALS = dict(base=(60,180), warm=(120,180), fit=(60,108), local=(108,120),
                 P=(60,240), Q=(180,240), select=(180,240), late=(240,300), test=(60,None))
PERMISSIONS = dict(train={'base','warm','fit','local','P','Q','late'},
                   validation={'fit','local','select','late'}, test={'test'})
CONDITIONS = ('C-MSE-1000','C-MSE-8600','C-KD01-1000','C-KD1-1000')
SHARED = ('S-MSE-1000','S-KD01-1000','S-KD1-1000')
STATIC = ('I-MSE-2000','I-MSE-9600')
DIRECT = ('D-MSE-4000','D-MSE-11600')
NATIVE = (*CONDITIONS,*SHARED,*STATIC,*DIRECT,'MOM','F0')
SWAPS = ('day','zero','student_mean','teacher_mean','nearest','farthest','random')
CHOICES = dict(kd=CONDITIONS[2:], mse=CONDITIONS[:2], static=(*SHARED,*STATIC), direct=DIRECT)
BRANCHES = ('B1','B19')
SEEDS = (0,1,2)
BATCH = 192
GEN = ('qx.','qz.','head.')
FIRST = 'indy_20160407_02'

def args(description, extra=None):
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument('--run-id',default='20261126')
    if extra: extra(parser)
    a=parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',a.run_id): raise ValueError('Invalid run ID')
    a.out=ROOT/'outputs/reaching'/('indy_code_teacher_'+a.run_id)
    a.report=ROOT/'reports'/a.out.name
    return a

def coordinate(p):
    p.add_argument('--branch',choices=BRANCHES,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)

def day(s): return s.split('_')[1]

def roles(out): return read(out/'registry.json')['roles']

def members(out,role): return sorted(s for s,r in roles(out).items() if r==role)

def arrhash(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256(str((a.dtype.str,a.shape)).encode())
    h.update(memoryview(a).cast('B'))
    return h.hexdigest()

def save_np(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**arrays)
    os.replace(tmp,path)

def modelroot(out,branch,seed): return out/'models'/branch/f'seed{seed}'

def grid(out,sid,stage):
    with np.load(out/'grids'/sid/(stage+'.npz')) as f: return f['relative_ms']

def verify(lock):
    info=read(lock)
    if info['status']!='locked': raise PermissionError(str(lock))
    for name,h in info['files'].items():
        if digest(ROOT/name)!=h: raise ValueError(f'Changed sealed file {name}')
    return digest(lock)

def seal(path,paths,kind):
    files={rel(p):digest(p) for p in sorted(set(paths))}
    if not files: raise ValueError('Empty seal')
    confirmed(path,dict(status='locked',kind=kind,files=files))
    return digest(path)

def expected_keys():
    return [(c,k) for c in CONDITIONS for k in SWAPS]+[(c,'day') for c in NATIVE if c not in CONDITIONS]

def confirmed(path,content):
    return _confirmed(path,json.loads(json.dumps(content)))
