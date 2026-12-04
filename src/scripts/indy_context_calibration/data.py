"""Timestamp-only planning and restricted source data access."""
from __future__ import annotations
from dataclasses import dataclass
import h5py
import numpy as np
import torch
from src.body.data.reaching_aer_benchmark.io import NeuralReader, behavior_at
from src.body.data.reaching_aer_benchmark.contracts import NeuralContext
from .common import TC, dataset, SOURCES


def times(sid):
    with h5py.File(dataset(sid),'r') as f:
        return np.asarray(f['t'],np.float64).ravel()


def positions(t, ends):
    # Same grid and binary-search convention as behavior_at, using timestamps only.
    g=TC.behavior_grid_ms/1000
    target=ends+TC.behavior_lag_ms/1000
    k=np.floor((target-t[0])/g+1e-10).astype(int)
    points=(t[0]+k*g)[:,None]+np.array([-1,0,1,2])[None]*g
    upper=np.searchsorted(t,points,side='left').clip(1,len(t)-1)
    lower=upper-1
    support=np.column_stack((t[lower[:,0]],t[upper[:,-1]]))
    valid=(points[:,0]>=t[0]) & (points[:,-1]<=t[-1])
    return lower,upper,support,valid


def legal_grid(t,start_ms,stop_s):
    ms=np.arange(start_ms,int(np.ceil((stop_s-t[0])*1000)),20,dtype=np.int64)
    ends=t[0]+ms/1000
    _,_,support,valid=positions(t,ends)
    a=t[0]+start_ms/1000
    valid &= (TC.neural_support(ends)[:,0]>=a) & (ends<stop_s) & (support[:,0]>=a) & (support[:,1]<stop_s)
    return ms[valid], ends[valid]


def slot_ms(j): return 180000+5000*j+600+20*np.arange(192,dtype=np.int64)


def slot_session(n,j):
    return SOURCES[0 if n==1 else (j//6+j%6)%6]


def union(intervals):
    result=[]
    for a,b in sorted(map(tuple,intervals)):
        if result and a<=result[-1][1]: result[-1][1]=max(result[-1][1],float(b))
        else: result.append([float(a),float(b)])
    return np.asarray(result,dtype=np.float64)


def checked_support(t,ends,allowed):
    lo,hi,support,valid=positions(t,ends)
    neural=TC.neural_support(ends)
    if not (valid.all() and np.all(neural[:,0]>=allowed[0]) and np.all(neural[:,1]<allowed[1]) and np.all(support[:,0]>=allowed[0]) and np.all(support[:,1]<allowed[1])):
        raise PermissionError('Complete raw support exceeds half-open slot')
    ids=np.unique(np.r_[lo.ravel(),hi.ravel()]); return support,ids


def bounded_labels(reader,t,ends,allowed):
    if reader.ledger.roles.get(reader.session)!='train': raise PermissionError('Training source permission required')
    support,ids=checked_support(t,ends,allowed)
    yy=[]
    for start in range(0,len(ends),192):
        batch=ends[start:start+192]
        y,actual=behavior_at(reader.path,batch,TC,reader.ledger,allowed=allowed,purpose='bounded_source_fit')
        np.testing.assert_array_equal(actual,support[start:start+192]); yy.append(y)
    return np.concatenate(yy),ids


def prefix(reader,seconds,device):
    # One bounded read across the authorised prefix. Keep the historical chunk clock exactly.
    intervals=np.asarray([[reader.start+j,reader.start+j+4] for j in range(0,seconds,4)])
    tt=tuple(a+np.arange(28,4000,4)/1000 for a,_ in intervals)
    values=torch.from_numpy(reader.counts(np.concatenate(tt),allowed=(reader.start,reader.start+seconds),purpose='context')).to(device)
    return NeuralContext(tuple(values.split(len(tt[0]))),intervals,tt,float(seconds),TC.sha256)


@dataclass
class WindowData:
    counts: torch.Tensor
    indices: torch.Tensor
    y: torch.Tensor | None

    def x(self,idx):
        return self.counts[self.indices[idx,None]+torch.arange(-99,1,device=self.counts.device)]


def timeline(reader,ends,allowed,device,*,a_replay=False,normalization_interval=False,purpose='query'):
    indices=np.rint((ends-reader.start)/.004).astype(int)
    first=indices[0]-99; last=indices[-1]
    if a_replay:
        first=int(np.floor((ends[0]-reader.start)/.004))-99
    if normalization_interval:
        first=15007; last=44999  # [60,180) s, complete 28 ms count boxes
    ticks=np.arange(first,last+1)
    count_times=reader.start+ticks*.004 if a_replay else reader.start+(ticks*4)/1000
    counts=reader.counts(count_times,allowed=allowed,purpose=purpose)
    return WindowData(torch.from_numpy(counts).to(device),torch.as_tensor(indices-first,device=device),None)


def source_item(sid,ms,allowed_ms,ledger,device,*,base=False,expected_indices=None):
    reader=NeuralReader(dataset(sid),TC,ledger); t=times(sid)
    allowed=tuple(t[0]+m/1000 for m in allowed_ms); ends=t[0]+ms/1000
    y,indices=bounded_labels(reader,t,ends,allowed)
    if expected_indices is not None:
        np.testing.assert_array_equal(indices,expected_indices)
    data=timeline(reader,ends,allowed,device,normalization_interval=base,purpose='bounded_source_fit')
    data.y=torch.as_tensor(y,device=device,dtype=torch.float32)
    return data
