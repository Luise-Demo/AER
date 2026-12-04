"""Stage-specific raw/cache capabilities. Test truth has its own sealed entry point."""
from contextlib import contextmanager
import fcntl
import h5py
import numpy as np
import torch
from src.body.data.reaching_aer_benchmark.contracts import AccessLedger, NeuralContext
from src.body.data.reaching_aer_benchmark.io import NeuralReader, behavior_at
from src.scripts.indy_context_calibration.data import prefix, positions, times, timeline, WindowData
from .spec import *

@contextmanager
def cache_lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield

def permit(role,stage,entry):
    permits={'base':{'base'},'warm':{'warm'},'teacher_fit':{'fit'},'teacher_local':{'local'},'student':{'P','Q'},
             'select':{'select'},'diagnosis':{'late'},'infer':{'test'},'score':{'test'}}
    if stage not in PERMISSIONS.get(role,set()) or stage not in permits.get(entry,set()):
        raise PermissionError(f'{role}/{stage}/{entry}')

def source_values(sid,t,ends,bounds,ids,ledger,stage):
    lower,upper,support,ok=positions(t,ends)
    if not (ok.all() and np.all(support[:,0]>=bounds[0]) and np.all(support[:,1]<bounds[1])): raise PermissionError('Behavior bounds')
    np.testing.assert_array_equal(ids,np.unique(np.r_[lower.ravel(),upper.ravel()]))
    ledger.record(sid,'behavior',(support[:,0].min(),support[:,1].max()),allowed=bounds,purpose=stage)
    # HDF5 point selection reads exactly the authorized positions in the registered order.
    coords=np.empty((2*len(ids),2),np.uint64);coords[:,0]=np.repeat([1,2],len(ids));coords[:,1]=np.tile(ids,2)
    with h5py.File(dataset(sid),'r') as f:
        ds=f['finger_pos']; fs=ds.id.get_space();fs.select_elements(coords)
        buf=np.empty(2*len(ids),np.float64);ds.id.read(h5py.h5s.create_simple(buf.shape),fs,buf)
    raw=-10*buf.reshape(2,-1).T;g=.004;target=ends+.050;k=np.floor((target-t[0])/g+1e-10).astype(int)
    gtime=t[0]+k*g;points=gtime[:,None]+np.array([-1,0,1,2])*g
    weight=(points-t[lower])/(t[upper]-t[lower]); lp=raw[np.searchsorted(ids,lower)];up=raw[np.searchsorted(ids,upper)]
    pos=lp+weight[...,None]*(up-lp);v0=(pos[:,2]-pos[:,0])/(2*g);v1=(pos[:,3]-pos[:,1])/(2*g)
    y=v0+((target-gtime)/g)[:,None]*(v1-v0)
    ix=np.unique(np.linspace(0,len(ends)-1,7,dtype=int))
    check,sp=behavior_at(dataset(sid),ends[ix],TC,ledger,allowed=bounds,purpose=stage)
    np.testing.assert_array_equal(y[ix],check);np.testing.assert_array_equal(sp,support[ix])
    if not np.isfinite(y).all():raise ValueError('Nonfinite label')
    return y

def data(out,sid,stage,entry,dev,log):
    role=roles(out)[sid];permit(role,stage,entry)
    if entry=='score':raise PermissionError('Use isolated target scorer')
    if stage=='test' and not (out/'models_sealed.json').exists():raise PermissionError('Unsealed models')
    ledger=AccessLedger(out/'access/raw.jsonl',{sid:role},entry)
    gr=out/'grids'/sid/(stage+'.npz');cache=out/'cache'/sid/(stage+'.npz')
    with cache_lock(cache):
        if not cache.exists():
            with np.load(gr) as f:
                ends=f['endpoints_s']; bounds=tuple(f['bounds_s']); ids=f['position_ids']
                reader=NeuralReader(dataset(sid),TC,ledger)
                d=timeline(reader,ends,bounds,'cpu',purpose=stage)
                result=dict(counts=d.counts.numpy(),indices=d.indices.numpy(),grid_sha=digest(gr))
                if role!='test' and stage!='Q':
                    result['y']=source_values(sid,times(sid),ends,bounds,ids,ledger,stage)
                save_np(cache,**result)
    with np.load(cache) as f:
        assert str(f['grid_sha'])==digest(gr) and ('y' in f)==(role!='test' and stage!='Q')
        obj=WindowData(torch.from_numpy(f['counts']).to(dev),torch.from_numpy(f['indices']).to(dev),
                       torch.from_numpy(f['y']).to(dev) if 'y' in f else None)
    event(log,session=sid,role=role,entry=entry,stage=stage,grid=rel(gr),cache=rel(cache),labels=obj.y is not None)
    return obj

def context(out,sid,seconds,dev,log):
    role=roles(out)[sid]
    if seconds not in (32,60) or seconds==32 and sid!=FIRST:raise PermissionError('Unregistered prefix')
    if role=='test' and not (out/'models_sealed.json').exists():raise PermissionError('Test before selection')
    path=out/'cache'/sid/f'prefix{seconds}.npz'
    with cache_lock(path):
        if not path.exists():
            r=NeuralReader(dataset(sid),TC,AccessLedger(out/'access/raw.jsonl',{sid:role},'neural_prefix'))
            c=prefix(r,seconds,'cpu')
            save_np(path,counts=torch.stack(c.chunks).numpy(),intervals=c.intervals_s,times=np.stack(c.endpoint_times_s))
    with np.load(path) as f:
        c=NeuralContext(tuple(torch.from_numpy(f['counts']).to(dev).unbind()),f['intervals'],tuple(f['times']),float(seconds),TC.sha256)
    event(log,session=sid,role=role,entry='prefix',seconds=seconds,cache=rel(path),labels=False)
    return c
