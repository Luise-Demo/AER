import argparse
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import re
import warnings
import h5py
import numpy as np
import pandas as pd
from src.body.data.odoherty_reaching import _matlab_string,select_channel_indices
from src.body.data.reaching_aer_benchmark.io import bounded_events,count_events
from src.scripts.indy_code_teacher.spec import ROOT,TC,arrhash,confirmed,dataset,day,digest,event,identity,read,rel,save_np,seal,verify,write_json

H=ROOT/'outputs/reaching/indy_code_teacher_20261126'
N=2142
EPS=.5/60
ALPHA=.1
M1=[f'M1 {i:03d}' for i in range(1,97)]
SEED=20261203
STRATEGIES=('FIX16','LAST1','LAST3','ALLPAST')
WINDOWS=('A','B','T')
UPPER=np.triu(np.ones((96,96),bool),1)

def args(description,extra=None):
    p=argparse.ArgumentParser(description=description);p.add_argument('--run-id',default='20261203')
    if extra:extra(p)
    a=p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',a.run_id):raise ValueError(a.run_id)
    a.out=ROOT/'outputs/reaching'/('indy_distribution_drift_'+a.run_id)
    a.report=ROOT/'reports'/a.out.name
    return a

@lru_cache(None)
def roster():
    d=pd.read_csv(H/'roles.csv',dtype={'date':str})
    return dict(zip(d.loc[d.role!='excluded','session'],d.loc[d.role!='excluded','role']))

def sessions(role=None):
    return sorted(s for s,r in roster().items() if role is None or r==role)

def dates(ss):return sorted({day(s) for s in ss})
def gap(a,b):return (datetime.strptime(b,'%Y%m%d')-datetime.strptime(a,'%Y%m%d')).days

def frame(path,values):
    path.parent.mkdir(parents=True,exist_ok=True)
    d=values if isinstance(values,pd.DataFrame) else pd.DataFrame(values)
    tmp=path.with_suffix('.csv.tmp');d.to_csv(tmp,index=False);tmp.replace(path)

def load_np(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

@lru_cache(None)
def meta(s):
    if s not in roster():raise PermissionError(s)
    with h5py.File(dataset(s),'r') as f:
        t=f['t'];start,stop=float(t[0,0]),float(t[0,-1])
        names=[_matlab_string(f,r) for r in np.asarray(f['chan_names']).ravel()]
    ix=select_channel_indices(names,neural_region='M1',channel_registry=M1)
    assert [names[i] for i in ix]==M1 and np.all(np.diff(ix)>0) and stop-60>=start+300
    return start,stop,ix

def bounds(s,w):
    t0,t1,_=meta(s)
    return {'A':(t0,t0+60),'B':(t0+240,t0+300),'T':(t1-60,t1)}[w]

def authorize(out,s,w):
    if s not in roster() or w not in WINDOWS:raise PermissionError((s,w))
    role=roster()[s]
    if role=='train':return
    d=out/'days'/day(s)
    if role=='test' and not (out/'protocol_lock.json').is_file():raise PermissionError('Holdout requires source lock')
    required={'A':'preopen.json','B':'after_A.json','T':'released.json'}[w]
    if not (d/required).is_file():raise PermissionError((s,w,required))

def streams(out,s,w,purpose):
    authorize(out,s,w);a,b=bounds(s,w);ix=meta(s)[2]
    values=[]
    with h5py.File(dataset(s),'r') as f:
        refs=np.asarray(f['spikes'])
        for c in ix:
            v=np.unique(np.concatenate([bounded_events(f[refs[u,c]],a,b) for u in range(refs.shape[0])]))
            values.append(v[(v>=a)&(v<b)])
    event(out/'access/events.jsonl',session=s,role=roster()[s],window=w,purpose=purpose,interval=[a,b],end_exclusive=True,events=sum(map(len,values)))
    return values

def diag_bins(events,a):
    edges=a+np.arange(N+1)*28/1000
    return np.stack([np.diff(np.searchsorted(v,edges,'left')) for v in events],1).astype(np.int16)

def chunk_counts(events,a):
    starts=a+np.arange(0,60,4)
    tt=np.stack([h+np.arange(28,4000,4)/1000 for h in starts])
    return count_events(tuple(events),tt.ravel(),TC).reshape(15,993,96)

def longest_zero(x):
    out=np.empty(x.shape[1],int)
    for i,col in enumerate(x.T):
        nz=np.flatnonzero(col);out[i]=np.diff(np.r_[-1,nz,len(col)]).max()-1
    return out

def corr(x,weights=None):
    x=np.asarray(x,np.float64)
    if weights is None:
        centered=x-x.mean(0);cov=centered.T@centered/len(x)
    else:
        w=np.asarray(weights,np.float64);w=w/w.sum()
        centered=x-w@x;cov=(centered.T*w)@centered
    sd=np.sqrt(np.maximum(np.diag(cov),0))
    den=sd[:,None]*sd[None,:]
    return np.divide(cov,den,out=np.full_like(cov,np.nan),where=den>1e-14)

def shrink(r):
    return (1-ALPHA)*r+ALPHA*np.eye(len(r))

def rms(a,b,mask=None):
    use=UPPER & np.isfinite(a) & np.isfinite(b)
    if mask is not None:use &=mask
    n=int(use.sum())
    return (float(np.sqrt(np.mean((a[use]-b[use])**2))) if n else np.nan),n

def drop(ref,rate):return np.log2((ref+EPS)/(rate+EPS))

def eligible(rate):return rate*60>=20

def groups(rate,mask=None):
    idx=np.flatnonzero(np.ones(len(rate),bool) if mask is None else mask)
    layer=np.full(len(rate),-1,int)
    for k,g in enumerate(np.array_split(idx[np.argsort(rate[idx],kind='stable')],4)):layer[g]=k
    return layer

def nanavg(x,axis=0):
    a=np.asarray(x);n=np.isfinite(a).sum(axis)
    return np.divide(np.nansum(a,axis),n,out=np.full(np.shape(n),np.nan),where=n>0)

def quantile(values,weights,q):
    v=np.asarray(values);w=np.asarray(weights);order=np.argsort(v,kind='stable');cum=np.cumsum(w[order])
    return float(v[order[np.searchsorted(cum,q*cum[-1],side='left')]])

def summary(x,counts,seconds=60.):
    r=corr(x);ac=[]
    for lag in (1,2,4):
        v=x[:-lag].astype(float);z=x[lag:].astype(float)
        v-=v.mean(0);z-=z.mean(0);den=np.sqrt((v*v).sum(0)*(z*z).sum(0))
        ac.append(np.divide((v*z).sum(0),den,out=np.full(x.shape[1],np.nan),where=den>0))
    return dict(events=counts,rate=counts/seconds,zero=(x==0).mean(0),longest=longest_zero(x)*.028,
                tail=counts-x.sum(0),corr=r,shrunk=shrink(r),autocorr=np.array(ac))

def obtain(out,s,w):
    authorize(out,s,w);path=out/'neural'/s/(w+'.npz')
    if not path.exists():
        es=streams(out,s,w,'window_features');a,b=bounds(s,w);x=diag_bins(es,a)
        v=summary(x,np.array(list(map(len,es))));raw=chunk_counts(es,a).reshape(-1,96)
        v.update(slide_mean=raw.mean(0,dtype=np.float64),slide_std=raw.std(0,dtype=np.float64),bins=x,bounds=[a,b])
        save_np(path,**v)
    return load_np(path)

def reference(bank,ss):
    result={}
    for w in WINDOWS:
        rates=[];rs=[]
        for d in dates(ss):
            sub=[bank[s][w] for s in ss if day(s)==d]
            rates.append(np.mean([v['rate'] for v in sub],axis=0));rs.append(nanavg([v['shrunk'] for v in sub]))
        med=np.median(rates,axis=0)
        result[w]=dict(rate=med,elig=eligible(med),corr=nanavg(rs),ref_days=np.isfinite(rs).sum(0))
    return result

def residual(a,b):
    scale=np.where(a['slide_std']<1e-8,1.,a['slide_std'])
    return (b['slide_mean']-a['slide_mean'])/scale,b['slide_std']/scale

def natural_thresholds(bank,ss,ref):
    layer=groups(ref['A']['rate']);out=np.zeros((2,4))
    for i in range(4):
        vals=[];weights=[]
        for d in dates(ss):
            members=[s for s in ss if day(s)==d]
            for s in members:
                m,sd=residual(bank[s]['A'],bank[s]['B'])
                vals.append(np.stack([abs(m[layer==i]),abs(sd[layer==i]-1)]))
                weights.extend([1/(len(members)*sum(layer==i))]*int(sum(layer==i)))
        for k,v in enumerate(np.concatenate(vals,axis=1)):out[k,i]=quantile(v,weights,.95)
    return layer,out

def rate_metrics(ref,rate,mask):
    L=drop(ref,rate)[mask];alert=rate[mask]<=.5*ref[mask]
    return dict(n=int(mask.sum()),count=int(alert.sum()),fraction=float(alert.mean()),severity=float(np.maximum(L,0).mean()))

def confusion(pred,truth):
    pred=np.asarray(pred,bool);truth=np.asarray(truth,bool)
    tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=int((~pred&~truth).sum()),pred_positive=tp+fp,true_positive_den=tp+fn,
                precision=tp/(tp+fp) if tp+fp else np.nan,recall=tp/(tp+fn) if tp+fn else np.nan)

def features(a,ref):
    return np.array([rate_metrics(ref['A']['rate'],a['rate'],ref['A']['elig'])['severity'],rms(a['shrunk'],ref['A']['corr'])[0]])

def hist_days(now,all_days,fixed):
    past=sorted(all_days)
    if any(d>=now for d in past) or not set(fixed)<=set(past):raise PermissionError('Future or unreleased history')
    return dict(FIX16=list(fixed),LAST1=past[-1:],LAST3=past[-3:],ALLPAST=past)

def mask_B(ns,bs,a,b):
    return (ns[:,0]>=a)&(ns[:,1]<b)&(bs[:,0]>=a)&(bs[:,1]<b)

def ridge(x,y):
    x=np.asarray(x,float);mu=x.mean(0);scale=x.std(0);scale[scale==0]=1
    z=(x-mu)/scale;v=np.linalg.solve(z.T@z+np.eye(z.shape[1]),z.T@(y-y.mean()))
    return dict(mean=mu.tolist(),scale=scale.tolist(),coef=v.tolist(),intercept=float(y.mean()))

def apply_risk(reg,x):
    return float(reg['intercept']+((x-np.array(reg['mean']))/reg['scale'])@reg['coef'])

def block_ix(n,rng):
    starts=rng.integers(0,n-36+1,size=(n+35)//36)
    return (starts[:,None]+np.arange(36)).ravel()[:n]
