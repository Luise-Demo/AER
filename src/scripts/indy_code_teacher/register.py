"""Metadata-only registration. No behavioral values are accessible here."""
from collections import defaultdict
from datetime import date
import numpy as np
from src.scripts.indy_context_calibration.data import times, legal_grid, positions, union
from .spec import *

def schedule(sids,n,rng):
    days=sorted(set(map(day,sids))); by={d:[i for i,s in enumerate(sids) if day(s)==d] for d in days}
    counter=defaultdict(int); result=[]
    while len(result)<n:
        for d in rng.permutation(days):
            v=by[d]; result.append(v[counter[d]%len(v)]); counter[d]+=1
    return np.array(result[:n],np.int16)

def draw_cycle(first,universe,n,rng):
    parts=[first]; length=len(first)
    while length<n:
        parts.append(rng.permutation(universe)); length+=len(universe)
    return np.concatenate(parts)[:n]

def make_plan(out,seed,train,src):
    rng=np.random.default_rng(2026112600+seed)
    path=out/'plans'/f'seed{seed}'
    for name,sids,n,stage in [('base1',train[:1],2000,'base'),('base19',train,2000,'base'),('warm',train,1000,'warm'),('student',train,11600,'P')]:
        which=schedule(sids,n,rng); ids=np.empty((n,192),np.int16)
        for i,s in enumerate(sids):
            steps=np.flatnonzero(which==i); ms=grid(out,s,stage); pool=np.arange(len(ms))
            if name=='student':
                q=np.searchsorted(ms,grid(out,s,'Q')); req=np.searchsorted(ms,np.r_[grid(out,s,'fit'),grid(out,s,'local')])
                other=np.setdiff1d(pool,q); rest=np.setdiff1d(other,req)
                first=np.r_[rng.permutation(req),rng.permutation(rest)]
                ids[steps,:128]=draw_cycle(first,other,len(steps)*128,rng).reshape(-1,128)
                ids[steps,128:]=draw_cycle(rng.permutation(q),q,len(steps)*64,rng).reshape(-1,64)
                assert set(req)<=set(ids[steps[steps<1000]].ravel())
            else: ids[steps]=draw_cycle(rng.permutation(pool),pool,len(steps)*192,rng).reshape(-1,192)
        save_np(path/(name+'.npz'),session_index=which,endpoint_index=ids,sessions=np.array(sids))
    for s in src:
        pool=np.arange(len(grid(out,s,'fit')))
        ids=draw_cycle(rng.permutation(pool),pool,200*192,rng).reshape(-1,192).astype(np.int16)
        save_np(path/'teacher'/(s+'.npz'),endpoint_index=ids)

def run(a):
    out=a.out; out.mkdir(parents=True,exist_ok=True); qc=O/'manifests/data_qc.json'
    raw=read(qc); indy=sorted([r for r in raw if r['animal']=='indy' and r['eligible']],key=lambda r:r['session'])
    dates=sorted({r['date'] for r in indy})
    assert len(dates)==34 and dates[:1]==['20160407'] and dates[15]=='20161005' and dates[16:20]==['20161006','20161007','20161011','20161013'] and dates[20]=='20161014' and dates[-1]=='20170131'
    rolemap={r['session']:('train' if r['date'] in dates[:16] else 'validation' if r['date'] in dates[16:20] else 'test') for r in indy}
    train=sorted(s for s,r in rolemap.items() if r=='train'); val=sorted(s for s,r in rolemap.items() if r=='validation'); test=sorted(set(rolemap)-set(train+val))
    assert (len(train),len(val),len(test))==(19,4,14)
    confirmed(out/'registry.json',dict(roles=rolemap,intervals=INTERVALS,validation_tie_order=CHOICES,branches=BRANCHES,seeds=SEEDS,
        primary=['kd-mse','kd-static','kd-direct'],bootstrap=10000,signs=16384,holm_family=6,threshold=.01,stats_seed=20261013,
        query_ms=20,contract=TC.sha256,donor_seed=20261126,expected=dict(base=6,F0=6,teacher_trajectories=276,teachers=138,conditional=18,shared=18,independent=6,direct=6,test=3108),
        optimizer=dict(teacher='Adam .03',others='AdamW .001 wd .0001',clip=1,batch=192,operator_reg=.0001,code_reg=.0001),historically_exposed=True))
    table(out/'roles.csv',[dict(session=r['session'],date=r['date'],role=rolemap.get(r['session'],'excluded'),reason=('eligible; chronology' if r['session'] in rolemap else 'outside Indy' if r['animal']!='indy' else r['reason']),qc_sha256=r['sha256']) for r in raw])
    sizes=[]; fingerprints={}
    for r in indy:
        s=r['session']; t=times(s); assert t[-1]-t[0]>=300
        for stage in sorted(PERMISSIONS[rolemap[s]]):
            lo,hi=INTERVALS[stage]; bounds=(t[0]+lo,t[-1] if hi is None else t[0]+hi)
            ms,ends=legal_grid(t,lo*1000,bounds[1]); l,u,bs,ok=positions(t,ends)
            assert ok.all() and len(ms)>0
            ns=TC.neural_support(ends); ids=np.unique(np.r_[l.ravel(),u.ravel()])
            save_np(out/'grids'/s/(stage+'.npz'),relative_ms=ms,endpoints_s=ends,neural_s=ns,behavior_s=bs,position_ids=ids,
                    neural_union_s=union(ns),behavior_union_s=union(bs),bounds_s=np.array(bounds))
            sizes.append(dict(session=s,role=rolemap[s],stage=stage,endpoints=len(ms),positions=len(ids),first_ms=ms[0],last_ms=ms[-1]))
        assert digest(dataset(s))==r['sha256']
        fingerprints[rel(dataset(s))]=r['sha256']
    table(out/'permission_pools.csv',sizes);confirmed(out/'inputs.json',dict(qc={rel(qc):digest(qc)},raw=fingerprints))
    rng=np.random.default_rng(20261126); donors={}
    for s in test:
        distance=lambda v: abs((date.fromisoformat(day(s)[:4]+'-'+day(s)[4:6]+'-'+day(s)[6:])-date.fromisoformat(day(v)[:4]+'-'+day(v)[4:6]+'-'+day(v)[6:])).days)
        candidates=[min(x for x in test if day(x)==d) for d in sorted(set(map(day,test))-{day(s)})]
        near=min(candidates,key=lambda v:(distance(v),day(v))); far=min(set(candidates)-{near},key=lambda v:(-distance(v),day(v)))
        donors[s]=dict(nearest=near,farthest=far,random=str(rng.choice(sorted(set(candidates)-{near,far}))))
    confirmed(out/'donors.json',donors)
    table(out/'donors.csv',[dict(receiver=s,kind=k,donor=v,future=day(v)>day(s)) for s,d in donors.items() for k,v in d.items()])
    for seed in SEEDS: make_plan(out,seed,train,train+val)
    print({k:sum(r['endpoints'] for r in sizes if r['stage']==k and r['role']=='train') for k in ('P','fit','local','Q')},flush=True)

if __name__=='__main__': run(args(__doc__))
