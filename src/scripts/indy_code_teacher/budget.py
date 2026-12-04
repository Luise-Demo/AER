"""Replay committed steps to count actual endpoint exposure, coverage and costs."""
import json
import numpy as np
from .spec import *

def run(a):
    out=a.out;rows=[];by=[];sessions=[];costs=[]
    for b in BRANCHES:
        for z in SEEDS:
            coord=modelroot(out,b,z); train=members(out,'train');val=members(out,'validation')
            pdir=out/'plans'/f'seed{z}';jobs=[]
            for k,mark,stage,file in [('BASE',[2000],'base','base1' if b=='B1' else 'base19'),('F0',[1000],'warm','warm'),
                ('C-MSE',[1000,8600],'P','student'),('C-KD01',[1000],'P','student'),('C-KD1',[1000],'P','student'),
                ('S-MSE',[1000],'P','student'),('S-KD01',[1000],'P','student'),('S-KD1',[1000],'P','student'),
                ('I-MSE',[2000,9600],'P','student'),('D-MSE',[4000,11600],'P','student')]:
                jobs.append((coord/k,k,mark,pdir/(file+'.npz'),stage,None))
            for s in train+val:
                for k in ('T-F0','T-Z'):jobs.append((coord/'teachers'/s/k,k,[200],pdir/'teacher'/(s+'.npz'),'fit',s))
            for path,k,marks,plan,stage,single in jobs:
                meta=read(path/'complete.json');contract=read(path/'contract.json')
                assert digest(plan)==contract['contract']['plan']
                logs=[json.loads(x) for x in (path/'attempts.jsonl').read_text().splitlines()]
                commits=[r for r in logs if r['action']=='commit']
                seen=set()
                for r in commits:
                    with np.load(ROOT/r['updates']) as f: loss=f['loss']
                    assert np.array_equal(loss[:,0],np.arange(r['first'],r['last']+1)) and np.isfinite(loss).all()
                    seen.update(range(r['first'],r['last']+1))
                allsteps=meta['step'];assert seen==set(range(1,allsteps+1)) and max(marks)==allsteps
                attempts=[r for r in logs if r['action']=='update'];assert {r['step'] for r in attempts}==seen
                costs.append(dict(branch=b,seed=z,job=k,session=single or '',resume_starts=sum(r['action']=='start' and r['resume']>0 for r in logs),
                    attempted_steps=len(attempts),effective_steps=allsteps,excess_attempt_steps=len(attempts)-allsteps,**meta['cost']))
                with np.load(plan) as f:
                    ids=f['endpoint_index'];ss=[single] if single else f['sessions'].tolist()
                    who=np.zeros(len(ids),int) if single else f['session_index']
                for attempt in attempts:
                    ix=attempt['step']-1
                    assert attempt['observed']==[ss[who[ix]],arrhash(ids[ix])] and attempt['real']==192
                    assert attempt['soft']==(64 if 'KD' in k else 0)
                for n in marks:
                    effective=0;total_unique=0;required=0;covered=0
                    for i,s in enumerate(ss):
                        ms=grid(out,s,stage); steps=ids[:n][who[:n]==i];visits=np.bincount(steps.ravel(),minlength=len(ms))
                        unique=np.count_nonzero(visits); total_unique+=unique;effective+=visits.sum()
                        base=dict(branch=b,seed=z,job=k,milestone=n,scope=roles(out)[s],session=s,date=day(s))
                        sessions.append(dict(**base,stage=stage,permitted=len(ms),unique=unique,exposure=visits.sum(),duplicates=visits.sum()-unique))
                        aggregate=np.zeros(len(ms),bool)
                        if stage=='P':
                            for label in ('fit','local','warm','Q'):
                                ii=np.searchsorted(ms,grid(out,s,label));aggregate[ii]=True
                                by.append(dict(**base,interval=label,pool=len(ii),unique=np.count_nonzero(visits[ii]),exposures=visits[ii].sum(),soft=visits[ii].sum() if 'KD' in k and label=='Q' else 0))
                                if label in ('fit','local'):required+=len(ii);covered+=np.count_nonzero(visits[ii])
                            by.append(dict(**base,interval='P_other_boundaries',pool=sum(~aggregate),unique=np.count_nonzero(visits[~aggregate]),exposures=visits[~aggregate].sum(),soft=0))
                    assert effective==192*n and (stage!='P' or required==covered==56086)
                    rows.append(dict(branch=b,seed=z,stage=k,session=single or '',role=roles(out)[single] if single else 'train',step=n,
                        unique=total_unique,real=int(effective),soft=64*n if 'KD' in k else 0,teacher_required=required,teacher_covered=covered,
                        local_selection_evaluation=int(11*len(grid(out,single,'local'))) if single else 0))
    table(out/'label_budget.csv',rows);table(out/'exposure_by_session.csv',sessions);table(out/'exposure_by_interval.csv',by);table(out/'fit_costs.csv',costs)
    print(len(costs),'verified fits',flush=True)
if __name__=='__main__':run(args(__doc__))
