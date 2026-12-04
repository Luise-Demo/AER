"""GPU candidate validation, source diagnostics and sealed neural-only test prediction."""
import time
import numpy as np
import torch
from src.scripts.indy_context_calibration.common import cuda,resources
from src.scripts.indy_context_calibration.score import independent
from .train import condition_features,native,scale,standardized_prediction
from .access import data,context
from .engine import *
from .spec import *

def day_average(bank,allowed):
    days=sorted(set(map(day,allowed)))
    if not days:raise ValueError('Empty donor set')
    return torch.stack([torch.stack([bank[s] for s in allowed if day(s)==d]).mean(0) for d in days]).mean(0)

def models(out,branch,seed,dev):
    root=modelroot(out,branch,seed);stats=read(root/'scale.json')
    base=new_base(seed,dev);br=load_step(base,root/'BASE',2000,dev)
    all_m={'MOM':base.eval()}; receipts={'MOM':br}
    for c in ('F0',*CONDITIONS,*SHARED,*STATIC,*DIRECT):
        name,n=('F0',1000) if c=='F0' else c.rsplit('-',1);n=int(n)
        m=new_base(seed,dev) if c in DIRECT else new_adapter(base,stats,seed,c in (*SHARED,*STATIC))
        receipts[c]=load_step(m,root/name,n,dev)
        m.requires_grad_(False).eval();all_m[c]=m
    return all_m,receipts,stats

def eval_plain(m,d,f,ym,ys):
    values=[]
    for j in range(0,len(d.indices),384):
        values.append(plain(m,d.x(slice(j,j+384)),f.mean,f.std)*ys+ym)
    return torch.cat(values).cpu().numpy()

def part_files(out,stage,branch,seed,s):
    d=out/'predictions'/stage/branch/f'seed{seed}'
    return d/(s+'.npz'),d/(s+'.json')

@torch.no_grad()
def run(a,dev):
    out,branch,seed,stage=a.out,a.branch,a.seed,a.stage
    verify(out/'implementation_lock.json')
    if stage=='test':verify(out/'models_sealed.json')
    root=modelroot(out,branch,seed);stats=read(root/'scale.json');coord=read(root/'coordinate.json')
    dest=out/'predictions'/stage/branch/f'seed{seed}';dest.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();log=dest/'access.jsonl'
    train=members(out,'train');val=members(out,'validation')
    recv=members(out,'test') if stage=='test' else val if stage=='select' else train+val
    needed=sorted(set(train+recv));m,receipts,_=models(out,branch,seed,dev);ym,ys=scale(stats,dev)
    ref=context(out,FIRST,32,dev,log);ctx={s:context(out,s,60,dev,log) for s in needed}
    r,features=condition_features(m['F0'],ref,ctx,coord['base'])
    states={c:native(model,r,features) for c,model in m.items() if c not in ('MOM',*DIRECT)}
    banks={c:{s:p.a_e for s,p in states[c].items()} for c in CONDITIONS}
    teachers={s:torch.tensor(read(root/'teachers'/s/'selected.json')['code'],device=dev) for s in (train+val if stage=='late' else train)}
    donors=read(out/'donors.json')
    bankfile=dest/'bank.json'
    confirmed(bankfile,dict(base=coord['base'],basis=coord['basis'],prefixes={s:f.key for s,f in features.items()},
        reference=r.key,weights={c:v['weights_sha256'] for c,v in receipts.items()},
        codes={c:{s:v.tolist() for s,v in bank.items()} for c,bank in banks.items()},source_teachers={s:v.tolist() for s,v in teachers.items()}))
    for s in recv:
        file,side=part_files(out,stage,branch,seed,s)
        if side.exists():
            assert read(side)['file_sha256']==digest(file)
            continue
        entry={'select':'select','late':'diagnosis','test':'infer'}[stage]
        d=data(out,s,stage,entry,dev,log); f=features[s];gpath=out/'grids'/s/(stage+'.npz')
        with np.load(gpath) as gr:arrays={k:gr[k] for k in ('endpoints_s','neural_s','behavior_s')}
        rows=[];byp={};own=states['F0'][s]
        def add(c,k,code=None,donor=''):
            model=m[c];weights=receipts[c]['weights_sha256']
            code_sha='';params_sha='';code_list=None
            if c in ('MOM',*DIRECT):
                params_sha=tensor_hash({'mean':f.mean,'std':f.std})
                key=('plain',weights,params_sha)
            else:
                p=states[c][s] if code is None else model.intervene(states[c][s],code=code,gate=1.)
                assert torch.equal(p.mean,f.mean) and torch.equal(p.std,f.std) and float(p.alpha_o)==1.
                code_sha=arrhash(p.a_e.cpu().numpy());code_list=p.a_e.tolist()
                params_sha=tensor_hash(dict(**p.operators,mean=p.mean,std=p.std,alpha=p.alpha_o))
                # All five effective operators (incl. channel factor implementation) share the same frozen coordinate.
                coord_id=coord['basis'] if c not in STATIC else tensor_hash(basis(model))
                key=('AER',coord_id,coord['base'],params_sha,code_sha)
            if key not in byp:
                value=eval_plain(model,d,f,ym,ys) if key[0]=='plain' else (standardized_prediction(model,p,d)*ys+ym).cpu().numpy()
                if not np.isfinite(value).all():raise ValueError('Nonfinite predictions')
                index='p'+str(len(byp));byp[key]=index;arrays[index]=value
            index=byp[key]; row=dict(model=c,condition=k,donor=donor,array=index,weights_sha256=weights,parameters_sha256=params_sha,
                code_sha256=code_sha,code=code_list,receiver_context=f.key,physical_endpoints=arrhash(arrays['endpoints_s']),target_updates=0)
            rows.append(row)
            return arrays[index]
        if stage=='late':
            supply=[t for t in train if day(t)!=day(s)]
            add('MOM','day');add('F0','day');teacher=add('F0','teacher',teachers[s],s)
            add('F0','teacher_mean',day_average(teachers,supply),'training_date_mean_excluding_receiver_date')
            for t in supply:add('F0','cross',teachers[t],t)
            for c in CONDITIONS:add(c,'day')
        elif stage=='select':
            for c in NATIVE:add(c,'day')
        else:
            for c in NATIVE:
                add(c,'day')
                if c not in CONDITIONS:continue
                add(c,'zero',torch.zeros_like(own.a_e));add(c,'student_mean',day_average(banks[c],train),'training_dates')
                add(c,'teacher_mean',day_average(teachers,train),'training_dates')
                for k,t in donors[s].items():add(c,k,banks[c][t],t)
            assert set((r0['model'],r0['condition']) for r0 in rows)==set(expected_keys()) and len(rows)==37
            basepred=arrays[next(row['array'] for row in rows if row['model']=='MOM')]
            common=[]
            for row in rows:
                if row['condition']=='zero':np.testing.assert_allclose(arrays[row['array']],basepred,atol=.001,rtol=1e-5)
                if row['condition']=='teacher_mean':common.append(row['array'])
            assert len(set(common))==1
        if stage!='test':
            y=d.y.cpu().numpy();score_cache={}
            for row in rows:
                ix=row['array'];pred=arrays[ix]
                if ix not in score_cache:score_cache[ix]=independent(y,pred)
                row.update(score_cache[ix])
                if stage=='late':
                    row['teacher_mse_mm2_s2']=float(np.square(pred.astype(np.float64)-teacher).mean())
                    row['teacher_mse_standardized']=float(np.square((pred.astype(np.float64)-teacher)/ys.cpu().numpy()).mean())
        else:assert d.y is None
        save_np(file,**arrays)
        write_json(side,dict(branch=branch,seed=seed,stage=stage,session=s,role=roles(out)[s],rows=rows,file_sha256=digest(file),
            grid_sha256=digest(gpath),coordinate=coord,bank_sha256=digest(bankfile),n=len(d.indices),physical_predictions=len(byp)))
    write_json(dest/'complete.json',dict(status='complete',sessions=recv,cost=resources(start),utc=timestamp()))
    print(stage,branch,seed,len(recv),'complete',flush=True)

def options(p):
    coordinate(p);p.add_argument('--stage',choices=('select','late','test'),required=True)
if __name__=='__main__':run(args(__doc__,options),cuda(True))
