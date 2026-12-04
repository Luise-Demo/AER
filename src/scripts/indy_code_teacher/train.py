"""GPU source fitting. No final-test behavior or validation updates to shared weights."""
import copy
import time
import numpy as np
import torch
import torch.nn.functional as F
from src.body.models.reaching_context_adaptation import moments
from src.scripts.indy_context_calibration.common import cuda, resources
from .access import context, data
from .engine import *
from .spec import *

def load_plan(out,seed,name,dev):
    p=out/'plans'/f'seed{seed}'/(name+'.npz')
    with np.load(p) as f:
        return [str(s) for s in f['sessions'][f['session_index']]],torch.as_tensor(f['endpoint_index'],dtype=torch.long,device=dev),digest(p)

def batch_id(indices):
    return arrhash(indices.detach().cpu().numpy().astype(np.int16))

def response_scale(y):
    y=torch.cat(y).double(); mean=y.mean(0); std=y.std(0,unbiased=False)
    return mean.float().tolist(),torch.where(std<1e-8,1.,std).float().tolist()

def scale(stats,dev):
    return tuple(torch.tensor(stats[k],device=dev) for k in ('velocity_mean','velocity_std'))

def use_plan(which,indices,values,step):
    s=which[step];i=indices[step];d=values[s]
    return s,i,d.x(i),d.y[i].float()

def condition_features(m,ref,contexts,bh):
    return m.features(ref,FIRST,bh),{s:m.features(c,s,bh) for s,c in contexts.items()}

def native(m,reference,features):
    with torch.no_grad():
        emb=m.embedding(reference) if m.group!=1 else None
        return {s:m.state(reference,c,emb) for s,c in features.items()}

@torch.no_grad()
def standardized_prediction(model,params,d,batch=384):
    return torch.cat([model.predict(d.x(slice(j,j+batch)),params) for j in range(0,len(d.indices),batch)])

def fit_teachers(out,root,m,reference,features,stats,seed,dev,log,parent):
    src=members(out,'train')+members(out,'validation')
    m.requires_grad_(False);m.base.encoder.gru.train()
    fixed=tensor_hash(m.state_dict());states=native(m,reference,features)
    ym,ys=scale(stats,dev);result={}
    for s in src:
        folder=root/'teachers'/s;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'selected.json').exists():
            r=read(folder/'selected.json');assert r['f0']==fixed
            result[s]=torch.tensor(r['code'],device=dev);continue
        fitdata=data(out,s,'fit','teacher_fit',dev,log); val=data(out,s,'local','teacher_local',dev,log)
        plan=out/'plans'/f'seed{seed}'/'teacher'/(s+'.npz')
        with np.load(plan) as f:ids=torch.from_numpy(f['endpoint_index'].astype(np.int64)).to(dev)
        st=states[s];records=[]
        for init in ('T-F0','T-Z'):
            path=folder/init;path.mkdir(exist_ok=True); candidates=path/'candidates'
            c=TeacherCode(st.a_e if init=='T-F0' else torch.zeros_like(st.a_e))
            def objective(j):
                i=ids[j]; p=m.intervene(st,code=c.value)
                mse=F.mse_loss(m.predict(fitdata.x(i),p),(fitdata.y[i].float()-ym)/ys)
                reg=.0001*c.value.square().mean()
                return mse,mse.new_zeros(()),reg,mse+reg,s,batch_id(i)
            @torch.no_grad()
            def candidate(step):
                pred=(standardized_prediction(m,m.intervene(st,code=c.value),val)*ys+ym).double()
                y=val.y;sst=(y-y.mean(0)).square().sum(0)
                axes=(1-(y-pred).square().sum(0)/sst).cpu().tolist()
                write_json(candidates/f'{step:03}.json',dict(step=step,init=init,r2=float(np.mean(axes)),r2_xy=axes,
                    code=c.value.tolist(),labels=len(y),interval='local',role=roles(out)[s]))
            contract=dict(parent=parent,session=s,role=roles(out)[s],fit='fit',selection='local',plan=digest(plan),init=init)
            fit(c,path,contract,200,objective,{200},teacher=True,hook=candidate,interval=20)
            records.extend(read(candidates/f'{j:03}.json') for j in range(0,201,20))
            assert tensor_hash(m.state_dict())==fixed
        best=min(records,key=lambda r:(-r['r2'],r['step'],r['init']!='T-F0'))
        write_json(folder/'selected.json',dict(**best,f0=fixed,session=s,base=parent['base'],basis=parent['basis'],candidates=22,
            rule='max local mean axis R2, earlier step, T-F0 first',fit_labels='fit',role=roles(out)[s]))
        result[s]=torch.tensor(best['code'],device=dev)
    return result

def soft_targets(out,root,f0,reference,features,teachers,stats,dev,log,parent):
    src=members(out,'train');states=native(f0,reference,features);lookup={}
    with torch.no_grad():
        for s in src:
            file=root/'soft_targets'/(s+'.npz');keyfile=file.with_suffix('.json'); q=grid(out,s,'Q');pgrid=grid(out,s,'P')
            spec=dict(session=s,code=arrhash(teachers[s].cpu().numpy()),base=parent['base'],basis=parent['basis'],
                speed=identity([stats['velocity_mean'],stats['velocity_std']]),endpoints=arrhash(q),context=features[s].key,stage='Q')
            if not file.exists():
                item=data(out,s,'Q','student',dev,log)
                v=standardized_prediction(f0,f0.intervene(states[s],code=teachers[s]),item)
                save_np(file,soft=v.cpu().numpy(),relative_ms=q)
            confirmed(keyfile,dict(key=spec,sha256=digest(file)))
            with np.load(file) as f:
                np.testing.assert_array_equal(f['relative_ms'],q)
                buf=torch.full((len(pgrid),2),torch.nan,device=dev)
                buf[torch.as_tensor(np.searchsorted(pgrid,q),device=dev)]=torch.from_numpy(f['soft']).to(dev)
            lookup[s]=buf.detach()
    return lookup

def run(a,dev):
    out,seed,branch=a.out,a.seed,a.branch;lock=verify(out/'implementation_lock.json')
    root=modelroot(out,branch,seed);root.mkdir(parents=True,exist_ok=True);log=root/'data_access.jsonl'
    train=members(out,'train');val=members(out,'validation');pool=train[:1] if branch=='B1' else train
    ctx={s:context(out,s,60,dev,log) for s in train+val};ref=context(out,FIRST,32,dev,log)
    moment={s:moments(c) for s,c in ctx.items()};rm,rs=moments(ref)
    base_data={s:data(out,s,'base','base',dev,log) for s in pool}
    vm,vs=response_scale([d.y for d in base_data.values()])
    stats=dict(neural_mean=rm.tolist(),neural_std=rs.tolist(),velocity_mean=vm,velocity_std=vs,source=pool,
               endpoints=sum(len(d.y) for d in base_data.values()),reference='first 32s, regularization reference',stage='base')
    confirmed(root/'scale.json',stats);ym,ys=scale(stats,dev)
    base=trainable(new_base(seed,dev),'base');init=tensor_hash(base.state_dict())
    w,ids,ph=load_plan(out,seed,'base1' if branch=='B1' else 'base19',dev)
    def plain_objective(m,ds,j):
        s,i,x,y=use_plan(w,ids,ds,j)
        mse=F.mse_loss(plain(m,x,*moment[s]),(y-ym)/ys);z=mse.new_zeros(())
        return mse,z,z,mse,s,batch_id(i)
    base_ctx=dict(branch=branch,seed=seed,init=init,lock=lock,scale=digest(root/'scale.json'))
    br=fit(base,root/'BASE',dict(**base_ctx,plan=ph,stage='base'),2000,lambda j:plain_objective(base,base_data,j),{2000})
    bh=br['weights_sha256'];del base_data
    base.requires_grad_(False)
    f0=trainable(new_adapter(base,stats,seed),'adapter')
    r,features=condition_features(f0,ref,ctx,bh)
    confirmed(root/'frozen_features.json',dict(reference=r.key,contexts={s:f.key for s,f in features.items()},base=bh))
    warm={s:data(out,s,'warm','warm',dev,log) for s in train}
    w,ids,ph=load_plan(out,seed,'warm',dev)
    def adapter_objective(m,ds,j,lam=0.,soft=None):
        s,i,x,y=use_plan(w,ids,ds,j)
        emb=m.embedding(r) if m.group!=1 else None
        p=m.state(r,features[s],emb);rp=m.state(r,r,emb)
        z=m.predict(x,p);mse=F.mse_loss(z,(y-ym)/ys);reg=regularizer(m,p,rp)
        kd=F.mse_loss(z[128:],soft[s][i[128:]].detach()) if lam else mse.new_zeros(())
        return mse,kd,reg,mse+lam*kd+reg,s,batch_id(i)
    fr=fit(f0,root/'F0',dict(**base_ctx,stage='warm',base=bh,plan=ph),1000,lambda j:adapter_objective(f0,warm,j),{1000})
    del warm
    parent=dict(**base_ctx,base=bh,f0=fr['weights_sha256'],basis=tensor_hash(basis(f0)))
    confirmed(root/'coordinate.json',parent)
    teachers=fit_teachers(out,root,f0,r,features,stats,seed,dev,log,parent)
    cache=soft_targets(out,root,f0,r,features,teachers,stats,dev,log,parent)
    dataset_p={s:data(out,s,'P','student',dev,log) for s in train}
    w,ids,ph=load_plan(out,seed,'student',dev)
    for kind,steps,marks,lam in [
        ('C-MSE',8600,{1000,8600},0.),('C-KD01',1000,{1000},.1),('C-KD1',1000,{1000},1.),
        ('S-MSE',1000,{1000},0.),('S-KD01',1000,{1000},.1),('S-KD1',1000,{1000},1.),
        ('I-MSE',9600,{2000,9600},0.),('D-MSE',11600,{4000,11600},0.)]:
        if kind.startswith('C-'):m=trainable(copy.deepcopy(f0),'generator')
        elif kind.startswith('S-'):m=trainable(common_static(f0,stats,seed),'shared')
        elif kind.startswith('I-'):m=trainable(new_adapter(base,stats,seed,True),'adapter')
        else:m=trainable(new_base(seed,dev),'base')
        objective=(lambda j:plain_objective(m,dataset_p,j)) if kind.startswith('D-') else (lambda j:adapter_objective(m,dataset_p,j,lam,cache))
        fit(m,root/kind,dict(**parent,kind=kind,plan=ph,lam=lam),steps,objective,marks)
        if kind[0] in 'CS':assert tensor_hash(basis(m))==parent['basis'] and tensor_hash(m.base.state_dict())==bh
        print(branch,seed,kind,'finished',steps,flush=True)
    print(branch,seed,'all source fits complete',flush=True)

if __name__=='__main__':run(args(__doc__,coordinate),cuda(True))
