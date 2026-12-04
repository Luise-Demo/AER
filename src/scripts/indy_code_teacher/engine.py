"""Paired models, frozen tensor checks and fixed-step restartable trajectories."""
import copy
import random
import time
import numpy as np
import torch
from torch import nn
from src.body.models.reaching_aer_benchmark import current_model
from src.body.models.reaching_context_adaptation import moments
from src.body.trainers.reaching_aer_benchmark.runtime import seed_all, atomic_checkpoint
from src.scripts.indy_context_calibration.common import resources
from src.scripts.indy_context_calibration.model import CalibrationAER
from .spec import *

def new_base(seed,dev):
    seed_all(seed)
    return current_model().to(dev)

def new_adapter(base,stats,seed,static=False):
    seed_all(10000+seed)
    return CalibrationAER(copy.deepcopy(base),stats,1 if static else 5).to(next(base.parameters()).device)

def trainable(model,mode):
    for name,p in model.named_parameters():
        if mode=='generator': flag=name.startswith(GEN)
        elif mode=='shared': flag=name=='static_code'
        elif mode=='adapter':flag=not name.startswith('base.')
        elif mode=='code':flag=name=='value'
        elif mode=='base':flag=True
        else:raise ValueError(mode)
        p.requires_grad_(flag); p.grad=None
    if hasattr(model,'base'):model.base.eval()
    # cuDNN retains reserves for derivatives through the frozen GRU.
    for m in model.modules():
        if isinstance(m,nn.GRU):m.train()
    return model

def frozen_state(model):
    trained={k for k,p in model.named_parameters() if p.requires_grad}
    return {k:v for k,v in model.state_dict().items() if k not in trained}

def basis(model):
    return {k:v for k,v in model.state_dict().items() if not k.startswith(('base.','calibration.',*GEN)) and k!='static_code'}

def fixed_hashes(model):
    return {k:tensor_hash({k:v}) for k,v in frozen_state(model).items()}

class TeacherCode(nn.Module):
    def __init__(self,v):
        super().__init__()
        self.value=nn.Parameter(v.detach().clone())

def common_static(f0,stats,seed):
    m=new_adapter(f0.base,stats,seed,True)
    st=m.state_dict()
    for k in st:
        if k!='static_code':st[k]=f0.state_dict()[k]
    m.load_state_dict(st)
    assert torch.count_nonzero(m.static_code)==0 and tensor_hash(basis(m))==tensor_hash(basis(f0))
    return m

def plain(m,x,mean,std):return m.velocity_decoder(m.encoder((x-mean)/std)[:,-1])

def regularizer(m,p,r):
    dg,mix=m.channel_penalties(p)
    return .0001*(m.parameter_penalty(p)+m.parameter_penalty(r)+dg+mix)

def rng_state(dev):
    return (torch.get_rng_state(),np.random.get_state(),random.getstate(),torch.cuda.get_rng_state() if dev.type=='cuda' else None)

def restore(s,dev):
    torch.set_rng_state(s[0].cpu());np.random.set_state(s[1]);random.setstate(s[2])
    if dev.type=='cuda':torch.cuda.set_rng_state(s[3].cpu())

def load_step(m,path,n,dev):
    p=path/f'step{n}.pt';receipt=read(path/f'step{n}.json')
    assert receipt['file_sha256']==digest(p)
    ck=torch.load(p,map_location=dev,weights_only=False)
    assert ck['step']==n and ck['contract']==receipt['contract']
    m.load_state_dict(ck['model'])
    assert tensor_hash(m.state_dict())==receipt['weights_sha256']
    return receipt

def fit(m,path,contract,steps,objective,milestones,*,teacher=False,hook=None,interval=200,stop=None):
    dev=next(m.parameters()).device;path.mkdir(parents=True,exist_ok=True)
    cid=identity(contract);last=path/'resume.pt';log=path/'attempts.jsonl'
    params=[p for p in m.parameters() if p.requires_grad];fixed=fixed_hashes(m)
    confirmed(path/'contract.json',dict(contract=contract,initial=tensor_hash(m.state_dict()),frozen=fixed,
        trainable=[k for k,p in m.named_parameters() if p.requires_grad]))
    if (path/'complete.json').exists():
        assert read(path/'complete.json')['contract']==cid
        return load_step(m,path,steps,dev)
    opt=torch.optim.Adam(params,lr=.03) if teacher else torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
    at=0
    if last.exists():
        ck=torch.load(last,map_location=dev,weights_only=False);assert ck['contract']==cid
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);restore(ck['rng'],dev);at=ck['step']
    assert fixed_hashes(m)==fixed
    event(log,action='start',resume=at,steps=steps)
    start=time.perf_counter()
    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
    history=[]
    if hook and at==0:hook(0)
    for step in range(at+1,steps+1):
        opt.zero_grad(set_to_none=True)
        mse,soft,penalty,total,*observed=objective(step-1)
        if not torch.isfinite(total):raise FloatingPointError(f'{path} {step}')
        total.backward()
        if step==at+1:
            assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
            assert all(p.grad is not None for p in params)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        event(log,action="update",step=step,real=contract.get("batch",192),soft=64 if contract.get("lam",0.) else 0,observed=observed)
        opt.step()
        values=[float(x.detach()) for x in (mse,soft,penalty,total,norm)]
        history.append((step,*values))
        if hook and step%20==0:hook(step)
        if step%interval==0 or step in milestones or step==steps or step==stop:
            assert fixed_hashes(m)==fixed
            # One row per effective step; attempt files also preserve rolled-back repetitions.
            chunk=path/'updates'/f'{at+1:05}_{step:05}_{time.time_ns()}.npz'
            save_np(chunk,loss=np.asarray(history));history=[]
            ck=dict(contract=cid,step=step,model=m.state_dict(),optimizer=opt.state_dict(),rng=rng_state(dev))
            if step in milestones or step==steps:
                p=path/f'step{step}.pt'
                atomic_checkpoint(p,ck)
                receipt=dict(step=step,contract=cid,file_sha256=digest(p),weights_sha256=tensor_hash(m.state_dict()),frozen=fixed)
                write_json(path/f'step{step}.json',receipt)
            atomic_checkpoint(last,ck)
            event(log,action='commit',first=at+1,last=step,updates=rel(chunk) if chunk.is_relative_to(ROOT) else str(chunk),elapsed=time.perf_counter()-start)
            at=step
            if stop==step<steps:return None
    receipt=load_step(m,path,steps,dev);assert fixed_hashes(m)==fixed
    cost=resources(start) if dev.type=='cuda' else dict(seconds=time.perf_counter()-start,device='cpu_pilot')
    write_json(path/'complete.json',dict(contract=cid,step=steps,real_exposures=steps*192,cost=cost,loaded=receipt,utc=timestamp()))
    event(log,action='complete',step=steps)
    return receipt
