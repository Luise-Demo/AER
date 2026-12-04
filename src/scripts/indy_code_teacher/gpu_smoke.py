"""Real-source CUDA forward/backward check using the registered G5 path."""
import copy
import time
import torch
from src.body.models.reaching_context_adaptation import moments
from src.scripts.indy_context_calibration.common import cuda,resources
from .access import context,data
from .engine import *
from .spec import *

def run(a):
    dev=cuda(True);start=time.perf_counter();out=a.out;verify(out/'implementation_lock.json')
    directory=out/'pilot/gpu'/os.environ['CUDA_VISIBLE_DEVICES'];directory.mkdir(parents=True,exist_ok=True)
    log=directory/'access.jsonl';s=members(out,'train')[1]
    ref=context(out,FIRST,32,dev,log);c=context(out,s,60,dev,log);item=data(out,s,'fit','teacher_fit',dev,log)
    mean,std=moments(ref);base=new_base(0,dev);bh=tensor_hash(base.state_dict())
    m=trainable(new_adapter(base,dict(neural_mean=mean.tolist(),neural_std=std.tolist()),0),'generator')
    r=m.features(ref,FIRST,bh);f=m.features(c,s,bh);p=m.state(r,f);x=item.x(slice(0,192));y=item.y[:192].float()
    teacher=copy.deepcopy(m).requires_grad_(False);teacher.base.encoder.gru.train()
    code=TeacherCode(p.a_e);soft=teacher.predict(x,teacher.intervene(p,code=code.value))
    (soft-y/100).square().mean().backward();assert code.value.grad is not None and torch.isfinite(code.value.grad).all()
    z=m.predict(x,p);((z-y/100).square().mean()+(z[128:]-soft[128:].detach()).square().mean()).backward()
    assert all(torch.isfinite(v.grad).all() for v in m.parameters() if v.requires_grad)
    assert all(v.grad is None for v in m.parameters() if not v.requires_grad)
    with torch.no_grad():
        zero=m.predict(x,m.intervene(p,code=torch.zeros_like(p.a_e)))
        gap=float((zero-plain(base,x,f.mean,f.std)).abs().max())
        assert gap<1e-5
    write_json(directory/'passed.json',dict(status='passed',source=s,batch=192,gradient_dims=11,zero_error=gap,cost=resources(start)))
if __name__=='__main__':run(args(__doc__))
