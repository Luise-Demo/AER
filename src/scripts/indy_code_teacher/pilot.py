"""Real-source pilot and directed contract tests prior to the implementation seal."""
import copy
import tempfile
import numpy as np
import torch
from src.body.models.reaching_context_adaptation import moments
from src.scripts.indy_context_calibration.data import checked_support, times
from .access import context,data,permit
from .engine import *
from .spec import *

def run(a):
    out=a.out;folder=out/'pilot';folder.mkdir(exist_ok=True);log=folder/'access.jsonl';dev=torch.device('cpu');torch.set_num_threads(2)
    train=members(out,'train');s=train[1];t=times(s);val=members(out,'validation')[0]
    refused=[]
    for role,stage,entry in [('validation','P','student'),('validation','fit','student'),('test','fit','teacher_fit'),('test','test','student'),('train','local','select')]:
        try:permit(role,stage,entry)
        except PermissionError:refused.append([role,stage,entry])
        else:raise AssertionError('Unauthorized')
    for stage in ('fit','local','select','late'):permit('validation',stage,{'fit':'teacher_fit','local':'teacher_local','select':'select','late':'diagnosis'}[stage])
    with np.load(out/'grids'/s/'fit.npz') as g:
        bounds=g['bounds_s'];ends=g['endpoints_s'];checked_support(t,ends,bounds)
        try:checked_support(t,np.array([bounds[1]-.02]),bounds)
        except PermissionError:pass
        else:raise AssertionError('Boundary not enforced')
    ref=context(out,FIRST,32,dev,log);c=context(out,s,60,dev,log);item=data(out,s,'fit','teacher_fit',dev,log)
    bounded=data(out,val,'local','teacher_local',dev,log)
    rm,rs=moments(ref);tm,ts=moments(c);base=new_base(0,dev);bh=tensor_hash(base.state_dict())
    stats=dict(neural_mean=rm.tolist(),neural_std=rs.tolist());origin=new_adapter(base,stats,0)
    r=origin.features(ref,FIRST,bh);f=origin.features(c,s,bh)
    torch.testing.assert_close(f.x[0],(c.chunks[0]-tm)/ts)
    torch.testing.assert_close(f.z[0],origin.base.encoder(f.x[0][None])[0,99:],rtol=1e-4,atol=1e-5)
    a1,a2=origin.embedding(r),origin.embedding(f)
    raw,*_=origin.head_input(r,f,a1,a2);assert torch.count_nonzero(raw[-194:])==0
    p=origin.state(r,f);x=item.x(slice(0,12));truth=item.y[:12].float()/100
    assert p.alpha_o.item()==1
    zero=origin.predict(x,origin.intervene(p,code=torch.zeros_like(p.a_e)));pr=plain(base,x,tm,ts)
    torch.testing.assert_close(zero,pr,atol=1e-5,rtol=1e-5)
    rx=origin.state(r,r);swap=origin.intervene(p,code=rx.a_e)
    assert torch.equal(swap.mean,p.mean) and torch.equal(swap.std,p.std)
    assert all(torch.equal(v,swap.operators[k]) for k,v in origin.operators(rx.a_e).items())
    adj=copy.deepcopy(origin).requires_grad_(False); tv=TeacherCode(p.a_e); soft=adj.predict(x,adj.intervene(p,code=tv.value))
    soft.square().mean().backward();assert tv.value.grad.shape==(11,) and tv.value.grad.abs().max()>0 and all(v.grad is None for v in adj.parameters())
    detached=soft.detach(); assert detached.grad_fn is None and not detached.requires_grad
    model=trainable(copy.deepcopy(origin),'generator');freeze_before=fixed_hashes(model)
    state0=tensor_hash(model.state_dict());assert state0==tensor_hash(trainable(copy.deepcopy(origin),'generator').state_dict())
    def objective(m):
        def loss(j):
            v=m.predict(x,m.state(r,f));mse=(v-truth).square().mean();kd=(v-detached).square().mean();reg=.0001*m.parameter_penalty(m.state(r,r))
            return mse,kd,reg,mse+kd+reg
        return loss
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp=Path(tmp);marks={1,3};contract=dict(pilot=True,batch=12)
        full=fit(model,tmp/'full',contract,3,objective(model),marks,interval=1)
        b=trainable(copy.deepcopy(origin),'generator')
        fit(b,tmp/'resume',contract,3,objective(b),marks,interval=1,stop=1)
        b=trainable(copy.deepcopy(origin),'generator')
        again=fit(b,tmp/'resume',contract,3,objective(b),marks,interval=1)
        assert full['weights_sha256']==again['weights_sha256']!=state0 and fixed_hashes(b)==freeze_before
        assert set(k.split('.')[0] for k,p in b.named_parameters() if p.grad is not None)=={'qx','qz','head'}
        records=[load_step(b,tmp/'resume',step,dev)['weights_sha256'] for step in (1,3)]
        assert records[0]!=records[1] and records[1]==full['weights_sha256']
    for seed in SEEDS:
        with np.load(out/'plans'/f'seed{seed}'/'student.npz') as plan:
            for i,sid in enumerate(plan['sessions']):
                pi=grid(out,sid,'P');sample=pi[plan['endpoint_index'][:1000][plan['session_index'][:1000]==i]]
                assert np.isin(np.r_[grid(out,sid,'fit'),grid(out,sid,'local')],sample).all()
                assert np.isin(sample[:,128:],grid(out,sid,'Q')).all() and not np.isin(sample[:,:128],grid(out,sid,'Q')).any()
    write_json(folder/'passed.json',dict(status='passed',utc=timestamp(),device='cpu real-source pilot',training_session=s,validation_session=val,
        real_validation_endpoints=len(bounded.y),permissions_refused=refused,late_boundary_rejected=True,independent_label_crosscheck=True,
        masks=194,alpha=1,source_features_checked=True,teacher_gradient_dims=11,soft_detached=True,trainable_modules=['qx','qz','head'],
        frozen_per_tensor=freeze_before,zero_max_abs_standardized=float((zero-pr).abs().max().detach()),swapped_all_operators=True,
        paired_initial=state0,paired_batches_and_coverage_all_seeds=True,continuous_and_resumed_sha=full['weights_sha256'],loaded_milestones=records))
    print('passed real source, permissions, G5, gradients, equality, milestones, coverage',flush=True)

if __name__=='__main__':run(args(__doc__))
