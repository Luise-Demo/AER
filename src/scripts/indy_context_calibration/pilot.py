"""Exercise the full input/operator/load path on two authorized B sources only."""
import copy
import tempfile
from unittest.mock import patch
import h5py
import torch
import numpy as np
from src.body.data.reaching_aer_benchmark.io import NeuralReader
from src.body.models.reaching_aer_benchmark import current_model
from src.body.models.reaching_context_adaptation import moments
from src.body.trainers.reaching_aer_benchmark.runtime import seed_all
from .common import *
from .data import times,checked_support,slot_ms,source_item,bounded_labels,prefix
from .model import template,paired_model
from .train import fixed_fit,last_weights


def pilot(args):
    out=args.out; cfg=inputs(out); d=out/'pilot';d.mkdir(exist_ok=True);torch.set_num_threads(2);seed_all(0)
    if (out/'protocol_lock.json').exists():
        protocol(out)
        return
    sources=SOURCES[:2]; ledger=AccessLedger(d/'source_access.jsonl',dict.fromkeys(sources,'train'),'real_source_pilot')
    readers=[NeuralReader(dataset(s),TC,ledger) for s in sources];dev=torch.device('cpu')
    r0,r1=readers; t=times(sources[1]); ends=t[0]+slot_ms(1)/1000; allowed=(t[0]+185,t[0]+190)
    _,expected=checked_support(t,ends,allowed);observed=[];original=h5py.Dataset.__getitem__
    def observe(ds,key,*a,**kw):
        if ds.name=='/finger_pos':
            assert isinstance(key,tuple) and key[0]==slice(1,3)
            observed.extend(np.asarray(key[1]).tolist())
        return original(ds,key,*a,**kw)
    with patch.object(h5py.Dataset,'__getitem__',observe):
        bounded_labels(r1,t,ends,allowed);np.testing.assert_array_equal(np.unique(observed),expected)
        before=len(observed)
        try: bounded_labels(r1,t,np.r_[ends,t[0]+189.98],allowed)
        except PermissionError: pass
        else: raise RuntimeError('Invalid behavior endpoint accepted')
        assert len(observed)==before
    ref=prefix(r0,32,dev);c=prefix(r1,60,dev);historic=r0.context(32)
    assert all(torch.equal(x,y) for x,y in zip(ref.chunks,historic.chunks))
    data=source_item(sources[0],slot_ms(0)[:12],(180000,185000),ledger,dev)
    mean,std=moments(ref); stats=dict(neural_mean=mean.tolist(),neural_std=std.tolist());base=current_model();bh=tensor_hash(base.state_dict());initial=template(base,stats,0)
    x=data.x(slice(0,8)); groups=[]
    for group in GROUPS:
        m,checks=paired_model(base,stats,group,initial);m.eval()
        r=m.features(ref,sources[0],bh);v=m.features(c,sources[1],bh)
        zerror=0.;head_width=None;masked=None
        if group!=1:
            for native,features in [(ref,r),(c,v)]:
                mu,sd=moments(native) if group in (5,6) else (mean,std)
                for chunk,a,z in zip(native.chunks,features.x,features.z):
                    torch.testing.assert_close(a,(chunk-mu)/sd,atol=0,rtol=0)
                    with torch.no_grad(): direct=m.base.encoder(((chunk-mu)/sd)[None])[0,99:]
                    torch.testing.assert_close(z,direct,atol=2e-6,rtol=2e-5);zerror=max(zerror,float((z-direct).abs().max()))
            f,_,_=m.head_input(r,v,m.embedding(r),m.embedding(v));head_width=len(f);assert head_width==322
            raw=m.calibration.explicit_stats(v.mean,v.std,r.mean,r.std);assert len(raw)==194 and raw.abs().max()>0
            masked=bool((f[-194:]==0).all());assert masked==(group in (4,5,6))
            if not masked: torch.testing.assert_close(f[-194:],raw)
            assert m.head[-1].out_features==(12 if group in (2,6) else 11)
        with torch.no_grad():
            p=m.state(r,v);new=torch.linspace(-.1,.1,11);p2=m.intervene(p,code=new,gate=1.);op=m.operators(new)
            for k in op: assert torch.equal(op[k],p2.operators[k])
            assert all(float(p2.operators[k].abs().max())>0 for k in ('bias','diagonal','mixing','projection','weight_ih_l0'))
            for z in ('mean','std'): assert torch.equal(getattr(p,z),getattr(p2,z))
            zero=m.intervene(p,code=torch.zeros(11),gate=1.); yp=m.predict(x,zero); target=m.base.velocity_decoder(m.base.encoder((x-v.mean)/v.std)[:,-1]);torch.testing.assert_close(yp,target,rtol=1e-5,atol=1e-6)
            psha=tensor_hash({'code':p2.a_e,'alpha':p2.alpha_o,**p2.operators});pred=m.predict(x,p2)
            perm=torch.tensor([3,0,5,1,6,4,2,7]); mixed=torch.cat([m.predict(s,p2) for s in x[perm].split(3)])
            torch.testing.assert_close(mixed,pred[perm],atol=1e-6,rtol=1e-5); assert psha==tensor_hash({'code':p2.a_e,'alpha':p2.alpha_o,**p2.operators})
        groups.append(dict(group=group,initial_tensors=len(checks),qz_max_error=zerror,head_width=head_width,masked=masked,zero_max_error=float((yp-target).abs().max()),permutation_error=float((mixed-pred[perm]).abs().max())))
    scope=dict(stage='pilot',batch_size=8);origin=paired_model(base,stats,5,initial)[0]
    def loss(m,i):
        p=m.state(m.features(ref,sources[0],bh),m.features(c,sources[1],bh));return m.predict(x,p),data.y[:8]/100,m.parameter_penalty(p)*.0001
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        a=copy.deepcopy(origin);b=copy.deepcopy(origin)
        direct=fixed_fit(a,Path(tmp)/'full',scope,3,loss,interval=1)
        assert fixed_fit(b,Path(tmp)/'resume',scope,3,loss,interval=1,stop=1) is None
        resumed=fixed_fit(copy.deepcopy(origin),Path(tmp)/'resume',scope,3,loss,interval=1)
        restored=copy.deepcopy(origin);reuse=fixed_fit(restored,Path(tmp)/'resume',scope,3,loss,interval=1)
        assert resumed['weights_sha256']==reuse['weights_sha256']==direct['weights_sha256']==tensor_hash(restored.state_dict())
        assert direct['frozen_tensors'] and tensor_hash(restored.base.state_dict())==bh and tensor_hash(origin.state_dict())!=direct['weights_sha256']
    files=[Path(__file__),*[Path(__file__).parent/(name+'.py') for name in ('common','data','model','train','prepare')]]
    write_json(d/'passed.json',dict(status='passed',utc=timestamp(),device='cpu',sessions=sources,hdf5_position_indices_exact=True,raw_positions=len(expected),forbidden_read_intercepted_before_values=True,groups=groups,source_prefix_matches_legacy=True,
        normal_resume_reuse_step=3,final_weight_hash=direct['weights_sha256'],frozen_tensors=direct['frozen_tensors'],implementation={rel(p):digest(p) for p in files}))


def gpu_check(args):
    """Exercise device placement and gradients on the source before formal fitting."""
    out=args.out
    protocol(out)
    dev=cuda(True)
    start=time.perf_counter()
    s=SOURCES[0]
    ledger=AccessLedger(out/'queue/gpu_pilot_access.jsonl',{s:'train'},'B_source_cuda_pilot')
    reader=NeuralReader(dataset(s),TC,ledger)
    ref=prefix(reader,32,dev)
    ctx=prefix(reader,60,dev)
    data=source_item(s,slot_ms(0)[:8],(180000,185000),ledger,dev)
    mean,std=moments(ref)
    stats=dict(neural_mean=mean.tolist(),neural_std=std.tolist())
    seed_all(0)
    base=current_model().to(dev)
    bh=tensor_hash(base.state_dict())
    initial=template(base,stats,0).to(dev)
    checks=[]
    for group in GROUPS:
        m,_=paired_model(base,stats,group,initial)
        m=m.to(dev)
        m.base.encoder.gru.train()
        r=m.features(ref,s,bh)
        c=m.features(ctx,s,bh)
        p=m.state(r,c)
        y=m.predict(data.x(slice(None)),p)
        loss=(y-data.y/100).square().mean()+.0001*m.parameter_penalty(p)
        loss.backward()
        assert torch.isfinite(loss) and all(q.grad is None for q in m.base.parameters())
        with torch.no_grad():
            zero=m.intervene(p,code=torch.zeros_like(p.a_e),gate=1.)
            pred=m.predict(data.x(slice(None)),zero)
            plain=base.velocity_decoder(base.encoder((data.x(slice(None))-c.mean)/c.std)[:,-1])
            torch.testing.assert_close(pred,plain,atol=1e-5,rtol=1e-5)
        checks.append(dict(group=group,standardized_zero_error=float((pred-plain).abs().max()),finite_loss=float(loss.detach())))
    write_json(out/'queue/gpu_pilot.json',dict(status='passed',source=s,groups=checks,**resources(start)))


if __name__=='__main__':
    args=arguments('Source-only contract pilot',lambda p:p.add_argument('--gpu-check',action='store_true'))
    (gpu_check if args.gpu_check else pilot)(args)
