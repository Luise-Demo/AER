"""Neural-only prediction. This entry point has no path to behavior values."""
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
import torch
from src.body.data.reaching_aer_benchmark.io import NeuralReader
from src.body.evaluation.reaching_aer_benchmark.metrics import save_predictions,validate_prediction
from src.body.models.indy_diagnostic_adapters import make_adapter
from src.body.models.reaching_aer_benchmark import current_model
from src.body.models.reaching_context_adaptation import moments
from .common import *
from .data import prefix,timeline
from .model import CalibrationAER
from .train import last_weights,stats_tensors


def loaded(path,model,dev,h):
    assert digest(path)==h;v=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(v['model']);model=model.to(dev).eval().requires_grad_(False)
    return model,v['step']


def record_state(p):
    return dict(alpha=float(p.alpha_o),code=p.a_e.tolist(),moments_sha256=tensor_hash({'mean':p.mean,'std':p.std}),operators_sha256=tensor_hash(p.operators))


def run_sequence(out,part,job,seed,sid,key,model,p,neural,query,ys,ym,stats,tags,param_file,lock,model_id):
    path=pred_path(out,part,job,sid,key);meta=dict(part=part,job=job,seed=seed,session=sid,date=sid.split('_')[1],condition=key,time_contract=asdict(TC),units='mm/s',
        target_gradient_steps=0,context_seconds=60,query_identity=tags['endpoint_identity'],protocol=lock,models=model_id,parameters=rel(param_file),parameters_sha256=tags['parameters_sha256'],**tags['model'])
    if path.exists() and path.with_suffix('.json').exists(): validate_prediction(path,meta);return path
    if path.exists(): # interrupted between the atomic NPZ rename and its sidecar
        path.rename(path.with_name(path.name+'.orphan.'+str(time.time_ns())))
    output=[]
    for begin in range(0,len(query),384):
        x=neural.x(slice(begin,begin+384))
        if p is None:
            mu,sd=stats;v=model.velocity_decoder(model.encoder((x-mu)/sd)[:,-1])
        else: v=model.predict(x,p)
        output.append((v*ys+ym).cpu().numpy())
    save_predictions(path,np.concatenate(output),query,TC.neural_support(query),contract=meta);return path


def compare_points(part,job,sid,key,path,reference,kind):
    with np.load(path) as new,np.load(reference) as old:
        for item in ('endpoints_s','neural_support_s'): np.testing.assert_array_equal(new[item],old[item])
        y,ref=new['prediction'],old['prediction']; diff=np.abs(y.astype(float)-ref.astype(float)); err=float(diff.max())
        atol,rtol=(.001,1e-5) if kind=='moments' else (.01,1e-4)
        if kind=='wrong': atol=rtol=0.
        if not np.allclose(y,ref,atol=atol,rtol=rtol): raise ValueError(f'{job} {sid} {key} {kind}: max_abs={err}; argmax={np.unravel_index(diff.argmax(),diff.shape)}')
    return dict(part=part,job=job,session=sid,condition=key,reference=rel(reference),kind=kind,atol=atol,rtol=rtol,max_abs_mm_s=err)


def archive_job(out,j,dev,lock,model_id,files):
    job=j['id']; root=out/'A/inference'/job;root.mkdir(parents=True,exist_ok=True);start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    ledger=AccessLedger(root/'access.jsonl',{**dict.fromkeys(j['train'],'train'),**dict.fromkeys(j['test'],'test')},'A_neural')
    norm=O/'runs/core'/job/'normalization.json';bp=norm.parent/'base/best.pt'; assert digest(norm)==files[rel(norm)]
    stats=read(norm);base,_=loaded(bp,current_model(),dev,files[rel(bp)]);base_hash=tensor_hash(base.state_dict());nm,ns,ym,ys=stats_tensors(stats,dev)
    ref=prefix(NeuralReader(dataset(j['train'][0]),TC,ledger),32,dev);sources={s:prefix(NeuralReader(dataset(s),TC,ledger),60,dev) for s in j['train']}
    models={};banks={};tags={};before={}
    for g in ARCH:
        ck=D/'runs'/job/g/'best.pt';m,step=loaded(ck,make_adapter(base,stats,g[4:]),dev,files[rel(ck)])
        assert tensor_hash(m.base.state_dict())==base_hash
        before[g]=tensor_hash(m.state_dict());codes=torch.stack([m.infer(ref,sources[s]).a_e for s in j['train']]);banks[g]=codes.mean(0)
        confirmed(root/(g+'_bank.json'),dict(checkpoint=rel(ck),hash=files[rel(ck)],reference=j['train'][0],reference_intervals_s=ref.intervals_s.tolist(),source_order=j['train'],source_intervals_s={s:c.intervals_s.tolist() for s,c in sources.items()},source_codes=codes.tolist(),mean=banks[g].tolist()))
        tags[g]=dict(checkpoint=rel(ck),checkpoint_file_sha256=files[rel(ck)],checkpoint_step=step,normalization=rel(norm),normalization_sha256=files[rel(norm)]);models[g]=m
    replays=[]
    for sid in j['test']:
        reader=NeuralReader(dataset(sid),TC,ledger);q=np.load(out/'A/endpoints'/f'{sid}.npy');np.testing.assert_array_equal(q,TC.query_endpoints(reader.start,reader.stop,60,20))
        c=prefix(reader,60,dev); neural=timeline(reader,q,(reader.start+60,reader.stop),dev,a_replay=True,purpose='frozen_query_inference')
        states={}; params={}
        for g,m in models.items():
            p=m.infer(ref,c)
            for key in (k for k in akeys() if k.split('.')[0]==g):
                _,gate,code=key.split('.');v={'day':p.a_e,'zero':torch.zeros_like(p.a_e),'mean':banks[g]}[code]
                states[key]=m.intervene(p,code=v,gate=1. if gate=='one' else None);params[key]=record_state(states[key])
            m.clear_context_cache()
        pf=root/'parameters'/f'{sid}.json';confirmed(pf,dict(intervals_s=c.intervals_s.tolist(),states=params));h=digest(pf);qid=identity(q.tolist())
        for key,p in states.items():
            g,gate,code=key.split('.');path=run_sequence(out,'A',job,j['seed'],sid,key,models[g],p,neural,q,ys,ym,None,dict(endpoint_identity=qid,parameters_sha256=h,model=tags[g]),pf,lock,model_id)
            if code=='day' and (gate=='native' or g==ARCH[1]):
                reference=D/'predictions'/job/f'{sid}_{g}.npz';replays.append(compare_points('A',job,sid,key,path,reference,'aer'))
            elif code=='zero' and gate=='one':
                reference=MOMENTS/'predictions'/job/f'{sid}_moments_60.npz';replays.append(compare_points('A',job,sid,key,path,reference,'moments'))
        print(f'A {job} {sid} 9 conditions',flush=True);del neural
    assert all(before[g]==tensor_hash(m.state_dict()) for g,m in models.items())
    write_json(root/'complete.json',dict(status='complete',frozen=True,replays=replays,**resources(start)))


def prospective_job(out,seed,dev,lock,model_id,files):
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats();job=f'seed{seed}';root=out/'B/inference'/job;task=out/'B/models'/job
    cfg=inputs(out);donor=read(out/'B/donors.json');ledger=AccessLedger(root/'access.jsonl',{**dict.fromkeys(SOURCES,'train'),**dict.fromkeys(cfg['targets'],'test')},'B_neural')
    norm=task/'normalization.json';assert digest(norm)==files[rel(norm)];stats=read(norm);nm,ns,ym,ys=stats_tensors(stats,dev)
    base=current_model().to(dev); base_rec=last_weights(base,task/'base',2000,dev);bh=base_rec['weights_sha256'];base.eval().requires_grad_(False)
    def tag(directory,rec):
        p=directory/'last.pt';assert files[rel(p)]==rec['file_sha256']
        return dict(checkpoint=rel(p),checkpoint_file_sha256=rec['file_sha256'],checkpoint_step=rec['step'],normalization=rel(norm),normalization_sha256=files[rel(norm)])
    basetag=tag(task/'base',base_rec); models={};banks={};refs={};tags={};before={};donor_codes={}
    for n in (1,6):
        # The source reader/bank is private to this source count and seed.
        source_ledger=AccessLedger(root/'access.jsonl',dict.fromkeys(SOURCES[:n],'train'),f'B_{job}_n{n}_bank')
        reader=NeuralReader(dataset(SOURCES[0]),TC,source_ledger);r0=prefix(reader,32,dev)
        contexts={s:prefix(NeuralReader(dataset(s),TC,source_ledger),60,dev) for s in SOURCES[:n]}
        for group,g in GROUPS.items():
            m=CalibrationAER(base,stats,group).to(dev);directory=task/f'n{n}'/g;rec=last_weights(m,directory,1000,dev);m.eval().requires_grad_(False)
            assert tensor_hash(m.base.state_dict())==bh and rec['contract']['base_weights']==bh
            k=(n,group); models[k]=m; tags[k]=tag(directory,rec);before[k]=tensor_hash(m.state_dict());refs[k]=m.features(r0,SOURCES[0],bh)
            if group==1: continue
            codes=torch.stack([m.state(refs[k],m.features(c,s,bh)).a_e for s,c in contexts.items()]);banks[k]=codes.mean(0)
            confirmed(root/f'n{n}'/(g+'_bank.json'),dict(checkpoint=tags[k],reference=SOURCES[0],source_order=SOURCES[:n],source_codes=codes.tolist(),mean=banks[k].tolist(),reference_cache_key=refs[k].key))
            if group==5: donor_codes[n,SOURCES[0]]=codes[0]
    replays=[]
    for sid in cfg['targets']:
        reader=NeuralReader(dataset(sid),TC,ledger);q=np.load(out/'B/endpoints'/f'{sid}.npy');c=prefix(reader,60,dev);tm,ts=moments(c)
        neural=timeline(reader,q,(reader.start+60,reader.stop),dev,purpose='frozen_query_inference');states={};params={}
        for (n,group),m in models.items():
            ctx=m.features(c,sid,bh);p=m.state(refs[n,group],ctx);g=GROUPS[group]
            if group==5: donor_codes[n,sid]=p.a_e.clone()
            for key in (k for k in cfg['bkeys'] if k.startswith(f'n{n}.{g}.')):
                _,_,gate,code=key.split('.')
                if code in ('day','static'): v=p.a_e
                elif code=='zero': v=torch.zeros_like(p.a_e)
                elif code=='wrong': v=donor_codes[n,donor[sid]]
                else: v=banks[n,group]
                state=m.intervene(p,code=v,gate=1. if gate=='one' else None)
                params[key]=dict(**record_state(state),context_cache_key=ctx.key,donor=donor[sid] if code=='wrong' else None)
                states[key]=(m,state,tags[n,group],None)
        states['Frozen']=(base,None,basetag,(nm,ns));states['Moments']=(base,None,basetag,(tm,ts))
        pf=root/'parameters'/f'{sid}.json';confirmed(pf,dict(intervals_s=c.intervals_s.tolist(),states=params,base=basetag));h=digest(pf);qid=identity(q.tolist())
        for key in cfg['bkeys']:
            m,p,ck,scale=states[key];path=run_sequence(out,'B',job,seed,sid,key,m,p,neural,q,ys,ym,scale,dict(model=ck,parameters_sha256=h,endpoint_identity=qid),pf,lock,model_id)
            if key.endswith('.one.zero'): replays.append(compare_points('B',job,sid,key,path,pred_path(out,'B',job,sid,'Moments'),'moments'))
            if key.startswith('n1.') and key.endswith('.wrong') and donor[sid]==SOURCES[0]: replays.append(compare_points('B',job,sid,key,path,pred_path(out,'B',job,sid,key.replace('.wrong','.mean')),'wrong'))
        print(f'B {job} {sid} 48 conditions',flush=True);del neural
    assert all(before[k]==tensor_hash(m.state_dict()) for k,m in models.items()) and tensor_hash(base.state_dict())==bh
    write_json(root/'complete.json',dict(status='complete',frozen=True,replays=replays,**resources(start)))


def run(args):
    out=args.out; lock=protocol(out);mp=out/'models_sealed.json';mr=read(mp);assert mr['protocol']==lock and mr['status']=='locked';model_id=digest(mp)
    dev=cuda(args.part=='B'); files=mr['files']
    with torch.no_grad():
        if args.part=='A':
            for j in read(out/'A/jobs.json'):
                if j['seed']==args.seed: archive_job(out,j,dev,lock,model_id,files)
        else: prospective_job(out,args.seed,dev,lock,model_id,files)


if __name__=='__main__':
    def cli(p):
        p.add_argument('--part',choices=['A','B'],required=True);p.add_argument('--seed',type=int,choices=range(3),required=True)
    run(arguments('Predict from the registered neural prefix with zero target updates',cli))
