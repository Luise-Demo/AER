"""Registered GPU diagnostics for Indy, isolated from historical experiments."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, replace
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import (
    AccessLedger, TimeContract, digest, identity, seal, timestamp, verify_seal, write_json)
from src.body.data.reaching_aer_benchmark.io import NeuralReader
from src.body.evaluation.reaching_aer_benchmark.metrics import metrics, save_predictions, validate_prediction
from src.body.models.reaching_aer_benchmark import BenchmarkAER, current_model
from src.body.models.reaching_context_adaptation import moments
from src.body.models.reaching_phasec2_aer import AERParameters
from src.body.models.indy_diagnostic_adapters import make_adapter, shuffle_context, without_operator
from src.body.models.dandi_aer import batch_context_encoders
from src.body.trainers.reaching_aer_benchmark.workflow import PermittedSession, normalizer
from src.body.trainers.reaching_aer_benchmark.runtime import fit_current, seed_all

PROJECT = Path(__file__).resolve().parents[2]
ORIGINAL = PROJECT/'outputs/reaching/aer_cross_animal_benchmark_20261012'
MOMENTS = PROJECT/'outputs/reaching/indy_multisession_moments_20261030/revision2'
DEFAULT = PROJECT/'outputs/reaching/indy_aer_diagnosis_20261030'
REPORT = PROJECT/'reports/indy_aer_diagnosis_20261030'
ADAPTERS = ['gate_only', 'static_gate', 'static_residual', 'context_residual', 'context_full']
INTERVENTIONS = ['frozen_replay', 'moments_replay', 'aer_replay', 'gate_one',
    'gate_only_intervention', 'mean_code', 'mean_code_gate_one', 'no_channel',
    'no_projection', 'no_gru_input', 'no_moments', 'shuffled_context_code']
METHODS = INTERVENTIONS + ['six_'+x for x in ADAPTERS] + ['common_norm', 'session_norm'] + [
    'half_frozen', 'half_moments', 'seen_static', 'seen_context', 'unseen_static', 'unseen_context']
assert len(METHODS) == 25


def read(path):
    return json.loads(Path(path).read_text())


def inventory():
    return {r['session']: r for r in read(ORIGINAL/'manifests/data_qc.json')}


def log(**data):
    print(json.dumps(dict(at_utc=timestamp(), **data), ensure_ascii=False), flush=True)


def gpu(device, inference=False):
    if not os.environ.get('TMUX') or not device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('Actual CUDA and tmux required; no CPU fallback')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.enabled = not inference
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    return dev


def resource_record(dev, started):
    torch.cuda.synchronize(dev)
    return dict(device=str(dev), gpu_name=torch.cuda.get_device_name(dev),
        physical_cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        peak_memory_mib=torch.cuda.max_memory_allocated(dev)/2**20,
        elapsed_seconds=time.time()-started, torch_version=torch.__version__,
        cudnn_enabled=torch.backends.cudnn.enabled, tf32=False)


def prepare(out):
    rows = inventory()
    old_jobs = [j for j in read(ORIGINAL/'manifests/core_jobs.json') if j['scope'].endswith('/specialist_indy')]
    old_jobs.sort(key=lambda j: (j['scope'], j['seed']))
    folds = read(ORIGINAL/'manifests/five_folds.json')
    jobs, hashes = [], {}
    for j in old_jobs:
        j = copy.deepcopy(j)
        fold = int(j['scope'].split('/')[1])
        candidates = [list(x) for x in itertools.combinations(j['train'], 3)
            if not ({rows[s]['date'] for s in x} & {rows[s]['date'] for s in set(j['train'])-set(x)})]
        rng = np.random.default_rng(20261030+fold)
        a = sorted(candidates[int(rng.integers(len(candidates)))])
        j['half_train'], j['unseen_train'] = a, sorted(set(j['train'])-set(a))
        possible = sorted(r['session'] for r in folds if r['animal']=='indy' and r['fold']==fold
            and r['role']=='train' and r['session'] not in j['train']
            and rows[r['session']]['metadata']['recording_duration_s'] >= 300)
        development, dates = [], set()
        for sid in possible:
            if rows[sid]['date'] not in dates:
                development.append(sid); dates.add(rows[sid]['date'])
            if len(development)==2:
                break
        assert len(development)==2
        j['development'], j['fold'] = development, fold
        assert not set(development) & set(j['train']+j['validation']+j['test'])
        for role in ('train', 'validation', 'test'):
            for sid in j[role]:
                assert Path(rows[sid]['path']).stat().st_size == rows[sid]['bytes']
        task = ORIGINAL/'runs/core'/j['id']
        for stage in ('base', 'aer'):
            path = task/stage/'best.pt'
            assert digest(path)==read(task/stage/'complete.json')['checkpoint_sha256']
            hashes[str(path)] = digest(path)
        for p in (task/'normalization.json', task/'aer/code_bank.pt'):
            hashes[str(p)] = digest(p)
        for sid in j['test']:
            for method in ('frozen','aer'):
                p = ORIGINAL/'predictions/core'/j['id']/f'{sid}_{method}_60.npz'
                meta=read(p.with_suffix('.json'))['contract']; validate_prediction(p, meta)
                hashes[str(p)] = digest(p)
                hashes[str(p.with_suffix('.json'))] = digest(p.with_suffix('.json'))
                if method=='aer':
                    param=p.with_suffix('.adaptation.pt'); hashes[str(param)]=digest(param)
            p=MOMENTS/'predictions'/j['id']/f'{sid}_moments_60.npz'
            hashes[str(p)]=digest(p);hashes[str(p.with_suffix('.json'))]=digest(p.with_suffix('.json'))
        jobs.append(j)
    assert len(jobs)==15 and sum(len(j['test']) for j in jobs)==111
    deps=[Path(__file__), PROJECT/'src/body/models/indy_diagnostic_adapters.py',
        REPORT/'EXPERIMENT_PLAN.md']
    deps += [PROJECT/p for p in ['src/body/data/reaching_aer_benchmark/contracts.py',
        'src/body/data/reaching_aer_benchmark/io.py','src/body/data/odoherty_reaching.py',
        'src/body/models/reaching_aer_benchmark.py','src/body/models/reaching_decoders.py',
        'src/body/models/reaching_context_adaptation.py','src/body/models/reaching_phasec2_aer.py',
        'src/body/models/reaching_phasec2_aer_extended.py','src/body/models/dandi_aer.py',
        'src/body/trainers/reaching_aer_benchmark/workflow.py','src/body/trainers/reaching_aer_benchmark/runtime.py',
        'src/body/evaluation/reaching_aer_benchmark/metrics.py']]
    config=dict(created_at=timestamp(),created_unix=time.time(),base_steps=2000,adapter_steps=1000,
        teacher_steps=200,batch_size=192,lr=.001,weight_decay=.0001,regularization=.0001,
        seeds=[0,1,2],methods=METHODS,expected_predictions=2775,expected_base_fits=45,
        expected_adapter_fits=135,expected_teacher_cases=30,expected_teacher_fits=90,
        code_hashes={str(p.resolve()):digest(p) for p in deps},
        primary_comparisons=[['six_context_residual','six_static_residual'],
            ['six_context_full','six_static_gate'],['six_context_residual','moments_replay'],
            ['session_norm','common_norm'],['unseen_context','unseen_static'],['seen_context','seen_static']],
        interaction=['unseen_context','unseen_static','seen_context','seen_static'],
        practical_delta_r2=.01,statistics_seed=20261013,bootstrap_repeats=10000,
        replay=dict(frozen_atol=.001,moments_atol=.001,aer_atol=.01,rtol=1e-5,aer_rtol=1e-4,r2_atol=1e-5))
    write_json(out/'jobs.json',jobs,exclusive=True)
    write_json(out/'config.json',config,exclusive=True)
    write_json(out/'legacy_hashes.json',hashes,exclusive=True)
    seal(out/'protocol_lock.json','protocol',[out/'jobs.json',out/'config.json',out/'legacy_hashes.json'])
    log(event='prepared',jobs=15,methods=len(METHODS),expected_predictions=2775)


def verify(out, legacy=False):
    verify_seal(out/'protocol_lock.json','protocol')
    c=read(out/'config.json')
    for name,sha in c['code_hashes'].items():
        if digest(Path(name)) != sha:
            raise RuntimeError('Locked implementation changed: '+name)
    if legacy:
        for name,sha in read(out/'legacy_hashes.json').items():
            if digest(Path(name)) != sha:
                raise RuntimeError('Legacy artifact changed: '+name)
    return c


def load_base(path,dev):
    model=current_model().to(dev)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
    return model.eval()


def old_models(job,dev):
    task=ORIGINAL/'runs/core'/job['id']
    stats=read(task/'normalization.json')
    base=load_base(task/'base/best.pt',dev).requires_grad_(False)
    aer=batch_context_encoders(BenchmarkAER(copy.deepcopy(base),stats)).to(dev)
    aer.load_state_dict(torch.load(task/'aer/best.pt',map_location='cpu',weights_only=False)['model'])
    return base,aer.eval().requires_grad_(False),stats


def stats_tensors(stats,dev):
    return [torch.tensor(stats[k],device=dev) for k in ('neural_mean','neural_std','velocity_mean','velocity_std')]


def device_session(s,dev):
    s.context_moments={seconds:tuple(x.to(dev) for x in moments(c)) for seconds,c in s.contexts.items()}
    s.contexts={seconds:c.to(dev) for seconds,c in s.contexts.items()}
    s.counts=s.counts.to(dev);s.y=s.y.to(dev);s.indices=s.indices.to(dev)
    s.offsets=torch.arange(-99,1,device=dev)
    return s


def batch(s,ids):
    ids=torch.as_tensor(ids,device=s.counts.device)
    return s.counts[s.indices[ids,None]+s.offsets[None]],s.y[ids]


def sample(sessions,step,seed,tag,batch_size,path=None):
    rng=np.random.default_rng(int(identity([seed,step,tag])[:8],16))
    s=sessions[int(rng.integers(len(sessions)))]
    begin=int(rng.integers(max(1,len(s.y)-batch_size+1)))
    ids=np.arange(begin,min(begin+batch_size,len(s.y)))
    if path is not None:
        with path.open('a') as f:
            f.write(json.dumps(dict(step=step,session=s.sid,first_index=begin,last_index=int(ids[-1]),
                count=len(ids),raw_support_s=[float(s.support[ids[0],0]),float(s.support[ids[-1],1])]))+'\n')
    return s,ids


def predict_source(model,s,stats,reference=None,*,normalization='moments',ids=None):
    nm,ns,ym,ys=stats_tensors(stats,s.counts.device)
    if ids is None: ids=np.arange(0,len(s.y),5)
    p=model.infer(reference,s.contexts[60]) if hasattr(model,'infer') else None
    outputs=[]
    with torch.no_grad():
        for begin in range(0,len(ids),384):
            x,_=batch(s,ids[begin:begin+384])
            if p is not None: y=model.predict(x,p)
            else:
                mean,std=s.context_moments[60] if normalization=='moments' else (nm,ns)
                y=model.velocity_decoder(model.encoder((x-mean)/std)[:,-1])
            outputs.append((y*ys+ym).cpu().numpy())
    return np.concatenate(outputs)


def sampling_cost(path,sessions):
    lookup={s.sid:s for s in sessions}; masks={s.sid:np.zeros(len(s.y),bool) for s in sessions}
    records=[json.loads(x) for x in path.read_text().splitlines()]
    for r in records: masks[r['session']][r['first_index']:r['last_index']+1]=True
    union=0.
    for sid,mask in masks.items():
        supports=lookup[sid].support[mask]
        merged=[]
        for a,b in supports:
            if merged and a<=merged[-1][1]: merged[-1][1]=max(b,merged[-1][1])
            else: merged.append([float(a),float(b)])
        union+=sum(b-a for a,b in merged)
    return dict(permitted_sessions=[s.sid for s in sessions],
        permitted_query_seconds=sum(len(s.y)*.02 for s in sessions),
        unique_label_endpoints=sum(int(x.sum()) for x in masks.values()),
        unique_label_raw_support_union_seconds=union,
        sampled_endpoint_exposure_seconds=sum(r['count']*.02 for r in records),
        attempted_updates=len(records),unique_step_count=len({r['step'] for r in records}))


def fit_stage(task,name,model,stats,train,val,reference,job,c,*,base_norm=None,pilot=False):
    directory=task/name;directory.mkdir(parents=True,exist_ok=True)
    sampling=directory/'sampling.jsonl'
    steps=(c['base_steps'] if base_norm is not None else c['adapter_steps']) if not pilot else 2
    nm,ns,ym,ys=stats_tensors(stats,next(model.parameters()).device)
    is_base=base_norm is not None
    diagnostics=[]
    def train_batch(m,step):
        s,ids=sample(train,step,job['seed'],'base_matched' if is_base else 'adapter_matched',c['batch_size'],sampling)
        x,y=batch(s,ids)
        if is_base:
            mean,std=s.context_moments[60] if base_norm=='session' else (nm,ns)
            pred=m.velocity_decoder(m.encoder((x-mean)/std)[:,-1]);penalty=x.new_zeros(())
        else:
            p=m.infer(reference,s.contexts[(30,60)[step%2]])
            source_p=m.infer(reference,reference)
            penalty=m.parameter_penalty(p)+m.parameter_penalty(source_p)
            if hasattr(m,'channel_penalties'):
                diagonal,mixing=m.channel_penalties(p);penalty=penalty+diagonal+mixing
            penalty=penalty*c['regularization'];pred=m.predict(x,p)
            if step in (0,1,9,99,499,999):
                diagnostics.append(dict(step=step,alpha=float(p.alpha_o.detach()),penalty=float(penalty.detach()),
                    data_mse=float((pred-(y-ym)/ys).square().mean().detach()),
                    code_norm=float(p.a_e.detach().norm()) if hasattr(p,'a_e') else None))
        return pred,(y-ym)/ys,penalty
    def validate(m):
        scores=[]
        for s in val:
            ids=np.arange(0,len(s.y),5)
            if pilot:ids=ids[:32]
            prediction=predict_source(m,s,stats,reference,ids=ids)
            scores.append(metrics(s.y[torch.as_tensor(ids,device=s.y.device)].cpu().numpy(),prediction)['r2_mean'])
        return float(np.mean(scores))
    before={k:v.detach().cpu().clone() for k,v in model.base.state_dict().items()} if hasattr(model,'base') else None
    contract=dict(objective='current_only',stage=name,job_id=job['id'],seed=job['seed'],
        train=[s.sid for s in train],validation=[s.sid for s in val],normalization=stats,
        training_normalization=base_norm,selection_normalization='moments60',
        protocol_sha256=digest(task.parent.parent/'protocol_lock.json') if not pilot else 'source_pilot',
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        base_state_identity=identity({k:float(v.double().sum()) for k,v in before.items()}) if before else None)
    started=time.time()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c['lr'],weight_decay=c['weight_decay'])
    result=fit_current(model,optimizer,directory=directory,contract=contract,steps=steps,
        train_batch=train_batch,validation=validate,interval=1 if pilot else 100)
    if before is not None:
        assert all(torch.equal(v,model.base.state_dict()[k].detach().cpu()) for k,v in before.items())
        assert all(not p.requires_grad and p.grad is None for p in model.base.parameters())
    if not (directory/'cost.json').exists():
        write_json(directory/'cost.json',dict(stage=name,trainable_parameters=contract['trainable_parameters'],
            **sampling_cost(sampling,train),**resource_record(next(model.parameters()).device,started),
            validation_checks=len(result['history']),frozen_base_unchanged=before is not None))
        write_json(directory/'training_diagnostics.json',diagnostics)
    return model


def train_job(out,job,dev):
    c=verify(out);task=out/'runs'/job['id'];task.mkdir(parents=True,exist_ok=True)
    if (task/'training_complete.json').exists():
        verify_seal(task/'model_lock.json','final_model');return
    started=time.time();rows=inventory()
    roles={**{s:'train' for s in job['train']},**{s:'validation' for s in job['validation']}}
    ledger=AccessLedger(task/'training_access.jsonl',roles,job['scope'])
    sessions={sid:PermittedSession(rows[sid],ledger) for sid in roles}
    half_stats=normalizer([sessions[s] for s in job['half_train']],balanced=True)
    write_json(task/'half_normalization.json',half_stats)
    base,old_aer,stats=old_models(job,dev);del old_aer
    for sid,s in sessions.items():device_session(s,dev)
    train=[sessions[s] for s in job['train']];val=[sessions[s] for s in job['validation']]
    reference=train[0].contexts[32]
    for kind in ADAPTERS:
        seed_all(job['seed']);model=make_adapter(base,stats,kind).to(dev)
        fit_stage(task,'six_'+kind,model,stats,train,val,reference,job,c)
        del model
    for kind in ('common_norm','session_norm'):
        seed_all(job['seed']);model=current_model().to(dev)
        fit_stage(task,kind,model,stats,train,val,reference,job,c,
                  base_norm='session' if kind=='session_norm' else 'common')
        del model
    half=[sessions[s] for s in job['half_train']];unseen=[sessions[s] for s in job['unseen_train']]
    half_reference=half[0].contexts[32]
    seed_all(job['seed']);half_base=current_model().to(dev)
    fit_stage(task,'half_base',half_base,half_stats,half,val,half_reference,job,c,base_norm='common')
    for pool_name,pool in [('seen',half),('unseen',unseen)]:
        for mode in ('static','context'):
            seed_all(job['seed']);model=make_adapter(half_base,half_stats,mode+'_residual').to(dev)
            fit_stage(task,pool_name+'_'+mode,model,half_stats,pool,val,half_reference,job,c)
            del model
    stages=['six_'+x for x in ADAPTERS]+['common_norm','session_norm','half_base',
        'seen_static','seen_context','unseen_static','unseen_context']
    files=[task/s/'best.pt' for s in stages]+[task/'half_normalization.json',out/'config.json']
    seal(task/'model_lock.json','final_model',files,job_id=job['id'],target_gradient_steps=0)
    write_json(task/'training_complete.json',dict(status='complete',stages=stages,**resource_record(dev,started)))
    log(event='training_complete',job=job['id'],**resource_record(dev,started))


def source_ids(s,a,b):
    neural=s.contract.neural_support(s.ends)
    return np.flatnonzero((neural[:,0]>s.start+a+1e-9)&(neural[:,1]<s.start+b-1e-9)&
        (s.support[:,0]>s.start+a+1e-9)&(s.support[:,1]<s.start+b-1e-9))


def teacher_job(out,job,dev):
    c=verify(out);task=out/'runs'/job['id'];started=time.time()
    if (task/'teacher_complete.json').exists():return
    base,aer,stats=old_models(job,dev);rows=inventory()
    roles={**{s:'train' for s in job['train']},**{s:'development' for s in job['development']}}
    ledger=AccessLedger(task/'teacher_access.jsonl',roles,job['scope']+'/source_teacher')
    reference=NeuralReader(Path(rows[job['train'][0]]['path']),TimeContract(),ledger).context(32).to(dev)
    nm,ns,ym,ys=stats_tensors(stats,dev);cases=[]
    for sid in job['development']:
        directory=task/'teachers'/sid;directory.mkdir(parents=True,exist_ok=True)
        if (directory/'complete.json').exists():cases.append(read(directory/'complete.json'));continue
        s=device_session(PermittedSession(rows[sid],ledger),dev)
        fit_ids,validation_ids,evaluation_ids=[source_ids(s,*ab) for ab in [(60,108),(108,120),(180,300)]]
        assert min(map(len,(fit_ids,validation_ids,evaluation_ids)))>100
        with torch.no_grad():p=aer.infer(reference,s.contexts[60]);p1=aer.intervene(p,gate=1.)
        tm,ts=s.context_moments[60];results=[];predictions={}
        def evaluate(model,kind,code=None,ids=evaluation_ids):
            outputs=[];model.eval()
            with torch.no_grad():
                if kind=='code':parameters=model.intervene(p1,code=code,gate=1.)
                for begin in range(0,len(ids),384):
                    x,_=batch(s,ids[begin:begin+384])
                    if kind in ('aer','gate_one','code'):
                        parameters=p if kind=='aer' else p1 if kind=='gate_one' else parameters
                        y=model.predict(x,parameters)
                    else:y=model.velocity_decoder(model.encoder((x-tm)/ts)[:,-1])
                    outputs.append((y*ys+ym).cpu().numpy())
            return np.concatenate(outputs)
        predictions['moments']=evaluate(base,'moments')
        predictions['aer']=evaluate(aer,'aer');predictions['gate_one']=evaluate(aer,'gate_one')
        for kind in ('code','projector','readout'):
            seed_all(job['seed']);stage_start=time.time()
            model=copy.deepcopy(aer if kind=='code' else base).requires_grad_(False)
            if kind=='code':
                code=torch.nn.Parameter(p1.a_e.detach().clone());params=[code];initial=None;lr=.03
            else:
                module=model.encoder.projection[0] if kind=='projector' else model.velocity_decoder
                module.requires_grad_(True);params=list(module.parameters());initial=[x.detach().clone() for x in params]
                code=None;lr=.001
            optimizer=torch.optim.Adam(params,lr=lr);best=-float('inf');history=[];best_state=None
            for step in range(c['teacher_steps']):
                model.train()
                if hasattr(model,'base'):model.base.encoder.gru.train()
                rng=np.random.default_rng(int(identity([job['seed'],sid,step,'teacher'])[:8],16))
                begin=int(rng.integers(max(1,len(fit_ids)-c['batch_size']+1)))
                ids=fit_ids[begin:begin+c['batch_size']];x,y=batch(s,ids)
                optimizer.zero_grad(set_to_none=True)
                if kind=='code':
                    value=model.predict(x,model.intervene(p1,code=code,gate=1.));penalty=code.square().mean()
                else:
                    value=model.velocity_decoder(model.encoder((x-tm)/ts)[:,-1])
                    penalty=sum((v-v0).square().mean() for v,v0 in zip(params,initial))
                loss=(value-(y-ym)/ys).square().mean()+.0001*penalty
                if not torch.isfinite(loss):raise FloatingPointError('Teacher nonfinite')
                loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step()
                if (step+1)%20==0:
                    pred=evaluate(model,kind,code,validation_ids)
                    score=metrics(s.y[torch.as_tensor(validation_ids,device=dev)].cpu().numpy(),pred)['r2_mean']
                    history.append(dict(step=step+1,validation_r2=score,training_loss=float(loss.detach())))
                    if score>best:
                        best=score;best_state=[v.detach().clone() for v in params];best_step=step+1
            assert best_state is not None
            with torch.no_grad():
                for v,best_value in zip(params,best_state):v.copy_(best_value)
            predictions[kind]=evaluate(model,kind,code)
            torch.save(dict(kind=kind,parameters=[p.detach().cpu() for p in params],best_step=best_step,
                source_session=sid),directory/(kind+'.pt'))
            results.append(dict(method=kind,history=history,best_step=best_step,trainable_parameters=sum(p.numel() for p in params),
                **resource_record(dev,stage_start)))
            del model
        truth=s.y[torch.as_tensor(evaluation_ids,device=dev)].cpu().numpy()
        # These development truth values are stored only after all support fits finish.
        np.savez_compressed(directory/'predictions.npz',truth=truth,endpoints_s=s.ends[evaluation_ids],
            fit_endpoints_s=s.ends[fit_ids],validation_endpoints_s=s.ends[validation_ids],
            fit_neural_support_s=s.contract.neural_support(s.ends[fit_ids]),fit_behavior_support_s=s.support[fit_ids],
            validation_neural_support_s=s.contract.neural_support(s.ends[validation_ids]),validation_behavior_support_s=s.support[validation_ids],
            evaluation_neural_support_s=s.contract.neural_support(s.ends[evaluation_ids]),evaluation_behavior_support_s=s.support[evaluation_ids],**predictions)
        case=dict(job_id=job['id'],fold=job['fold'],seed=job['seed'],session=sid,date=rows[sid]['date'],
            fits=results,metrics={k:metrics(truth,v) for k,v in predictions.items()},
            fit_queries=len(fit_ids),validation_queries=len(validation_ids),evaluation_queries=len(evaluation_ids),
            data_role='source_development_not_formal_test',source_model_never_trained_or_selected_on_this_session=True,
            prediction_sha256=digest(directory/'predictions.npz'))
        write_json(directory/'complete.json',case);cases.append(case)
        log(event='teacher_complete',job=job['id'],session=sid)
        aer.clear_context_cache()
    write_json(task/'teacher_complete.json',dict(status='complete',cases=cases,**resource_record(dev,started)))


def load_parameters(path,dev):
    value=torch.load(path,map_location='cpu',weights_only=False)
    for k,v in value.items():
        value[k]={name:x.to(dev) for name,x in v.items()} if isinstance(v,dict) else v.to(dev)
    return AERParameters(**value)


def parameter_record(model,p):
    record=dict(alpha=float(p.alpha_o))
    if hasattr(p,'a_e'):
        record.update(code=p.a_e.cpu().tolist(),code_norm=float(p.a_e.norm()))
        op=p.operators;enc=model.base.encoder
        record.update(channel_diagonal_norm=float(op['diagonal'].norm()),channel_bias_norm=float(op['bias'].norm()),
            channel_mixing_norm=float(op['mixing'].norm()),
            projection_relative_norm=float(op['projection'].norm()/enc.projection[0].weight.norm()),
            gru_input_relative_norm=float(op['weight_ih_l0'].norm()/enc.gru.weight_ih_l0.norm()))
    return record


def predict_job(out,job,dev):
    c=verify(out);task=out/'runs'/job['id'];lock=task/'model_lock.json';verify_seal(lock,'final_model')
    if (task/'prediction_complete.json').exists():return
    started=time.time();base,aer,stats=old_models(job,dev);rows=inventory()
    half_stats=read(task/'half_normalization.json');half_base=load_base(task/'half_base/best.pt',dev).requires_grad_(False)
    all_models={};model_stats={}
    for kind in ADAPTERS:
        name='six_'+kind;model=make_adapter(base,stats,kind).to(dev)
        model.load_state_dict(torch.load(task/name/'best.pt',map_location='cpu',weights_only=False)['model'])
        all_models[name]=model.eval().requires_grad_(False);model_stats[name]=stats
    for name in ('common_norm','session_norm'):
        all_models[name]=load_base(task/name/'best.pt',dev).requires_grad_(False);model_stats[name]=stats
    for pool in ('seen','unseen'):
        for kind in ('static','context'):
            name=pool+'_'+kind;model=make_adapter(half_base,half_stats,kind+'_residual').to(dev)
            model.load_state_dict(torch.load(task/name/'best.pt',map_location='cpu',weights_only=False)['model'])
            all_models[name]=model.eval().requires_grad_(False);model_stats[name]=half_stats
    ledger=AccessLedger(task/'prediction_access.jsonl',
        {**{s:'train' for s in job['train']},**{s:'test' for s in job['test']}},job['scope'],lock)
    references={sid:NeuralReader(Path(rows[sid]['path']),TimeContract(),ledger).context(32).to(dev)
        for sid in {job['train'][0],job['half_train'][0]}}
    reference=references[job['train'][0]];half_reference=references[job['half_train'][0]]
    bank=torch.load(ORIGINAL/'runs/core'/job['id']/'aer/code_bank.pt',map_location='cpu',weights_only=False)
    mean_code=bank['mean'].to(dev);nm,ns,ym,ys=stats_tensors(stats,dev)
    hnm,hns,hym,hys=stats_tensors(half_stats,dev)
    before={name:{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        for name,model in {'base':base,'aer':aer,'half':half_base,**all_models}.items()}
    files=[];diagnostics=[];replays=[]
    with torch.no_grad():
        for sid in job['test']:
            reader=NeuralReader(Path(rows[sid]['path']),TimeContract(),ledger)
            query=reader.contract.query_endpoints(reader.start,reader.stop,60,20)
            qid=identity(query.tolist());support=reader.contract.neural_support(query)
            cpu_context=reader.context(60);tm,ts=[x.to(dev) for x in moments(cpu_context)];context=cpu_context.to(dev)
            old_path=ORIGINAL/'predictions/core'/job['id']/f'{sid}_aer_60.npz'
            p=load_parameters(old_path.with_suffix('.adaptation.pt'),dev)
            actual=aer.infer(reference,context)
            order_seed=int(identity([job['id'],sid,'shuffle'])[:8],16)
            shuffled=aer.infer(reference,shuffle_context(context,order_seed))
            states=dict(aer_replay=p,gate_one=aer.intervene(p,gate=1.),
                gate_only_intervention=aer.intervene(p,code=torch.zeros_like(p.a_e)),
                mean_code=aer.intervene(p,code=mean_code),mean_code_gate_one=aer.intervene(p,code=mean_code,gate=1.),
                no_channel=without_operator(p,'channel'),no_projection=without_operator(p,'projection'),
                no_gru_input=without_operator(p,'gru_input'),no_moments=aer.intervene(p,disable_moments=True),
                shuffled_context_code=aer.intervene(p,code=shuffled.a_e))
            for name,model in all_models.items():
                if hasattr(model,'infer'):
                    states[name]=model.infer(half_reference if name.startswith(('seen','unseen')) else reference,context)
            # No later neural sample can enter the context/model parameters.
            first=int(np.floor((query[0]-reader.start)/.004))-99
            last=int(np.rint((query[-1]-reader.start)/.004))
            ends=reader.start+np.arange(first,last+1)*.004
            neural=torch.from_numpy(reader.counts(ends,allowed=(reader.start+60,reader.stop),purpose='frozen_query_inference')).to(dev)
            indices=torch.as_tensor(np.rint((query-reader.start)/.004).astype(int)-first,device=dev)
            offsets=torch.arange(-99,1,device=dev)
            paths={};record=dict(job_id=job['id'],seed=job['seed'],fold=job['fold'],session=sid,date=rows[sid]['date'],
                current_code_gpu_vs_archive_l2=float((actual.a_e-p.a_e).norm()),
                current_gate_gpu_vs_archive_abs=float((actual.alpha_o-p.alpha_o).abs()),
                source_mean_code_distance=float((p.a_e-mean_code).norm()),
                **parameter_record(aer,p),trained={name:parameter_record(all_models[name],state)
                    for name,state in states.items() if name in all_models})
            parameter_path=out/'parameters'/job['id']/(sid+'.pt');parameter_path.parent.mkdir(parents=True,exist_ok=True)
            saved_parameters={name:{k:({kk:vv.detach().cpu() for kk,vv in v.items()} if isinstance(v,dict) else v.detach().cpu())
                for k,v in vars(state).items()} for name,state in states.items()}
            if parameter_path.exists():
                previous=torch.load(parameter_path,map_location='cpu',weights_only=False)
                for name,values in saved_parameters.items():
                    for key,value in values.items():
                        if isinstance(value,dict):
                            assert all(torch.equal(v,previous[name][key][k]) for k,v in value.items())
                        else:assert torch.equal(value,previous[name][key])
            else:torch.save(saved_parameters,parameter_path)
            param_sha=digest(parameter_path)
            for name in METHODS:
                path=out/'predictions'/job['id']/f'{sid}_{name}.npz'
                meta=dict(job_id=job['id'],fold=job['fold'],seed=job['seed'],session=sid,date=rows[sid]['date'],
                    animal='indy',method=name,context_seconds=60,query_identity=qid,time_contract=asdict(reader.contract),
                    units='mm/s',target_gradient_steps=0,model_lock_sha256=digest(lock),
                    parameters_sha256=param_sha,protocol_sha256=digest(out/'protocol_lock.json'))
                if path.exists():validate_prediction(path,meta)
                else:
                    outputs=[]
                    for begin in range(0,len(query),384):
                        x=neural[indices[begin:begin+384,None]+offsets[None]]
                        if name in ('frozen_replay','moments_replay'):
                            mean,std=(nm,ns) if name=='frozen_replay' else (tm,ts)
                            y=base.velocity_decoder(base.encoder((x-mean)/std)[:,-1])*ys+ym
                        elif name in ('half_frozen','half_moments'):
                            mean,std=(hnm,hns) if name=='half_frozen' else (tm,ts)
                            y=half_base.velocity_decoder(half_base.encoder((x-mean)/std)[:,-1])*hys+hym
                        elif name in ('common_norm','session_norm'):
                            model=all_models[name];y=model.velocity_decoder(model.encoder((x-tm)/ts)[:,-1])*ys+ym
                        else:
                            model=all_models.get(name,aer)
                            y=model.predict(x,states[name])
                            y=y*hys+hym if name.startswith(('seen','unseen')) else y*ys+ym
                        outputs.append(y.cpu().numpy())
                    save_predictions(path,np.concatenate(outputs),query,support,contract=meta)
                paths[name]=path;files.append(str(path))
            record['prediction_rms_change_mm_s']={}
            with np.load(paths['moments_replay']) as m,np.load(paths['aer_replay']) as a:
                for name,path in paths.items():
                    with np.load(path) as f:
                        pred=f['prediction']
                        record['prediction_rms_change_mm_s'][name]=dict(
                            vs_moments=float(np.sqrt(np.mean((pred-m['prediction'])**2))),
                            vs_aer=float(np.sqrt(np.mean((pred-a['prediction'])**2))))
            for kind in ('frozen','moments','aer'):
                old=(MOMENTS/'predictions'/job['id']/f'{sid}_moments_60.npz' if kind=='moments' else
                    ORIGINAL/'predictions/core'/job['id']/f'{sid}_{kind}_60.npz')
                with np.load(old) as a,np.load(paths[kind+'_replay']) as b:
                    np.testing.assert_array_equal(a['endpoints_s'],b['endpoints_s'])
                    np.testing.assert_allclose(a['prediction'],b['prediction'],
                        atol=c['replay'][kind+'_atol'],rtol=c['replay']['aer_rtol' if kind=='aer' else 'rtol'])
                    replays.append(dict(session=sid,method=kind,max_absolute_error_mm_s=float(np.abs(a['prediction']-b['prediction']).max())))
            diagnostics.append(record)
            for model in [aer,*all_models.values()]:
                if hasattr(model,'clear_context_cache'):model.clear_context_cache()
                elif hasattr(model,'_context_latents'):model._context_latents.clear()
            del neural,context,cpu_context,states
            log(event='predicted',job=job['id'],session=sid,methods=len(METHODS),elapsed_seconds=time.time()-started)
    for name,model in {'base':base,'aer':aer,'half':half_base,**all_models}.items():
        assert all(torch.equal(v,model.state_dict()[k].cpu()) for k,v in before[name].items())
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    write_json(task/'operator_diagnostics.json',diagnostics)
    write_json(task/'prediction_complete.json',dict(status='complete',files=files,replays=replays,
        frozen_states_unchanged=True,**resource_record(dev,started)))


def pilot(out,dev):
    c=read(out/'config.json');job=read(out/'jobs.json')[0];rows=inventory()
    task=out/'pilot';task.mkdir(parents=True,exist_ok=True)
    ledger=AccessLedger(task/'access.jsonl',{s:'train' for s in job['train']},'source_only_pilot')
    s=device_session(PermittedSession(rows[job['train'][0]],ledger),dev)
    base,aer,stats=old_models(job,dev);reference=s.contexts[32];context=s.contexts[60]
    x,y=batch(s,np.arange(16));nm,ns,ym,ys=stats_tensors(stats,dev)
    with torch.no_grad():
        p=aer.infer(reference,context);zero=aer.intervene(p,code=torch.zeros_like(p.a_e),gate=1.)
        tm,ts=s.context_moments[60]
        expected=base.velocity_decoder(base.encoder((x-tm)/ts)[:,-1])
        torch.testing.assert_close(aer.predict(x,zero),expected,atol=1e-5,rtol=1e-5)
        shuffled=shuffle_context(context,123)
        for a,b in zip(moments(context),moments(shuffled)):torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
        for key in ('channel','projection','gru_input'):
            assert torch.isfinite(aer.predict(x,without_operator(p,key))).all()
    for kind in ADAPTERS:
        seed_all(job['seed']);model=make_adapter(base,stats,kind).to(dev)
        fit_stage(task,'pilot_'+kind,model,stats,[s],[s],reference,job,c,pilot=True)
    for norm in ('common','session'):
        seed_all(job['seed']);model=current_model().to(dev)
        fit_stage(task,'pilot_'+norm,model,stats,[s],[s],reference,job,c,base_norm=norm,pilot=True)
    # Frozen-basis code must have a nonzero gradient through native encoder operators.
    aer.base.encoder.gru.train();code=torch.nn.Parameter(p.a_e.detach().clone())
    loss=(aer.predict(x,aer.intervene(p,code=code,gate=1.))-(y-ym)/ys).square().mean()
    loss.backward();assert code.grad is not None and float(code.grad.norm())>0
    fit_ids,val_ids,eval_ids=[source_ids(s,*ab) for ab in [(60,108),(108,120),(180,300)]]
    assert max(s.support[fit_ids,1])<min(s.contract.neural_support(s.ends[val_ids])[:,0])
    assert max(s.support[val_ids,1])<min(s.contract.neural_support(s.ends[eval_ids])[:,0])
    write_json(out/'pilot_complete.json',dict(status='passed',cuda=True,gpu_name=torch.cuda.get_device_name(dev),
        source_session=s.sid,zero_code_matches_moments=True,context_shuffle_preserves_moments=True,
        teacher_supports_disjoint=True,code_gradient_norm=float(code.grad.norm()),adapter_smoke_fits=5,base_smoke_fits=2))
    log(event='pilot_passed')


def worker(out,device,index,count,phase):
    dev=gpu(device,inference=phase=='predict');verify(out)
    if read(out/'pilot_complete.json')['status']!='passed':raise RuntimeError('Pilot required')
    jobs=read(out/'jobs.json')
    for i,job in enumerate(jobs):
        if i%count!=index:continue
        log(event='job_started',phase=phase,job=job['id'])
        if phase=='train':
            train_job(out,job,dev);teacher_job(out,job,dev)
        elif phase=='predict':predict_job(out,job,dev)
        else:raise ValueError(phase)
        torch.cuda.empty_cache()
    write_json(out/f'{phase}_worker_{index}_complete.json',dict(status='complete',index=index,count=count,at_utc=timestamp()))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=DEFAULT)
    sub=parser.add_subparsers(dest='command',required=True);sub.add_parser('prepare')
    p=sub.add_parser('pilot');p.add_argument('--device',default='cuda:0')
    p=sub.add_parser('worker');p.add_argument('--device',default='cuda:0');p.add_argument('--index',type=int,required=True)
    p.add_argument('--count',type=int,default=2);p.add_argument('--phase',choices=['train','predict'],required=True)
    args=parser.parse_args()
    if args.command=='prepare':prepare(args.out)
    elif args.command=='pilot':pilot(args.out,gpu(args.device))
    else:worker(args.out,args.device,args.index,args.count,args.phase)


if __name__=='__main__':main()
