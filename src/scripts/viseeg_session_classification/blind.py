"""Separate inference process: no raw metadata, truth, condition, date or identity."""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from .common import *
from .model import Classifier, G5Classifier

def predict(c,out,device):
    lock=read(out/'MODEL_LOCK.json')
    for item in lock['models']:assert digest(out/item['path'])==item['sha256']
    files=[out/'blind_input'/name for name in ('eeg_uv.npy','index.csv','reference_uv.npy','deployment_normalization.npz')]
    sourcefiles=[Path(__file__).parent/name for name in ('common.py','model.py','blind.py','score.py')]
    prediction_lock=dict(input_sha256={str(p.relative_to(out)):digest(p) for p in files},code_sha256={str(p.relative_to(ROOT)):digest(p) for p in sourcefiles})
    if (out/'PREDICTION_LOCK.json').exists():assert read(out/'PREDICTION_LOCK.json')==prediction_lock
    else:write(out/'PREDICTION_LOCK.json',prediction_lock)
    if (out/'BLIND_SEAL.json').exists():
        seal=read(out/'BLIND_SEAL.json')
        for file,h in seal['files'].items():assert digest(out/file)==h
        return
    denied=[str((ROOT/c['bundle']).resolve()),str((out/'private').resolve()),str((out/'source').resolve()),str((out/'source_permissions.csv').resolve())]
    opened=set()
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        name=os.path.realpath(os.fsdecode(args[0]))
        if any(name==p or name.startswith(p+os.sep) for p in denied):raise PermissionError('Blind predictor forbids truth/private/source metadata: '+name)
        opened.add(name)
    sys.addaudithook(guard)
    start=time.perf_counter();outpred=out/'blind_predictions';outpred.mkdir(exist_ok=True)
    index=pd.read_csv(out/'blind_input/index.csv');x=np.load(out/'blind_input/eeg_uv.npy',mmap_mode='r')
    reference=torch.tensor(np.load(out/'blind_input/reference_uv.npy'),device=device)
    normalization=np.load(out/'blind_input/deployment_normalization.npz')
    checks=[];states=[];prediction_files=[]
    for task,conditions in c['tasks'].items():
        k=len(conditions);mean=torch.tensor(normalization[task+'_mean'],device=device);std=torch.tensor(normalization[task+'_std'],device=device)
        for seed in c['seeds']:
            records=[];extra=[]
            items=[m for m in lock['models'] if m['task']==task and m['seed']==seed]
            assert {m['method'] for m in items}==set(METHODS)
            for item in items:
                method=item['method'];base=Classifier(k).to(device)
                if method in ('Frozen','Moments'):model=base
                else:model=G5Classifier(base,mean,std).to(device)
                model.load_state_dict(load_checkpoint(out/item['path'],device)['model']);model.eval();model.requires_grad_(False)
                before=tensor_hash(model.state_dict())
                if method not in ('Frozen','Moments'):
                    rm,rs,_=moments_np(reference.cpu().numpy(),c['std_floor_uv']);ref=model.features(reference,torch.tensor(rm,device=device),torch.tensor(rs,device=device))
                for sid,g in index.groupby('anonymous_session',sort=True):
                    query=g[g.scope.isin(['target','source_paired'])].sort_values('order')
                    old=g[g.scope=='source_extra'].sort_values('order') if method=='Frozen' else g.iloc[:0]
                    if len(query)==0 and len(old)==0:continue
                    pre=g[g.prefix].sort_values('order');assert len(pre)==16
                    raw_prefix=np.array(x[pre.array_index.to_numpy()]);cm,cs,triggered=moments_np(raw_prefix,c['std_floor_uv'])
                    cm=torch.tensor(cm,device=device);cs=torch.tensor(cs,device=device)
                    with torch.inference_mode():
                        if method not in ('Frozen','Moments'):
                            ctx=model.features(torch.tensor(raw_prefix,device=device),cm,cs);code=model.code(ref,ctx)
                            states.append(dict(task=task,seed=seed,method=method,anonymous_session=sid,code=code.cpu().tolist(),prefix_n=16,updates=0,std_floor_triggers=triggered))
                        for frame,isextra in ((query,False),(old,True)):
                            for first in range(0,len(frame),64):
                                rows=frame.iloc[first:first+64];raw=torch.tensor(np.array(x[rows.array_index.to_numpy()]),device=device)
                                if method=='Frozen':logits=model((raw-mean)/std)
                                elif method=='Moments':logits=model((raw-cm)/cs)
                                else:
                                    logits=model(raw,ctx,code)
                                    zero=model(raw,ctx,code.new_zeros(11));mom=model.base((raw-cm)/cs)
                                    err=float((zero-mom).abs().max())
                                    assert torch.allclose(zero,mom,atol=c['zero_code_atol'],rtol=c['zero_code_rtol'])
                                    checks.append(dict(task=task,seed=seed,method=method,anonymous_session=sid,n=len(rows),max_logit_error=err))
                                probs=logits.softmax(-1);assert torch.isfinite(probs).all()
                                for uid,logit,prob in zip(rows.anonymous_uid,logits.cpu().numpy(),probs.cpu().numpy()):
                                    (extra if isextra else records).append(dict(task=task,seed=seed,method=method,anonymous_uid=uid,predicted_label=int(prob.argmax()),**{f'logit_{i}':float(logit[i]) for i in range(k)},**{f'probability_{i}':float(prob[i]) for i in range(k)}))
                assert tensor_hash(model.state_dict())==before
            frame=pd.DataFrame(records)
            expected=set(index[index.scope.isin(['target','source_paired'])].anonymous_uid)
            for method,g in frame.groupby('method'):
                assert g.anonymous_uid.is_unique and set(g.anonymous_uid)==expected
            p=outpred/f'{task}_seed{seed}.csv';frame.to_csv(p,index=False);prediction_files.append(p)
            p=outpred/f'{task}_seed{seed}_Frozen_extra.csv';pd.DataFrame(extra,columns=frame.columns).to_csv(p,index=False);prediction_files.append(p)
            print(f'BLIND {task} seed={seed} rows={len(frame)}',flush=True)
    pd.DataFrame(checks).to_csv(outpred/'zero_code_checks.csv',index=False)
    write(outpred/'session_states.json',states)
    write(outpred/'access_audit.json',dict(forbidden_roots=denied,opened_paths=sorted(opened),target_gradient_updates=0,batchnorm_modules=0,no_cross_trial_hidden_state=True,all_weights_unchanged=True,elapsed_seconds=time.perf_counter()-start))
    prediction_files.extend([outpred/'zero_code_checks.csv',outpred/'session_states.json',outpred/'access_audit.json'])
    write(out/'BLIND_SEAL.json',dict(sealed_at=now(),all_tasks=list(c['tasks']),all_seeds=c['seeds'],all_methods=METHODS,model_lock_sha256=digest(out/'MODEL_LOCK.json'),files={str(p.relative_to(out)):digest(p) for p in prediction_files},target_truth_read=False,scoring_allowed_after_this_seal=True))
