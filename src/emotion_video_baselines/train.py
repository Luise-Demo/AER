from __future__ import annotations
import os
import json
import random
import time
import fcntl
import platform
import subprocess
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .common import save_json,digest,stamp
from .models import build_model


def scores(y:np.ndarray,p:np.ndarray)->dict:
    """Explicit fixed [0,1,2] order; absent-class macro-F1 includes zero."""
    cm=np.bincount(3*np.asarray(y,dtype=int)+np.asarray(p,dtype=int),minlength=9).reshape(3,3)
    tp=np.diag(cm); support=cm.sum(1); pp=cm.sum(0)
    recall=np.divide(tp,support,out=np.zeros(3,dtype=float),where=support>0)
    precision=np.divide(tp,pp,out=np.zeros(3,dtype=float),where=pp>0)
    f1=np.divide(2*tp,support+pp,out=np.zeros(3,dtype=float),where=support+pp>0)
    result=dict(n=int(cm.sum()),accuracy=float(tp.sum()/cm.sum()),balanced_accuracy=float(recall[support>0].mean()),macro_f1=float(f1.mean()),
                missing_classes=';'.join(str(i) for i in range(3) if not support[i]))
    for c in range(3):
        result.update({f'precision_{c}':precision[c],f'recall_{c}':recall[c],f'f1_{c}':f1[c],f'support_{c}':int(support[c])})
        for k in range(3): result[f'cm_{c}{k}']=int(cm[c,k])
    return result


def set_seed(seed:int,threads:int=2):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def atomic_torch(path:Path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)


def task_list(cfg:dict)->list[dict]:
    tasks=[]
    for protocol,fold in [('A','mixed'),('B','future')]+[('C',f'session_{s:02d}') for s in range(1,20)]:
        models=['dummy','logreg','eegnet','gru','cnn','metadata'] if protocol!='C' else ['logreg','eegnet','gru']
        for model in models:
            for seed in cfg['seeds'] if model in cfg['models'] else [0]:
                tasks.append(dict(protocol=protocol,fold=fold,model=model,seed=seed))
    return tasks


def task_id(task:dict)->str:
    return f"{task['protocol']}_{task['fold']}_{task['model']}_seed{task['seed']}"


def evaluate_to_disk(task:dict,part:pd.DataFrame,predict,folder:Path):
    predictions=[];metrics=[]
    for split in [s for s in part.split.unique() if s not in ['train','val']]:
        d=part[part.split==split].copy();prob=predict(d.row_index.to_numpy())
        assert prob.shape==(len(d),3) and np.isfinite(prob).all()
        assert np.allclose(prob.sum(1),1,atol=1e-5)
        q=d[['trial_uid','group_id','logical_trial_id','session_id','date','label']].rename(columns={'label':'true_label'})
        for key,value in task.items(): q[key]=value
        q['split']=split;q['predicted_label']=prob.argmax(1)
        for c in range(3): q[f'prob_{c}']=prob[:,c]
        predictions.append(q);metrics.append(dict(**task,split=split,**scores(q.true_label.to_numpy(),q.predicted_label.to_numpy())))
    pd.concat(predictions,ignore_index=True).to_csv(folder/'predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(folder/'metrics.csv',index=False)


def fit_classical(task,cfg,part,features,meta,folder):
    start=time.perf_counter();train=part[part.split=='train'];val=part[part.split=='val'];name=task['model']
    x=meta[['duration_seconds','bad_channel_count']].to_numpy(dtype=float) if name=='metadata' else features
    ti=train.row_index.to_numpy();vi=val.row_index.to_numpy();yt=train.label.to_numpy();yv=val.label.to_numpy()
    search=[];best=-np.inf;chosen=None
    if name=='dummy':
        chosen=DummyClassifier(strategy='prior').fit(x[ti],yt)
    else:
        for C in cfg['logreg_C']:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=C,solver='lbfgs',max_iter=3000,random_state=0))
            model.fit(x[ti],yt);score=scores(yv,model.predict(x[vi]))['macro_f1']
            search.append(dict(C=C,val_macro_f1=score,n_iter=int(model[-1].n_iter_.max())))
            if score>best: best=score;chosen=model
    joblib.dump(chosen,folder/'checkpoint.joblib')
    pd.DataFrame(search,columns=['C','val_macro_f1','n_iter']).to_csv(folder/'selection.csv',index=False)
    evaluate_to_disk(task,part,lambda ix:chosen.predict_proba(x[ix]),folder)
    save_json(folder/'complete.json',dict(status='complete',**task,fit_seconds=time.perf_counter()-start,n_train=len(ti),n_val=len(vi),
       best_val_macro_f1=best if name!='dummy' else scores(yv,chosen.predict(x[vi]))['macro_f1'],
       selected_C=float(chosen[-1].C) if name!='dummy' else None,seed_role='deterministic_fit',
       parameters=int(chosen[-1].coef_.size+chosen[-1].intercept_.size) if name!='dummy' else 0,finished_at=stamp()))


def fit_deep(task,cfg,part,x,y,folder,device):
    set_seed(task['seed'],cfg['train']['torch_threads']);model=build_model(task['model'],cfg).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['train']['learning_rate'],weight_decay=cfg['train']['weight_decay'])
    criterion=nn.CrossEntropyLoss();batch=cfg['train']['batch_size'];start=time.perf_counter()
    ti=part[part.split=='train'].row_index.to_numpy();vi=part[part.split=='val'].row_index.to_numpy()
    best=-1.;best_epoch=0;bad_epochs=0;history=[];elapsed_before=0.;first_epoch=1
    last=folder/'last.pt'
    if last.exists():
        state=torch.load(last,map_location=device,weights_only=False)
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        best=state['best'];best_epoch=state['best_epoch'];bad_epochs=state['bad_epochs'];history=state['history']
        first_epoch=state['epoch']+1;elapsed_before=state['fit_seconds']
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state(state['cuda_rng'].cpu(),device)
    @torch.no_grad()
    def predict(ix):
        model.eval(); probs=[]
        for s in range(0,len(ix),batch): probs.append(model(x[ix[s:s+batch]]).softmax(1).cpu().numpy())
        return np.concatenate(probs)
    for epoch in range(first_epoch,cfg['train']['max_epochs']+1):
        if bad_epochs>=cfg['train']['patience']: break
        epoch_start=time.perf_counter();model.train();order=np.random.permutation(ti);total=0
        for s in range(0,len(order),batch):
            ix=order[s:s+batch];opt.zero_grad(set_to_none=True);logits=model(x[ix]);loss=criterion(logits,y[ix])
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),cfg['train']['gradient_clip_norm']);opt.step()
            if hasattr(model,'constrain'):model.constrain()
            total+=float(loss.detach())*len(ix)
        prob=predict(vi);val_score=scores(y[vi].cpu().numpy(),prob.argmax(1))['macro_f1']
        val_loss=float(-np.log(prob[np.arange(len(vi)),y[vi].cpu().numpy()].clip(1e-12)).mean())
        history.append(dict(epoch=epoch,train_loss=total/len(ti),val_loss=val_loss,val_macro_f1=val_score,epoch_seconds=time.perf_counter()-epoch_start))
        if val_score>best:
            best=val_score;best_epoch=epoch;bad_epochs=0
            atomic_torch(folder/'best.pt',dict(model=model.state_dict(),task=task,config=cfg,epoch=epoch,val_macro_f1=best,parameters=sum(p.numel() for p in model.parameters())))
        else:bad_epochs+=1
        elapsed=elapsed_before+time.perf_counter()-start
        atomic_torch(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,best=best,best_epoch=best_epoch,bad_epochs=bad_epochs,
                              history=history,fit_seconds=elapsed,python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                              torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device)))
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        if epoch==1 or epoch%10==0:print(f"{stamp()} {task_id(task)} epoch={epoch} train_loss={total/len(ti):.4f} val_f1={val_score:.4f} best={best:.4f}",flush=True)
    # This single selected checkpoint generates BOTH source-reference and future predictions.
    selected=torch.load(folder/'best.pt',map_location=device,weights_only=False);model.load_state_dict(selected['model']);model.eval()
    bn_before={k:v.clone() for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    evaluate_to_disk(task,part,predict,folder)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in bn_before.items()), 'Test changed BatchNorm statistics'
    save_json(folder/'complete.json',dict(status='complete',**task,fit_seconds=elapsed_before+time.perf_counter()-start,
        n_train=len(ti),n_val=len(vi),epochs=len(history),best_epoch=best_epoch,best_val_macro_f1=best,
        parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=digest(folder/'best.pt'),
        batchnorm_frozen_verified=True,finished_at=stamp(),device=str(device),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
    del model,opt
    torch.cuda.empty_cache()


def run_worker(cfg:dict,protocols:list[str],worker_id:int,workers:int,device:str='cuda:0'):
    out=Path(cfg['output_root']);assert (out/'smoke.json').exists()
    assert json.loads((out/'smoke.json').read_text())['status']=='passed'
    assert cfg==json.loads((out/'config.json').read_text()), 'Configuration mismatch'
    # Refuse changes to training/data/model source after smoke testing/registration.
    lock=json.loads((out/'implementation_lock.json').read_text())
    for path,sha in lock.items():assert digest(path)==sha,f'Locked implementation changed: {path}'
    parts=pd.read_csv(out/'split_manifest.csv');meta=pd.read_csv(out/'presentations.csv');features=np.load(out/'log_bandpower.npy')
    x=y=None
    jobs=[t for t in task_list(cfg) if t['protocol'] in protocols]
    for i,task in enumerate(jobs):
        if i%workers!=worker_id:continue
        folder=out/'fits'/task_id(task);folder.mkdir(parents=True,exist_ok=True)
        with (folder/'worker.lock').open('w') as guard:
            try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if (folder/'complete.json').exists():continue
            save_json(folder/'task.json',dict(**task,started_at=stamp(),pid=os.getpid()))
            part=parts[(parts.protocol==task['protocol'])&(parts.fold==task['fold'])]
            print(f'{stamp()} START {task_id(task)}',flush=True)
            if task['model'] in cfg['models']:
                if x is None:
                    assert torch.cuda.is_available(), 'Formal deep training requires GPU'
                    x=torch.from_numpy(np.load(out/'eeg_scaled.npy')).to(device);y=torch.tensor(meta.label.to_numpy(),dtype=torch.long,device=device)
                fit_deep(task,cfg,part,x,y,folder,torch.device(device))
            else:fit_classical(task,cfg,part,features,meta,folder)
            print(f'{stamp()} COMPLETE {task_id(task)}',flush=True)


def environment(cfg):
    import scipy,sklearn,h5py,matplotlib
    out=Path(cfg['output_root'])
    env=dict(created_at=stamp(),python=platform.python_version(),platform=platform.platform(),hostname=platform.node(),
             versions={m.__name__:m.__version__ for m in [np,pd,torch,scipy,sklearn,h5py,matplotlib]},
             cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
             deterministic_cudnn=True,cudnn_benchmark=False,tf32=False,amp=False)
    try:env['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total','--format=csv'],text=True)
    except Exception as exc:env['nvidia_smi_error']=str(exc)
    save_json(out/'environment.json',env)
