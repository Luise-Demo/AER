"""First three chronological sessions: internal epoch selection, fresh full-source refit.
Reuses the baseline's verified grouping, model, scaling, RNG, checkpoint and metrics.
No test forward pass occurs until all final source-only fits have been sealed.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import random
import shutil
import time
from pathlib import Path
import h5py
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from .common import digest,save_json,stamp,load_config
from .data import connect_groups,purge,check_split
from .models import build_model
from .train import set_seed,atomic_torch,scores,environment

DEFAULT_CONFIG='configs/emotion_video_baselines/gru_first3_sessions.json'


def make_assignment(raw:pd.DataFrame,cfg:dict):
    d=connect_groups(raw)
    start=pd.to_datetime(d.start_time,utc=True,format='ISO8601').dt.tz_convert('Asia/Shanghai')
    stop=pd.to_datetime(d.stop_time,utc=True,format='ISO8601').dt.tz_convert('Asia/Shanghai')
    date=start.dt.strftime('%Y-%m-%d');assert (date==d.date).all(),'Stored date differs from Beijing acquisition date'
    d['date']=date;d['acquisition_time_beijing']=start.astype(str)
    order=d.assign(start=start,stop=stop).groupby('session_id').agg(first_time=('start','min'),last_time=('stop','max')).sort_values(['first_time','last_time']).reset_index()
    order['chronological_rank']=np.arange(1,len(order)+1)
    agreement={}
    for field in ['event_start_time','recording_start_time']:
        times=pd.to_datetime(d[field],utc=True,format='ISO8601')
        alternate=d.assign(t=times).groupby('session_id').t.min().sort_values().index.tolist()
        agreement[field]=alternate==order.session_id.tolist()
        assert agreement[field],f'Session ordering disagrees with {field}'
    source_sessions=order.session_id.iloc[:cfg['source_session_count']].tolist()
    d['split']=np.where(d.session_id.isin(source_sessions),'source','test')
    d,dropped=purge(d,{'source':0,'test':1})
    dropped['reason']='same_connected_video_or_logical_group_in_test; remove_source_only'
    source=d[d.split=='source'];test=d[d.split=='test']
    assert not set(source.session_id)&set(test.session_id)
    grouped=source.groupby('group_id',sort=True).agg(label=('label','first'),session_set=('session_id',lambda s:','.join(map(str,sorted(set(s))))))
    strata=grouped.session_set+':'+grouped.label.astype(str)
    it,iv=train_test_split(grouped.index,test_size=cfg['internal_validation_fraction'],random_state=cfg['split_seed'],stratify=strata)
    d['internal_split']=np.where(d.split=='test','not_used',np.where(d.group_id.isin(iv),'val','train'))
    dev=d.copy();dev['split']=np.where(dev.split=='test','test',dev.internal_split)
    leakage=check_split(dev,'FIRST3')
    for sid in source_sessions:
        assert set(source[source.session_id==sid].label)=={0,1,2}
        assert set(dev[(dev.session_id==sid)&(dev.split=='train')].label)=={0,1,2}
        assert set(dev[(dev.session_id==sid)&(dev.split=='val')].label)=={0,1,2}
    shared_dates=sorted(set(source.date)&set(test.date))
    chronological=bool(stop.loc[source.index].max()<=start.loc[test.index].min())
    assert chronological,'Observed test presentations overlap source time interval; do not silently call all test later'
    for field in ['n','n_groups','n0','n1','n2','dates','role']:order[field]=None
    for i,row in order.iterrows():
        part=d[d.session_id==row.session_id]
        for field,value in dict(n=len(part),n_groups=part.group_id.nunique(),n0=int((part.label==0).sum()),n1=int((part.label==1).sum()),n2=int((part.label==2).sum()),dates=';'.join(sorted(part.date.unique())),role='source' if row.session_id in source_sessions else 'test').items():order.at[i,field]=value
    return d,dropped,order,dict(**leakage,source_sessions=source_sessions,test_sessions=sorted(test.session_id.unique()),
        ordering_cross_checks=agreement,numeric_session_order_matches=order.session_id.tolist()==sorted(order.session_id),shared_source_test_dates=shared_dates,
        strict_date_disjoint=not shared_dates,all_test_after_source_end=chronological,source_last_time=str(stop.loc[source.index].max()),test_first_time=str(start.loc[test.index].min()),
        source_presentations=len(source),test_presentations=len(test),excluded_source_presentations=len(dropped))


def prepare(cfg:dict):
    out=Path(cfg['output_root']);out.mkdir(parents=True,exist_ok=True);base=Path(cfg['base_run']);root=Path(cfg['data_root'])
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==cfg
    original=json.loads((base/'config.json').read_text())
    for name in ['input','train','seeds']:assert cfg[name]==original[name],f'Baseline setting changed: {name}'
    assert cfg['models']['gru']==original['models']['gru']
    d,excluded,order,checks=make_assignment(pd.read_csv(root/'trials.csv'),cfg)
    # Assignments are frozen before accessing the existing, stateless input cache.
    save_json(out/'config.json',cfg);d.to_csv(out/'split_manifest.csv',index=False)
    excluded.to_csv(out/'excluded_presentations.csv',index=False);order.to_csv(out/'session_time_order.csv',index=False);save_json(out/'leakage_checks.json',checks)
    summary=[]
    for role,part in [('source',d[d.split=='source']),('internal_train',d[d.internal_split=='train']),('internal_val',d[d.internal_split=='val']),('test',d[d.split=='test'])]:
        for sid,g in [('all',part)]+[(str(s),gg) for s,gg in part.groupby('session_id')]:
            summary.append(dict(role=role,session_id=sid,n=len(g),n_groups=g.group_id.nunique(),n0=int((g.label==0).sum()),n1=int((g.label==1).sum()),n2=int((g.label==2).sum()),dates=';'.join(sorted(g.date.unique()))))
    pd.DataFrame(summary).to_csv(out/'split_summary.csv',index=False)
    old_audit=json.loads((base/'data_audit.json').read_text());old_prepared=json.loads((base/'prepared.json').read_text())
    for name,sha in old_audit['source_document_hashes'].items():assert digest(root/name)==sha,name
    for name in ['eeg_scaled.npy','presentations.csv']:
        assert digest(base/name)==old_prepared['cache_sha256'][name],name
    cached=pd.read_csv(base/'presentations.csv');manifest=json.loads((root/'manifest.json').read_text());entries={e['trial_uid']:e for e in manifest['files']}
    assert set(entries)==set(cached.trial_uid)
    eeg=np.load(base/'eeg_scaled.npy',mmap_mode='r');assert eeg.shape==(len(cached),59,2000) and eeg.dtype==np.float32
    # Read-only integrity check of current raw files and cache slices; no refiltering.
    for _,row in cached.iterrows():
        e=entries[row.trial_uid];path=root/e['path'];assert digest(path)==e['sha256'] and path.stat().st_size==e['size']
        with h5py.File(path,'r') as f:
            assert f['data'].shape==(59,row.n_samples) and int(f['label'][()])==row.label
            assert f.attrs['sampling_rate_hz']==200 and f.attrs['unit']=='uV' and f.attrs['car_applied']
            np.testing.assert_array_equal(eeg[row.row_index],f['data'][:,:2000]/np.float32(100))
    joined=d.merge(cached[['trial_uid','row_index','group_id','label','bad_channel_count','rms_uv']],on='trial_uid',suffixes=('','_cache'),validate='one_to_one')
    for field in ['row_index','group_id','label']:assert (joined[field]==joined[field+'_cache']).all()
    source=d[d.split=='source'];dummy=DummyClassifier(strategy='prior').fit(np.zeros((len(source),1)),source.label.to_numpy())
    joblib.dump(dummy,out/'dummy_checkpoint.joblib')
    save_json(out/'dummy_training_prior.json',dict(classes=dummy.classes_,probabilities=dummy.class_prior_,n_train=len(source)))
    files=[Path(__file__),Path(__file__).with_name('common.py'),Path(__file__).with_name('data.py'),Path(__file__).with_name('models.py'),Path(__file__).with_name('train.py')]
    snap=out/'source_snapshot';snap.mkdir(exist_ok=True)
    for path in files:shutil.copy2(path,snap/path.name)
    save_json(out/'implementation_lock.json',{str(p):digest(p) for p in files})
    save_json(out/'prepared.json',dict(status='passed',created_at=stamp(),source_documents_verified=True,raw_files_verified=len(cached),all_cache_slices_match_raw=True,
        prior_results_read_only=True,cache_file=str((base/'eeg_scaled.npy').resolve()),cache_sha256=digest(base/'eeg_scaled.npy'),
        base_presentations_sha256=digest(base/'presentations.csv'),split_sha256=digest(out/'split_manifest.csv'),subject_identity_confirmed=False))
    print(checks,flush=True)
    print(pd.DataFrame(summary).query("session_id=='all'").to_string(index=False),flush=True)


def check_lock(cfg):
    out=Path(cfg['output_root']);assert cfg==json.loads((out/'config.json').read_text())
    for path,sha in json.loads((out/'implementation_lock.json').read_text()).items():assert digest(path)==sha,path
    prep=json.loads((out/'prepared.json').read_text());assert digest(out/'split_manifest.csv')==prep['split_sha256']


def state_hash(model):
    h=hashlib.sha256()
    for key,value in model.state_dict().items():h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def predict(model,x,batch=32):
    model.eval();return np.concatenate([model(x[i:i+batch]).softmax(1).cpu().numpy() for i in range(0,len(x),batch)])


def fit_stage(cfg,seed:int,source:pd.DataFrame,x,y,stage:str,epochs:int|None=None):
    out=Path(cfg['output_root']);folder=out/'fits'/f'seed_{seed}'/stage;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return json.loads((folder/'complete.json').read_text())
    assert stage in ['selection','final']
    set_seed(seed,cfg['train']['torch_threads']);model=build_model('gru',cfg).cuda();initial_hash=state_hash(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['train']['learning_rate'],weight_decay=cfg['train']['weight_decay'])
    batch=cfg['train']['batch_size'];loss_fn=torch.nn.CrossEntropyLoss();selection=stage=='selection'
    ti=np.flatnonzero(source.internal_split.to_numpy()=='train') if selection else np.arange(len(source))
    vi=np.flatnonzero(source.internal_split.to_numpy()=='val') if selection else np.array([],dtype=int)
    limit=cfg['train']['max_epochs'] if selection else int(epochs)
    assert 1<=limit<=100
    best=-1.;best_epoch=0;bad=0;history=[];first=1;elapsed_before=0.;start=time.perf_counter()
    if (folder/'last.pt').exists():
        s=torch.load(folder/'last.pt',map_location='cuda:0',weights_only=False)
        assert s['config']==cfg and s['stage']==stage and s['seed']==seed and s['epoch_limit']==limit
        model.load_state_dict(s['model']);optimizer.load_state_dict(s['optimizer']);best=s['best'];best_epoch=s['best_epoch'];bad=s['bad_epochs'];history=s['history'];first=s['epoch']+1;elapsed_before=s['fit_seconds']
        random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng']);torch.set_rng_state(s['torch_rng'].cpu());torch.cuda.set_rng_state(s['cuda_rng'].cpu())
    for epoch in range(first,limit+1):
        if selection and bad>=cfg['train']['patience']:break
        model.train();total=0.;order=np.random.permutation(ti);epoch_start=time.perf_counter()
        for k in range(0,len(order),batch):
            ix=order[k:k+batch];optimizer.zero_grad(set_to_none=True);loss=loss_fn(model(x[ix]),y[ix]);assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['train']['gradient_clip_norm']);optimizer.step();total+=float(loss.detach())*len(ix)
        row=dict(epoch=epoch,train_loss=total/len(ti))
        if selection:
            probability=predict(model,x[vi],batch);truth=y[vi].cpu().numpy();vf=scores(truth,probability.argmax(1))['macro_f1']
            row.update(val_macro_f1=vf,val_loss=float(-np.log(probability[np.arange(len(vi)),truth].clip(1e-12)).mean()))
            if vf>best:
                best=vf;best_epoch=epoch;bad=0
                atomic_torch(folder/'best.pt',dict(model=model.state_dict(),config=cfg,seed=seed,stage=stage,epoch=epoch,val_macro_f1=vf,initial_state_sha256=initial_hash))
            else:bad+=1
        row['epoch_seconds']=time.perf_counter()-epoch_start;history.append(row);elapsed=elapsed_before+time.perf_counter()-start
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),config=cfg,seed=seed,stage=stage,epoch=epoch,epoch_limit=limit,
            best=best,best_epoch=best_epoch,bad_epochs=bad,history=history,fit_seconds=elapsed,initial_state_sha256=initial_hash,
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        atomic_torch(folder/'last.pt',state);pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        if epoch==1 or epoch%10==0:print(f'{stamp()} {stage} seed={seed} epoch={epoch} loss={row["train_loss"]:.4f} val_f1={row.get("val_macro_f1","not_used")}',flush=True)
    if not selection:
        assert len(history)==limit
        atomic_torch(folder/'checkpoint.pt',dict(model=model.state_dict(),config=cfg,seed=seed,stage=stage,epoch=limit,selected_epoch=limit,initial_state_sha256=initial_hash,
            source_trial_uids=source.trial_uid.tolist(),parameters=sum(p.numel() for p in model.parameters()),selection_checkpoint_sha256=digest(out/'fits'/f'seed_{seed}'/'selection'/'best.pt')))
    cp=folder/('best.pt' if selection else 'checkpoint.pt')
    info=dict(status='complete',stage=stage,seed=seed,selected_epoch=best_epoch if selection else limit,epochs_executed=len(history),
        best_val_macro_f1=best if selection else None,n_train=len(ti),n_val=len(vi),parameters=sum(p.numel() for p in model.parameters()),
        initial_state_sha256=initial_hash,checkpoint_sha256=digest(cp),fit_seconds=elapsed_before+time.perf_counter()-start,finished_at=stamp())
    save_json(folder/'complete.json',info);print(f'{stamp()} COMPLETE {stage} seed={seed} chosen_epoch={info["selected_epoch"]}',flush=True)
    return info


def smoke(cfg,source,x,y):
    out=Path(cfg['output_root'])
    if (out/'smoke.json').exists():return
    set_seed(707);model=build_model('gru',cfg).cuda();opt=torch.optim.Adam(model.parameters(),lr=.001)
    index=source.assign(source_index=np.arange(len(source))).query("internal_split=='train'").groupby('label').head(4).source_index.to_numpy()
    losses=[]
    for _ in range(50):
        model.train();opt.zero_grad();loss=torch.nn.functional.cross_entropy(model(x[index]),y[index]);loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
    assert np.mean(losses[-5:])<np.mean(losses[:5])
    model.eval();p=predict(model,x[index]);single=predict(model,x[index[:1]])
    np.testing.assert_allclose(p[:1],single,atol=1e-6)
    save_json(out/'smoke.json',dict(status='passed',development_only=True,first5_loss=np.mean(losses[:5]),last5_loss=np.mean(losses[-5:]),
        trial_uids=source.iloc[index].trial_uid.tolist(),loss_curve=losses,parameters=sum(p.numel() for p in model.parameters()),trial_state_reset_verified=True))


def train_all(cfg):
    check_lock(cfg);out=Path(cfg['output_root']);assert torch.cuda.is_available();environment(cfg)
    d=pd.read_csv(out/'split_manifest.csv');source=d[d.split=='source'].copy().reset_index(drop=True)
    cache=np.load(Path(cfg['base_run'])/'eeg_scaled.npy',mmap_mode='r')
    # The GPU training tensors contain ONLY the first three sessions, including selection validation.
    x=torch.tensor(np.asarray(cache[source.row_index]),device='cuda:0');y=torch.tensor(source.label.to_numpy(),dtype=torch.long,device='cuda:0')
    smoke(cfg,source,x,y);selected=[]
    for seed in cfg['seeds']:selected.append(fit_stage(cfg,seed,source,x,y,'selection'))
    pd.DataFrame(selected).to_csv(out/'selected_epochs.csv',index=False)
    for s in selected:
        final=fit_stage(cfg,s['seed'],source,x,y,'final',s['selected_epoch'])
        assert final['initial_state_sha256']==s['initial_state_sha256'],'Refit must start at fresh original initialization'
    finals={str(seed):digest(out/'fits'/f'seed_{seed}'/'final'/'checkpoint.pt') for seed in cfg['seeds']}
    if not (out/'training_seal.json').exists():save_json(out/'training_seal.json',dict(status='sealed',created_at=stamp(),final_checkpoints=finals,
        selected_epochs={str(s['seed']):s['selected_epoch'] for s in selected},split_sha256=digest(out/'split_manifest.csv'),configuration_sha256=digest(out/'config.json'),test_inference_started=False))
    else:assert json.loads((out/'training_seal.json').read_text())['final_checkpoints']==finals


def evaluate(cfg):
    check_lock(cfg);out=Path(cfg['output_root']);seal=json.loads((out/'training_seal.json').read_text());assert seal['status']=='sealed'
    for seed in cfg['seeds']:assert digest(out/'fits'/f'seed_{seed}'/'final'/'checkpoint.pt')==seal['final_checkpoints'][str(seed)]
    if (out/'evaluation_complete.json').exists():return
    save_json(out/'evaluation_started.json',dict(started_at=stamp(),training_seal_sha256=digest(out/'training_seal.json')))
    d=pd.read_csv(out/'split_manifest.csv');test=d[d.split=='test'].copy();cache=np.load(Path(cfg['base_run'])/'eeg_scaled.npy',mmap_mode='r')
    x=torch.tensor(np.asarray(cache[test.row_index]),device='cuda:0');rows=[];replay=[]
    for seed in cfg['seeds']:
        set_seed(seed,2);model=build_model('gru',cfg).cuda().eval();path=out/'fits'/f'seed_{seed}'/'final'/'checkpoint.pt'
        cp=torch.load(path,map_location='cuda:0',weights_only=False);model.load_state_dict(cp['model'])
        probability=predict(model,x);before=state_hash(model)
        # Recreate and reload independently; use a different batch size to catch state carry/batch effects.
        restored=build_model('gru',cfg).cuda().eval();restored.load_state_dict(torch.load(path,map_location='cuda:0',weights_only=False)['model'])
        again=predict(restored,x,batch=17);err=float(np.max(np.abs(again-probability)));assert err<1e-5
        assert state_hash(model)==before
        q=test[['trial_uid','group_id','logical_trial_id','video_id','session_id','date','acquisition_time_beijing','label']].rename(columns={'label':'true_label'})
        q['seed']=seed;q['model']='gru';q['predicted_label']=probability.argmax(1)
        for c in range(3):q[f'prob_{c}']=probability[:,c]
        rows.append(q);replay.append(dict(seed=seed,max_probability_abs_difference=err,checkpoint_sha256=digest(path),status='passed'))
    dummy=joblib.load(out/'dummy_checkpoint.joblib');prob=dummy.predict_proba(np.zeros((len(test),1)));q=rows[0].copy();q['model']='dummy';q['seed']=0;q['predicted_label']=prob.argmax(1)
    for c in range(3):q[f'prob_{c}']=prob[:,c]
    rows.append(q);pd.concat(rows,ignore_index=True).to_csv(out/'predictions.csv',index=False)
    save_json(out/'checkpoint_replay.json',dict(status='passed',fits=replay))
    save_json(out/'evaluation_complete.json',dict(status='complete',finished_at=stamp(),n_test=len(test),prediction_rows=len(test)*4,
        predictions_sha256=digest(out/'predictions.csv'),test_was_used_only_after_all_final_checkpoints_sealed=True))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','train','evaluate','analyze','audit','run'])
    parser.add_argument('--config',default=DEFAULT_CONFIG);args=parser.parse_args();cfg=load_config(args.config)
    if args.command=='prepare':prepare(cfg);return
    if args.command in ['analyze','audit']:
        from .first_three_sessions_report import analyze,audit
        (analyze if args.command=='analyze' else audit)(cfg);return
    out=Path(cfg['output_root'])
    with (out/'controller.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command in ['train','run']:train_all(cfg)
        if args.command in ['evaluate','run']:evaluate(cfg)
        if args.command=='run':
            from .first_three_sessions_report import analyze
            analyze(cfg)

if __name__=='__main__':main()
