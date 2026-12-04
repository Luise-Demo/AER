"""Locked exploratory date-source comparison; reuses verified GRU training.

No historical artifact is modified. A/B selection and test membership are fixed
before training. All 12 final checkpoints must be sealed before new inference.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import shutil
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from .common import load_config, digest, save_json, stamp
from .data import connect_groups
from .train import environment, set_seed, scores
from .first_three_sessions import state_hash
from .fulltrial import FullTrialGRU, FullInputs, fit_stage, smoke, predict

DEFAULT_CONFIG='configs/emotion_video_baselines/gru_selected3dates_vs_matched3dates.json'
IDENTITY=['trial_uid','group_id','logical_trial_id','video_id','session_id','date','label']


def largest_remainder(counts, target):
    """Exact integer arithmetic; input date order breaks remainder ties."""
    counts=np.asarray(counts,dtype=np.int64);total=int(counts.sum());assert 0<=target<=total
    numerators=counts*target;quota=numerators//total;remainder=numerators%total
    order=sorted(range(len(counts)),key=lambda i:(-int(remainder[i]),i))
    for i in order[:int(target-quota.sum())]:quota[i]+=1
    assert int(quota.sum())==target and (quota<=counts).all()
    return quota,remainder,total


def choose_matched(pool,cfg):
    # Verified current pool consists of singleton connected groups. Never split a group.
    assert pool.group_id.nunique()==len(pool),'Non-singleton candidate groups: quotas need an explicit compatible group solution; stop rather than split.'
    rng=np.random.default_rng(cfg['sampling_seed']);selected=[];quotas=[];draw=0
    for label,target in enumerate(cfg['target_label_counts']):
        dates=sorted(pool.date.unique());parts=[pool[(pool.label==label)&(pool.date==day)].sort_values('trial_uid') for day in dates]
        counts=[len(p) for p in parts];quota,remainder,denominator=largest_remainder(counts,target)
        for day,part,n,rem in zip(dates,parts,quota,remainder):
            ids=part.trial_uid.to_numpy();chosen=rng.choice(ids,size=int(n),replace=False)
            for uid in chosen:selected.append(dict(trial_uid=uid,draw_order=draw));draw+=1
            quotas.append(dict(label=label,date=day,candidate_n=len(part),class_target=target,class_pool_n=denominator,
                exact_quota_numerator=len(part)*target,quota_floor=(len(part)*target)//denominator,remainder_numerator=int(rem),selected_n=int(n)))
    ranks=pd.DataFrame(selected);assert len(ranks)==252 and ranks.trial_uid.is_unique
    chosen=pool.merge(ranks,on='trial_uid',how='inner',validate='one_to_one').sort_values('trial_uid').reset_index(drop=True)
    omitted=pool[~pool.trial_uid.isin(chosen.trial_uid)].copy();omitted['reason']='not selected by the single preregistered matched draw'
    return chosen,omitted,pd.DataFrame(quotas)


def internal_split(source,cfg):
    group=source.groupby('group_id',sort=True).agg(label=('label','first'),date=('date','first'),dates=('date','nunique'))
    assert (group.dates==1).all()
    train,val=train_test_split(group.index,test_size=cfg['internal_validation_fraction'],random_state=cfg['split_seed'],stratify=group.date+':'+group.label.astype(str))
    source=source.copy();source['internal_split']=np.where(source.group_id.isin(val),'val','train')
    assert not set(train)&set(val)
    for _,p in source.groupby(['date','label']):assert set(p.internal_split)=={'train','val'}
    return source.sort_values('trial_uid').reset_index(drop=True)


def scope_members(d,cfg):
    result={}
    for scope,rule in cfg['test_scopes'].items():
        p=d[~d.date.isin(cfg['source_dates']['A'])] if scope=='other_dates' else d[d.date.isin(rule['dates'])]
        p=p.sort_values('trial_uid').reset_index(drop=True);assert len(p)==rule['expected_n']
        if 'expected_dates' in rule:assert p.date.nunique()==rule['expected_dates']
        result[scope]=p
    return result


def verify_predictions(p,part,seeds=(0,1,2)):
    assert len(p)==len(part)*len(seeds) and not p.duplicated(['trial_uid','seed']).any()
    assert set(p.seed)==set(seeds)
    for seed,g in p.groupby('seed'):
        q=g.merge(part[IDENTITY],on='trial_uid',how='outer',validate='one_to_one',indicator=True,suffixes=('','_meta'))
        assert (q._merge=='both').all() and len(q)==len(part)
        for key in ['group_id','logical_trial_id','video_id','session_id','date']:assert (q[key]==q[key+'_meta']).all(),key
        assert (q.true_label==q.label).all()
        prob=g[[f'prob_{c}' for c in range(3)]].to_numpy();assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
        np.testing.assert_allclose(prob.sum(1),1,atol=1e-6,rtol=0);np.testing.assert_array_equal(prob.argmax(1),g.predicted_label)


def historical_predictions(cfg,d,out):
    """C final checkpoints and both original prediction files audit the paired file."""
    full=Path(cfg['fulltrial_run']);first=Path(cfg['first10s_run']);pair=pd.read_csv(full/'paired_predictions.csv')
    assert len(pair)==2574 and not pair.duplicated(['trial_uid','seed']).any()
    assert (pair.model_first10s=='gru').all() and (pair.model_fulltrial=='gru').all() and (pair.stage=='final').all() and (pair.split=='test').all()
    old_split=pd.read_csv(first/'split_manifest.csv');oldtest=old_split[old_split.split=='test']
    oldsource=old_split[old_split.split=='source'];assert len(oldsource)==163
    current=d.set_index('trial_uid').loc[oldtest.trial_uid]
    for key in IDENTITY[1:]:np.testing.assert_array_equal(current[key],oldtest[key])
    rows=[];details=[]
    for input_name,base in [('first10s',first),('fulltrial',full)]:
        oldcfg=json.loads((base/'config.json').read_text());seal=json.loads((base/'training_seal.json').read_text())
        assert digest(base/'config.json')==seal['configuration_sha256'] and digest(base/'split_manifest.csv')==seal['split_sha256']
        assert cfg['train']==oldcfg['train'] and cfg['models']==oldcfg['models'] and cfg['seeds']==oldcfg['seeds']
        for name,sha in json.loads((base/'implementation_lock.json').read_text()).items():assert digest(name)==sha,name
        eval_done=json.loads((base/'evaluation_complete.json').read_text());assert digest(base/'predictions.csv')==eval_done['predictions_sha256']
        original=pd.read_csv(base/'predictions.csv');original=original[(original.model=='gru')&original.seed.isin(cfg['seeds'])].copy()
        verify_predictions(original,oldtest)
        p=pair[['trial_uid','seed','group_id','logical_trial_id','video_id','session_id','date','true_label',f'predicted_label_{input_name}']+[f'prob_{c}_{input_name}' for c in range(3)]].copy()
        p=p.rename(columns={f'predicted_label_{input_name}':'predicted_label',**{f'prob_{c}_{input_name}':f'prob_{c}' for c in range(3)}})
        verify_predictions(p,oldtest)
        q=p.merge(original,on=['trial_uid','seed'],how='outer',validate='one_to_one',indicator=True,suffixes=('','_original'));assert (q._merge=='both').all()
        for key in ['group_id','logical_trial_id','video_id','session_id','date','true_label','predicted_label']:
            assert (q[key]==q[key+'_original']).all(),key
        # CSV reserialization may change the last float64 bit, not model outputs.
        probability_error=float(np.max(np.abs(q[[f'prob_{c}' for c in range(3)]].to_numpy()-q[[f'prob_{c}_original' for c in range(3)]].to_numpy())))
        assert probability_error<=1e-12,probability_error
        for seed in cfg['seeds']:
            cp_path=base/'fits'/f'seed_{seed}'/'final'/'checkpoint.pt';assert digest(cp_path)==seal['final_checkpoints'][str(seed)]
            cp=torch.load(cp_path,map_location='cpu',weights_only=False)
            assert cp['seed']==seed and cp['stage']=='final' and cp['config']==oldcfg
            assert set(cp['source_trial_uids'])==set(oldsource.trial_uid) and cp['epoch']==seal['selected_epochs'][str(seed)]
            details.append(dict(input=input_name,seed=seed,n_train=163,epoch=cp['epoch'],checkpoint=str(cp_path.resolve()),sha256=digest(cp_path),csv_probability_max_abs_error=probability_error,csv_comparison_atol=1e-12))
        p['source']='C';p['input']=input_name;p['model']='gru';p['stage']='final';rows.append(p)
    result=pd.concat(rows,ignore_index=True);result.to_csv(out/'historical_C_all_test_predictions.csv',index=False)
    save_json(out/'historical_prediction_audit.json',dict(status='passed',paired_file=full/'paired_predictions.csv',paired_file_sha256=digest(full/'paired_predictions.csv'),n_presentations=858,n_seeds=3,input_versions=2,final_checkpoint_provenance=details,outer_identity_and_probability_match=True))
    return oldsource


def prepare(cfg):
    out=Path(cfg['output_root']);out.mkdir(parents=True,exist_ok=True)
    if (out/'scheme_lock.json').exists():check_lock(cfg);print('Already locked; refusing to redraw or resplit.');return
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==cfg
    save_json(out/'config.json',cfg)
    root=Path(cfg['data_root']);d=connect_groups(pd.read_csv(root/'trials.csv'))
    times=pd.to_datetime(d.start_time,utc=True,format='ISO8601').dt.tz_convert('Asia/Shanghai')
    assert (d.date==times.dt.strftime('%Y-%m-%d')).all();d['acquisition_time_beijing']=times.astype(str)
    assert d.trial_uid.is_unique and len(d)==1021
    C=historical_predictions(cfg,d,out)
    A=d[d.date.isin(cfg['source_dates']['A'])].copy();pool=d[d.date.isin(cfg['source_dates']['B'])].copy()
    assert len(A)==252 and len(pool)==267 and (A.date=='2026-10-26').sum()==100
    assert A.groupby('label').size().tolist()==cfg['target_label_counts']
    assert len(A[(A.date=='2026-10-26')&A.session_id.isin([1,2,3])])==55
    B,omitted,quotas=choose_matched(pool,cfg);assert B.groupby('label').size().tolist()==cfg['target_label_counts']
    A=internal_split(A,cfg);B=internal_split(B,cfg);sources={'A':A,'B':B,'C':C}
    pool.to_csv(out/'B_candidate_pool.csv',index=False);omitted.to_csv(out/'B_not_selected.csv',index=False);quotas.to_csv(out/'B_sampling_quotas.csv',index=False)
    for code,source in sources.items():source.to_csv(out/f'source_{code}_manifest.csv',index=False)
    d.to_csv(out/'all_presentations.csv',index=False);scopes=scope_members(d,cfg)
    for scope,part in scopes.items():part.to_csv(out/f'test_{scope}_manifest.csv',index=False)
    checks=[];shared=[];partition_rows=[]
    for code,source in sources.items():
        if code in ['A','B']:
            train=source[source.internal_split=='train'];val=source[source.internal_split=='val']
            for field in ['trial_uid','group_id','video_id','logical_trial_id']:assert not set(train[field])&set(val[field])
            for role,part in [('source_all',source),('internal_train',train),('internal_val',val)]:
                for (date,label),g in part.groupby(['date','label']):partition_rows.append(dict(source=code,partition=role,date=date,label=label,n=len(g),n_groups=g.group_id.nunique()))
        for scope,part in scopes.items():
            if code not in cfg['test_scopes'][scope]['source_models']:continue
            for field in ['trial_uid','group_id','video_id','logical_trial_id']:
                overlap=sorted(set(source[field])&set(part[field]));assert not overlap,(code,scope,field,overlap)
                checks.append(dict(source=code,scope=scope,field=field,overlap=0))
            sessions=sorted(set(source.session_id)&set(part.session_id));dates=sorted(set(source.date)&set(part.date));assert not dates
            if scope=='unseen_session_future':assert not sessions
            for sid in sessions:
                shared.append(dict(source=code,scope=scope,session_id=sid,n_source=int((source.session_id==sid).sum()),n_test=int((part.session_id==sid).sum()),source_dates=';'.join(sorted(source[source.session_id==sid].date.unique())),test_dates=';'.join(sorted(part[part.session_id==sid].date.unique()))))
    pd.DataFrame(partition_rows).to_csv(out/'internal_split_date_label_counts.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'leakage_checks.csv',index=False);pd.DataFrame(shared).to_csv(out/'shared_sessions.csv',index=False)
    # Reuse full cache read-only, audit all raw identities and prefixes anew.
    full=Path(cfg['fulltrial_run']);first=Path(cfg['first10s_cache_run'])
    prep=json.loads((full/'prepared.json').read_text());assert digest(full/'full_eeg_scaled.npy')==prep['cache_sha256']
    assert digest(full/'input_index.csv')==prep['input_index_sha256']
    oldprep=json.loads((first/'prepared.json').read_text());assert digest(first/'eeg_scaled.npy')==oldprep['cache_sha256']['eeg_scaled.npy']
    ix=pd.read_csv(full/'input_index.csv').set_index('trial_uid');cache=np.load(full/'full_eeg_scaled.npy',mmap_mode='r');short=np.load(first/'eeg_scaled.npy',mmap_mode='r')
    manifest=json.loads((root/'manifest.json').read_text());entries={e['trial_uid']:e for e in manifest['files']};channels=json.loads((root/'config.json').read_text())['channel_names'];input_rows=[]
    for row in d.itertuples():
        e=entries[row.trial_uid];path=root/e['path'];assert digest(path)==e['sha256']
        r=ix.loc[row.trial_uid];x=cache[int(r.offset):int(r.offset+r.n_samples)].T
        assert x.shape==(59,row.n_samples) and x.dtype==np.float32 and np.isfinite(x).all()
        with h5py.File(path,'r') as f:
            assert f['data'].dtype==np.float32 and f['data'].shape==x.shape and int(f['label'][()])==row.label
            assert f.attrs['unit']=='uV' and f.attrs['sampling_rate_hz']==200 and f.attrs['car_applied']
            assert f['channel_names'].asstr()[:].tolist()==channels
            np.testing.assert_array_equal(x,f['data'][:]/np.float32(100));bad=int(f['bad_channel_mask'][:].sum())
        np.testing.assert_array_equal(x[:,:2000],short[row.row_index])
        input_rows.append(dict(trial_uid=row.trial_uid,n_samples=row.n_samples,duration_seconds=row.n_samples/200,bad_channel_count=bad,prefix_max_abs_error=0.))
    input_meta=pd.DataFrame(input_rows);input_meta.to_csv(out/'input_audit_per_trial.csv',index=False)
    summaries=[];session_summary=[];bad_dist=[]
    for code,source in sources.items():
        m=source[IDENTITY].merge(input_meta,on='trial_uid',validate='one_to_one')
        for label,p in [('all',m)]+list(m.groupby('label')):
            a=p.duration_seconds.to_numpy();bad=p.bad_channel_count.to_numpy()
            summaries.append(dict(source=code,label=label,n=len(p),n_groups=p.group_id.nunique(),dates=';'.join(sorted(p.date.unique())),sessions=';'.join(map(str,sorted(p.session_id.unique()))),
                duration_min=a.min(),duration_p25=np.quantile(a,.25),duration_median=np.median(a),duration_p75=np.quantile(a,.75),duration_mean=a.mean(),duration_max=a.max(),total_fulltrial_seconds=a.sum(),total_first10s_seconds=10*len(p),
                bad_channels_mean=bad.mean(),bad_channels_median=np.median(bad),bad_channels_max=bad.max(),presentations_any_bad=int((bad>0).sum())))
        for (date,sid),g in m.groupby(['date','session_id']):session_summary.append(dict(source=code,date=date,session_id=sid,n=len(g),n0=int((g.label==0).sum()),n1=int((g.label==1).sum()),n2=int((g.label==2).sum())))
        for bad,n in m.groupby('bad_channel_count').size().items():bad_dist.append(dict(source=code,bad_channel_count=bad,n=int(n)))
    pd.DataFrame(summaries).to_csv(out/'source_duration_quality_summary.csv',index=False);pd.DataFrame(session_summary).to_csv(out/'source_date_session_counts.csv',index=False);pd.DataFrame(bad_dist).to_csv(out/'source_bad_channel_distribution.csv',index=False)
    definitions=dict(class_order=[0,1,2],macro_f1='fixed three-class mean; class F1 zero denominator=0',balanced_accuracy='mean recall of actually present true classes',recalls='per class TP / true count; NA when true count=0',positive_precision='TP2 / predicted2; NA if predicted2=0',
        negative_fp='count(y!=0,p=0)',negative_fpr='negative_fp / count(y!=0)',positive_fp='count(y!=2,p=2)',positive_fpr='positive_fp / count(y!=2)',
        negative_bias_pp='g=100*(predicted0/n - true0/n)',abs_negative_bias_pp='absolute value of each seed g before seed averaging; recompute after bootstrap weighting',
        summary='per-seed pooled presentation metrics then arithmetic mean and sample SD ddof=1; no ensemble; daily pools date not session metrics',na='finite-seed mean; SD requires >=2; paired deltas only common finite seeds; valid_seed_n saved',
        delta='A selected three dates minus B matched three dates; proportion differences x100 to pp; g/abs(g) already pp; count differences remain counts',
        main='393 common future presentations, fulltrial, A-B for Macro-F1/abs(g)/positive recall',bootstrap='2000 paired connected-group draws; same weights for both schemes/all3seeds; fixed model pairs and observed test data; marginal CIs, historical date selection uncorrected')
    save_json(out/'metric_conventions.json',definitions)
    # Lock prior artifact files (not unrelated historic experiments).
    old_hashes={}
    for directory in [Path(cfg['first10s_run']),full]:
        for p in directory.rglob('*'):
            if p.is_file():old_hashes[str(p.resolve())]=digest(p)
    save_json(out/'historical_artifact_hashes.json',old_hashes)
    files=[Path(__file__)]+[Path(__file__).with_name(n) for n in ['common.py','data.py','train.py','models.py','fulltrial.py','first_three_sessions.py']]
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for p in files:shutil.copy2(p,snapshot/p.name)
    save_json(out/'implementation_lock.json',{str(p.resolve()):digest(p) for p in files})
    save_json(out/'input_checks.json',dict(status='passed',n_presentations=len(d),prefix_max_abs_error=0.,full_raw_scaled_exact=True,channels_order=channels,all_finite=True,no_new_preprocessing=True,full_cache_sha256=prep['cache_sha256'],first10s_cache_sha256=oldprep['cache_sha256']['eeg_scaled.npy']))
    locked=[p for p in out.iterdir() if p.is_file() and p.suffix in ['.csv','.json']]
    save_json(out/'scheme_lock.json',dict(status='locked_before_training',created_at=stamp(),configuration=cfg,
        files={p.name:digest(p) for p in locked},new_final_models=12,new_fit_stages=24,historical_date_selection=True,redraw_allowed=False,
        source_counts={s:len(p) for s,p in sources.items()},test_counts={s:dict(n=len(p),groups=p.group_id.nunique(),dates=p.date.nunique()) for s,p in scopes.items()},source_C_old_prediction_reuse_only=True))
    (out/'scheme_lock.sha256').write_text(digest(out/'scheme_lock.json')+'\n')
    print('SCHEMES LOCKED', {s:len(p) for s,p in sources.items()}, {s:len(p) for s,p in scopes.items()},flush=True)
    print(quotas.to_string(index=False),flush=True)


def check_lock(cfg):
    out=Path(cfg['output_root']);lock=json.loads((out/'scheme_lock.json').read_text())
    assert lock['configuration']==cfg and digest(out/'scheme_lock.json')==(out/'scheme_lock.sha256').read_text().strip()
    for name,sha in lock['files'].items():assert digest(out/name)==sha,name
    for p,sha in json.loads((out/'implementation_lock.json').read_text()).items():assert digest(p)==sha,p


class Inputs(FullInputs):
    def __init__(self,cfg,part,input_name):
        full=Path(cfg['fulltrial_run']);ix=pd.read_csv(full/'input_index.csv').set_index('trial_uid');cache=np.load(full/'full_eeg_scaled.npy',mmap_mode='r')
        self.values=[]
        for uid in part.trial_uid:
            r=ix.loc[uid];n=2000 if input_name=='first10s' else int(r.n_samples)
            self.values.append(torch.tensor(np.array(cache[int(r.offset):int(r.offset)+n]),device='cuda:0'))


def task_config(cfg,source,input_name):
    result=dict(cfg);result['output_root']=str(Path(cfg['output_root'])/'fits'/f'{source}_{input_name}')
    result['input']={**cfg['input'],'samples':2000 if input_name=='first10s' else None,'sequence':'first 2000 samples' if input_name=='first10s' else 'all original samples'}
    result['active_source']=source;result['active_input']=input_name
    return result


def train_all(cfg):
    check_lock(cfg);out=Path(cfg['output_root']);assert torch.cuda.is_available();environment(cfg)
    selected=[];allfits=[]
    for code in ['A','B']:
        source=pd.read_csv(out/f'source_{code}_manifest.csv')
        for input_name in cfg['inputs']:
            tc=task_config(cfg,code,input_name);folder=Path(tc['output_root']);folder.mkdir(parents=True,exist_ok=True);save_json(folder/'config.json',tc)
            x=Inputs(cfg,source,input_name);y=torch.tensor(source.label.to_numpy(),dtype=torch.long,device='cuda:0')
            smoke(tc,source,x,y)
            for seed in cfg['seeds']:
                selection=fit_stage(tc,seed,source,x,y,'selection')
                final=fit_stage(tc,seed,source,x,y,'final',selection['selected_epoch'])
                assert final['initial_state_sha256']==selection['initial_state_sha256']
                selected.append(dict(source=code,input=input_name,**selection));allfits.extend([dict(source=code,input=input_name,**v) for v in [selection,final]])
            del x,y;torch.cuda.empty_cache()
    pd.DataFrame(selected).to_csv(out/'selected_epochs.csv',index=False);pd.DataFrame(allfits).to_csv(out/'fit_summary.csv',index=False)
    finals={f'{code}_{inp}_seed{seed}':digest(Path(task_config(cfg,code,inp)['output_root'])/'fits'/f'seed_{seed}'/'final'/'checkpoint.pt') for code in ['A','B'] for inp in cfg['inputs'] for seed in cfg['seeds']}
    assert len(finals)==12
    if not (out/'training_seal.json').exists():save_json(out/'training_seal.json',dict(status='sealed',created_at=stamp(),final_checkpoints=finals,scheme_lock_sha256=digest(out/'scheme_lock.json'),test_inference_started=False))
    else:assert json.loads((out/'training_seal.json').read_text())['final_checkpoints']==finals
    print('ALL 12 FINAL CHECKPOINTS SEALED',flush=True)


def evaluate(cfg):
    check_lock(cfg);out=Path(cfg['output_root']);seal=json.loads((out/'training_seal.json').read_text());assert len(seal['final_checkpoints'])==12
    for code in ['A','B']:
        for inp in cfg['inputs']:
            for seed in cfg['seeds']:
                path=Path(task_config(cfg,code,inp)['output_root'])/'fits'/f'seed_{seed}'/'final'/'checkpoint.pt'
                assert digest(path)==seal['final_checkpoints'][f'{code}_{inp}_seed{seed}']
    if (out/'evaluation_complete.json').exists():return
    save_json(out/'evaluation_started.json',dict(created_at=stamp(),training_seal_sha256=digest(out/'training_seal.json')))
    rows=[];replays=[]
    for code in ['A','B']:
        scope='other_dates' if code=='A' else 'common_future';part=pd.read_csv(out/f'test_{scope}_manifest.csv');indices=np.arange(len(part))
        for inp in cfg['inputs']:
            tc=task_config(cfg,code,inp);x=Inputs(cfg,part,inp)
            for seed in cfg['seeds']:
                set_seed(seed,cfg['train']['torch_threads']);model=FullTrialGRU(tc).cuda().eval()
                path=Path(tc['output_root'])/'fits'/f'seed_{seed}'/'final'/'checkpoint.pt';cp=torch.load(path,map_location='cuda:0',weights_only=False);model.load_state_dict(cp['model']);before=state_hash(model)
                probability=predict(model,x,indices,cfg['train']['batch_size'])
                restored=FullTrialGRU(tc).cuda().eval();restored.load_state_dict(torch.load(path,map_location='cuda:0',weights_only=False)['model'])
                again=predict(restored,x,indices[::-1],17)[::-1];error=float(np.max(np.abs(again-probability)));assert error<=cfg['numerical_checks']['probability_atol']
                assert state_hash(model)==before
                q=part[IDENTITY].rename(columns={'label':'true_label'}).copy();q['source']=code;q['input']=inp;q['seed']=seed;q['model']='gru';q['stage']='final';q['predicted_label']=probability.argmax(1)
                for c in range(3):q[f'prob_{c}']=probability[:,c]
                verify_predictions(q,part,seeds=[seed]);rows.append(q);replays.append(dict(source=code,input=inp,seed=seed,n=len(q),max_probability_abs_difference=error))
            del x;torch.cuda.empty_cache()
    C=pd.read_csv(out/'historical_C_all_test_predictions.csv');future=pd.read_csv(out/'test_common_future_manifest.csv');C=C[C.trial_uid.isin(future.trial_uid)]
    for _,p in C.groupby('input'):verify_predictions(p,future)
    rows.append(C);pred=pd.concat(rows,ignore_index=True);assert not pred.duplicated(['source','input','seed','trial_uid']).any()
    assert len(pred)==9330;pred.to_csv(out/'predictions.csv',index=False)
    save_json(out/'checkpoint_replay.json',dict(status='passed',new_models=replays))
    save_json(out/'evaluation_complete.json',dict(status='complete',created_at=stamp(),prediction_rows=len(pred),predictions_sha256=digest(out/'predictions.csv'),all_12_models_sealed_before_new_test=True))
    print('TEST PREDICTIONS COMPLETE',len(pred),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','train','evaluate','analyze','audit','run']);parser.add_argument('--config',default=DEFAULT_CONFIG)
    args=parser.parse_args();cfg=load_config(args.config);out=Path(cfg['output_root']);out.mkdir(parents=True,exist_ok=True)
    if args.command=='prepare':prepare(cfg);return
    if args.command in ['analyze','audit']:
        from .selected_dates_report import analyze,audit
        (analyze if args.command=='analyze' else audit)(cfg);return
    with (out/'controller.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command in ['train','run']:train_all(cfg)
        if args.command in ['evaluate','run']:evaluate(cfg)
        if args.command=='run':
            from .selected_dates_report import analyze
            analyze(cfg)

if __name__=='__main__':main()
