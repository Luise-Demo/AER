"""Paired first-three-session GRU experiment; historical artifacts are read-only.

Dense unidirectional recurrence is equivalent to packed recurrence on the valid
prefix. Masked pooling excludes padded states and their gradients. No hidden
state is passed between calls; no truncation or length-dependent sampling.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import random
import shutil
import time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from .common import digest, save_json, stamp, load_config
from .data import connect_groups, check_split
from .models import GRU
from .train import set_seed, atomic_torch, scores, environment
from .first_three_sessions import state_hash, check_lock as old_check_lock

DEFAULT_CONFIG = 'configs/emotion_video_baselines/gru_first3_sessions_fulltrial.json'


class FullTrialGRU(GRU):
    def forward(self, x, lengths):
        assert x.ndim == 3 and len(lengths) == len(x)
        assert bool(((lengths > 0) & (lengths <= x.shape[2])).all())
        hidden, _ = self.gru(x.transpose(1, 2).contiguous())
        valid = torch.arange(hidden.shape[1], device=x.device)[None, :] < lengths[:, None]
        pooled = (hidden * valid[:, :, None]).sum(1) / lengths[:, None]
        return self.classifier(pooled)


class FullInputs:
    """Only requested partition is transferred to GPU, preserving row order."""
    def __init__(self, cfg, part):
        out = Path(cfg['output_root'])
        ix = pd.read_csv(out/'input_index.csv').set_index('trial_uid')
        cache = np.load(out/'full_eeg_scaled.npy', mmap_mode='r')
        self.values = []
        for uid in part.trial_uid:
            r = ix.loc[uid]
            self.values.append(torch.tensor(np.array(cache[int(r.offset):int(r.offset+r.n_samples)]), device='cuda:0'))

    def batch(self, indices, extra=0, padding_value=0.):
        values = [self.values[int(i)] for i in indices]
        lengths = torch.tensor([len(x) for x in values], device=values[0].device)
        padded = torch.nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=padding_value)
        if extra:
            padded = torch.nn.functional.pad(padded, (0, 0, 0, extra), value=padding_value)
        return padded.transpose(1, 2), lengths


def verify_predictions(pred, test):
    assert len(pred) == 3 * len(test)
    assert not pred.duplicated(['trial_uid', 'seed']).any()
    assert set(pred.seed) == {0, 1, 2}
    for seed, p in pred.groupby('seed'):
        assert len(p) == 858
        q = p.merge(test, on='trial_uid', how='outer', validate='one_to_one', indicator=True, suffixes=('', '_manifest'))
        assert (q._merge == 'both').all()
        for key in ['group_id', 'video_id', 'session_id', 'date']:
            assert (q[key] == q[key+'_manifest']).all(), key
        assert (q.true_label == q.label).all()
        prob = p[[f'prob_{c}' for c in range(3)]].to_numpy()
        assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
        np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(prob.argmax(1), p.predicted_label)


def audit_baseline(cfg, out):
    base = Path(cfg['first10s_run'])
    old = json.loads((base/'config.json').read_text())
    old_check_lock(old)
    for key in ['train', 'models', 'seeds', 'class_order']:
        assert cfg[key] == old[key], key
    for key in ['channels', 'sampling_rate', 'amplitude_divisor']:
        assert cfg['input'][key] == old['input'][key]
    assert cfg['seeds'] == [0, 1, 2]
    # Byte copy, never regenerate a split or mutate the historical manifest.
    shutil.copyfile(base/'split_manifest.csv', out/'split_manifest.csv')
    for name in ['session_time_order.csv', 'excluded_presentations.csv', 'split_summary.csv']:
        shutil.copyfile(base/name, out/name)
    d = pd.read_csv(out/'split_manifest.csv')
    source = d[d.split == 'source']; test = d[d.split == 'test']
    assert len(source) == 163 and len(test) == 858
    assert (source.internal_split == 'train').sum() == 130 and (source.internal_split == 'val').sum() == 33
    assert test.group_id.nunique() == 855 and test.date.nunique() == 12 and (test.label == 2).sum() == 287
    assert set(source.session_id) == {1, 2, 3} and set(test.session_id) == set(range(4, 20))
    times = pd.to_datetime(d.start_time, utc=True, format='ISO8601').dt.tz_convert('Asia/Shanghai')
    assert (times.dt.strftime('%Y-%m-%d') == d.date).all()
    order = d.assign(t=times).groupby('session_id').t.min().sort_values().index.tolist()
    assert order == list(range(1, 20))
    regrouped = connect_groups(pd.read_csv(Path(cfg['data_root'])/'trials.csv')).set_index('trial_uid')
    for row in d.itertuples():
        assert row.group_id == regrouped.loc[row.trial_uid, 'group_id']
        assert row.row_index == regrouped.loc[row.trial_uid, 'row_index']
    check = d.copy(); check['split'] = np.where(check.split == 'test', 'test', check.internal_split)
    leakage = check_split(check, 'FIRST3_FULLTRIAL')
    save_json(out/'leakage_checks.json', dict(**leakage, byte_identical_split=True,
        shared_source_test_dates=sorted(set(source.date)&set(test.date)), strict_date_disjoint=False,
        exclusions=len(pd.read_csv(base/'excluded_presentations.csv'))))
    seal = json.loads((base/'training_seal.json').read_text())
    assert digest(base/'split_manifest.csv') == seal['split_sha256']
    assert digest(base/'config.json') == seal['configuration_sha256']
    complete = json.loads((base/'evaluation_complete.json').read_text())
    assert digest(base/'predictions.csv') == complete['predictions_sha256']
    pred = pd.read_csv(base/'predictions.csv')
    pred = pred[(pred.model == 'gru') & pred.seed.isin(cfg['seeds'])].copy()
    verify_predictions(pred, test)
    audit_rows = []
    for seed in cfg['seeds']:
        path = base/'fits'/f'seed_{seed}'/'final'/'checkpoint.pt'
        assert digest(path) == seal['final_checkpoints'][str(seed)]
        cp = torch.load(path, map_location='cpu', weights_only=False)
        assert cp['stage'] == 'final' and cp['seed'] == seed and cp['config'] == old
        assert set(cp['source_trial_uids']) == set(source.trial_uid)
        history = pd.read_csv(base/'fits'/f'seed_{seed}'/'selection'/'history.csv', float_precision='round_trip')
        selected = int(history.loc[history.val_macro_f1.idxmax(), 'epoch'])
        assert selected == cp['epoch'] == seal['selected_epochs'][str(seed)]
        final_history = pd.read_csv(base/'fits'/f'seed_{seed}'/'final'/'history.csv')
        assert len(final_history) == selected
        p = pred[pred.seed == seed]; y = p.true_label.to_numpy(); yp = p.predicted_label.to_numpy()
        s = scores(y, yp)
        np.testing.assert_allclose([s['accuracy'], s['balanced_accuracy'], s['macro_f1']],
            [accuracy_score(y, yp), balanced_accuracy_score(y, yp), f1_score(y, yp, labels=[0,1,2], average='macro', zero_division=0)], atol=1e-15, rtol=0)
        audit_rows.append(dict(seed=seed, selected_epoch=selected, **s, positive_recall=s['recall_2']))
    a = pd.DataFrame(audit_rows)
    for key, displayed in [('accuracy',37.84), ('macro_f1',33.57), ('positive_recall',16.38)]:
        assert abs(a[key].mean()*100-displayed) <= .005, (key, a[key].mean())
    a.to_csv(out/'first10s_recomputed_seed_metrics.csv', index=False)
    pred.to_csv(out/'first10s_test_predictions.csv', index=False)
    # Protect all historical experiment files, including logs and checkpoints.
    hashes = {str(p.resolve()): digest(p) for p in sorted(base.rglob('*')) if p.is_file()}
    hashes[str(Path('configs/emotion_video_baselines/gru_first3_sessions.json').resolve())] = digest('configs/emotion_video_baselines/gru_first3_sessions.json')
    save_json(out/'baseline_artifact_hashes.json', hashes)
    save_json(out/'baseline_audit.json', dict(status='passed', created_at=stamp(), baseline_path=base.resolve(),
        split_sha256=digest(out/'split_manifest.csv'), copied_split_sha256=digest(base/'split_manifest.csv'),
        n_source=163, n_internal_train=130, n_internal_val=33, n_test=858, n_groups=855, n_dates=12, n_positive=287,
        baseline_mean={k:a[k].mean() for k in ['accuracy','balanced_accuracy','macro_f1','positive_recall']},
        selected_epochs=a.selected_epoch.tolist(), filter='model=gru, seeds 0/1/2; final checkpoint provenance and exact test coverage verified',
        source_test_same_date='2026-10-26', old_metric_definitions=json.loads((base/'metric_conventions.json').read_text())))
    print('BASELINE AUDIT PASSED', a[['seed','accuracy','macro_f1','positive_recall']].to_dict('records'), flush=True)
    return d


def prepare(cfg):
    out = Path(cfg['output_root']); out.mkdir(parents=True, exist_ok=True)
    if (out/'prepared.json').exists():
        check_lock(cfg); print('Already prepared; immutable split and code verified.'); return
    if (out/'config.json').exists(): assert json.loads((out/'config.json').read_text()) == cfg
    save_json(out/'config.json', cfg)
    d = audit_baseline(cfg, out)
    root = Path(cfg['data_root']); old = json.loads((Path(cfg['first10s_run'])/'config.json').read_text())
    cache_root = Path(old['base_run'])
    old_prepared = json.loads((cache_root/'prepared.json').read_text())
    assert digest(cache_root/'eeg_scaled.npy') == old_prepared['cache_sha256']['eeg_scaled.npy']
    old_cache = np.load(cache_root/'eeg_scaled.npy', mmap_mode='r')
    manifest = json.loads((root/'manifest.json').read_text()); entries = {e['trial_uid']:e for e in manifest['files']}
    data_cfg = json.loads((root/'config.json').read_text())
    total = int(d.n_samples.sum()); target = out/'full_eeg_scaled.npy'
    full = np.lib.format.open_memmap(target, mode='w+', dtype='float32', shape=(total,59))
    offset=0; rows=[]
    for row in d.itertuples():
        entry=entries[row.trial_uid]; path=root/entry['path']
        assert digest(path)==entry['sha256'] and path.stat().st_size==entry['size']
        with h5py.File(path,'r') as f:
            x=f['data'][:]
            assert x.shape==(59,row.n_samples) and x.dtype==np.float32 and np.isfinite(x).all()
            assert entry['n_samples']==row.n_samples and int(f['label'][()])==row.label
            assert f.attrs['sampling_rate_hz']==200 and f.attrs['unit']=='uV' and f.attrs['car_applied']
            assert f['channel_names'].asstr()[:].tolist()==data_cfg['channel_names']==entry['metadata']['channel_names']
            scaled=x/np.float32(100)
            error=float(np.max(np.abs(scaled[:,:2000]-old_cache[row.row_index])))
            assert error==0, (row.trial_uid,error)
            assert abs(row.duration_seconds-row.n_samples/200)<1e-10
            full[offset:offset+row.n_samples]=scaled.T
            rows.append(dict(trial_uid=row.trial_uid,row_index=row.row_index,offset=offset,n_samples=row.n_samples,
                duration_seconds=row.n_samples/200,bad_channel_count=int(f['bad_channel_mask'][:].sum()),prefix_max_abs_error=error,
                raw_sha256=entry['sha256'],shape_dtype_finite_channels_verified=True))
            offset+=row.n_samples
    full.flush(); del full
    pd.DataFrame(rows).to_csv(out/'input_index.csv',index=False)
    stats=[]
    for role,part in [('internal_train',d[d.internal_split=='train']),('internal_val',d[d.internal_split=='val']),('source_all',d[d.split=='source']),('test',d[d.split=='test'])]:
        for label,p in [('all',part)]+list(part.groupby('label')):
            a=p.n_samples.to_numpy()/200
            stats.append(dict(partition=role,label=label,n=len(a),min_seconds=a.min(),p25_seconds=np.quantile(a,.25),
                median_seconds=np.median(a),p75_seconds=np.quantile(a,.75),mean_seconds=a.mean(),max_seconds=a.max(),total_seconds=a.sum()))
    pd.DataFrame(stats).to_csv(out/'duration_statistics.csv',index=False)
    files=[Path(__file__)]+[Path(__file__).with_name(n) for n in ['common.py','data.py','models.py','train.py','first_three_sessions.py']]
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for p in files:shutil.copy2(p,snapshot/p.name)
    save_json(out/'implementation_lock.json',{str(p.resolve()):digest(p) for p in files})
    save_json(out/'prepared.json',dict(status='passed',created_at=stamp(),split_sha256=digest(out/'split_manifest.csv'),
        cache_sha256=digest(target),input_index_sha256=digest(out/'input_index.csv'),raw_files_verified=len(d),
        all_full_inputs_verified=True,all_first2000_exact_equal=True,max_prefix_abs_difference=0.,total_samples=total,
        duration_partitions_overlap='internal_train + internal_val = source_all; do not sum all four partitions',
        source_document_hashes={n:digest(root/n) for n in ['README.md','config.json','manifest.json','trials.csv','validation.json','provenance/prepare_emotion_video_no_windows.py','provenance/prepare_emotion_video_average_keep_channels.py']}))
    print('INPUT AUDIT PASSED: all 1021 full trials, all prefixes byte-exact after scaling.',flush=True)


def check_lock(cfg):
    out=Path(cfg['output_root'])
    assert cfg==json.loads((out/'config.json').read_text())
    for p,sha in json.loads((out/'implementation_lock.json').read_text()).items():assert digest(p)==sha,p
    prep=json.loads((out/'prepared.json').read_text())
    assert digest(out/'split_manifest.csv')==prep['split_sha256']
    assert digest(out/'input_index.csv')==prep['input_index_sha256']


@torch.no_grad()
def predict(model,inputs,indices,batch=32):
    model.eval()
    return np.concatenate([model(*inputs.batch(indices[k:k+batch])).softmax(1).cpu().numpy() for k in range(0,len(indices),batch)])


def smoke(cfg,source,inputs,y):
    out=Path(cfg['output_root'])
    if (out/'smoke.json').exists():return
    tol=cfg['numerical_checks']['probability_atol']; set_seed(707,cfg['train']['torch_threads'])
    model=FullTrialGRU(cfg).cuda().eval()
    eligible=np.flatnonzero(source.internal_split.to_numpy()=='train')
    ordered=sorted(eligible,key=lambda i:len(inputs.values[i])); short,long=ordered[0],ordered[-1]
    errors={}
    with torch.no_grad():
        single=predict(model,inputs,[short]); together=predict(model,inputs,[short,long])
        errors['single_vs_longer_batch']=float(np.max(np.abs(single-together[:1])))
        padded=model(*inputs.batch([short,long],extra=137,padding_value=3.25)).softmax(1).cpu().numpy()
        errors['changed_padding_length_and_value']=float(np.max(np.abs(together-padded)))
        reverse=predict(model,inputs,[long,short])[::-1]
        errors['batch_order']=float(np.max(np.abs(together-reverse)))
        predict(model,inputs,[long]);again=predict(model,inputs,[short])
        errors['state_reset']=float(np.max(np.abs(single-again)))
        # Direct same-weight compatibility check with historical first10s forward.
        reference=GRU(cfg).cuda().eval();reference.load_state_dict(model.state_dict())
        prefix=torch.stack([inputs.values[i][:2000] for i in [short,long]]).transpose(1,2)
        lengths=torch.full((2,),2000,device='cuda:0')
        errors['same_weights_first10s_forward']=float((model(prefix,lengths).softmax(1)-reference(prefix).softmax(1)).abs().max().cpu())
    assert max(errors.values())<=tol,errors
    # Verify padding has exactly zero input gradient; all valid times remain in graph.
    model.train()  # cuDNN RNN backward requires training mode even without dropout.
    x,lengths=inputs.batch([short,long],extra=37);x=x.detach().requires_grad_(True)
    torch.nn.functional.cross_entropy(model(x,lengths),y[[short,long]]).backward()
    valid=torch.arange(x.shape[2],device=x.device)[None,:]<lengths[:,None]
    assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad.transpose(1,2)[~valid])==0
    valid_first_gradient=float(x.grad[:,:,0].abs().sum().cpu());assert valid_first_gradient>0
    set_seed(707,cfg['train']['torch_threads']);model=FullTrialGRU(cfg).cuda();opt=torch.optim.Adam(model.parameters(),lr=.001)
    ix=source.assign(local=np.arange(len(source))).query("internal_split=='train'").groupby('label').head(4).local.to_numpy()
    losses=[]
    for _ in range(50):
        model.train();opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(model(*inputs.batch(ix)),y[ix]);assert torch.isfinite(loss)
        loss.backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
    assert np.mean(losses[-5:])<np.mean(losses[:5])
    save_json(out/'smoke.json',dict(status='passed',created_at=stamp(),development_only=True,probability_atol=tol,rtol=0,
        max_errors=errors,padding_input_gradient_exact_zero=True,first_valid_sample_gradient_abs_sum=valid_first_gradient,
        input_checks_trial_uids=source.iloc[[short,long]].trial_uid.tolist(),overfit_trial_uids=source.iloc[ix].trial_uid.tolist(),
        loss_curve=losses,first5_loss=np.mean(losses[:5]),last5_loss=np.mean(losses[-5:]),parameters=sum(p.numel() for p in model.parameters())))
    print('SMOKE PASSED',errors,'loss',np.mean(losses[:5]),'->',np.mean(losses[-5:]),flush=True)


def fit_stage(cfg,seed,source,inputs,y,stage,epochs=None):
    out=Path(cfg['output_root']);folder=out/'fits'/f'seed_{seed}'/stage;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return json.loads((folder/'complete.json').read_text())
    set_seed(seed,cfg['train']['torch_threads']);model=FullTrialGRU(cfg).cuda();initial_hash=state_hash(model)
    old_init=json.loads((Path(cfg['first10s_run'])/'fits'/f'seed_{seed}'/'selection'/'complete.json').read_text())['initial_state_sha256']
    assert initial_hash==old_init,'Architecture/default initialization changed relative to baseline'
    opt=torch.optim.Adam(model.parameters(),lr=cfg['train']['learning_rate'],weight_decay=cfg['train']['weight_decay'])
    selection=stage=='selection';batch=cfg['train']['batch_size']
    ti=np.flatnonzero(source.internal_split.to_numpy()=='train') if selection else np.arange(len(source))
    vi=np.flatnonzero(source.internal_split.to_numpy()=='val') if selection else np.array([],dtype=int)
    limit=cfg['train']['max_epochs'] if selection else int(epochs)
    best=-1.;best_epoch=0;bad=0;history=[];first=1;elapsed_before=0.;start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    if (folder/'last.pt').exists():
        s=torch.load(folder/'last.pt',map_location='cuda:0',weights_only=False)
        assert s['config']==cfg and s['stage']==stage and s['seed']==seed and s['epoch_limit']==limit
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);best=s['best'];best_epoch=s['best_epoch'];bad=s['bad_epochs'];history=s['history'];first=s['epoch']+1;elapsed_before=s['fit_seconds']
        random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng']);torch.set_rng_state(s['torch_rng'].cpu());torch.cuda.set_rng_state(s['cuda_rng'].cpu())
    for epoch in range(first,limit+1):
        if selection and bad>=cfg['train']['patience']:break
        model.train();total=0.;order=np.random.permutation(ti);epoch_start=time.perf_counter()
        for k in range(0,len(order),batch):
            ix=order[k:k+batch];opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(*inputs.batch(ix)),y[ix],reduction='mean');assert torch.isfinite(loss)
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['train']['gradient_clip_norm']);assert torch.isfinite(norm)
            opt.step();total+=float(loss.detach())*len(ix)
        row=dict(epoch=epoch,train_loss=total/len(ti))
        if selection:
            p=predict(model,inputs,vi,batch);truth=y[vi].cpu().numpy();vf=scores(truth,p.argmax(1))['macro_f1']
            row.update(val_macro_f1=vf,val_loss=float(-np.log(p[np.arange(len(vi)),truth].clip(1e-12)).mean()))
            if vf>best:
                best=vf;best_epoch=epoch;bad=0
                atomic_torch(folder/'best.pt',dict(model=model.state_dict(),config=cfg,seed=seed,stage=stage,epoch=epoch,val_macro_f1=vf,n_train=len(ti),n_val=len(vi),initial_state_sha256=initial_hash))
            else:bad+=1
        torch.cuda.synchronize();row['epoch_seconds']=time.perf_counter()-epoch_start;history.append(row);elapsed=elapsed_before+time.perf_counter()-start
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),config=cfg,seed=seed,stage=stage,epoch=epoch,epoch_limit=limit,
            best=best,best_epoch=best_epoch,bad_epochs=bad,history=history,fit_seconds=elapsed,initial_state_sha256=initial_hash,
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        atomic_torch(folder/'last.pt',state);pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        if epoch==1 or epoch%10==0:print(f'{stamp()} {stage} seed={seed} epoch={epoch} loss={row["train_loss"]:.5f} val_f1={row.get("val_macro_f1","unused")}',flush=True)
    if not selection:
        assert len(history)==limit
        atomic_torch(folder/'checkpoint.pt',dict(model=model.state_dict(),config=cfg,seed=seed,stage=stage,epoch=limit,selected_epoch=limit,n_train=len(ti),
            source_trial_uids=source.trial_uid.tolist(),parameters=sum(p.numel() for p in model.parameters()),initial_state_sha256=initial_hash,
            selection_checkpoint_sha256=digest(out/'fits'/f'seed_{seed}'/'selection'/'best.pt')))
    cp=folder/('best.pt' if selection else 'checkpoint.pt')
    info=dict(status='complete',stage=stage,seed=seed,selected_epoch=best_epoch if selection else limit,epochs_executed=len(history),
        best_val_macro_f1=best if selection else None,n_train=len(ti),n_val=len(vi),parameters=sum(p.numel() for p in model.parameters()),
        initial_state_sha256=initial_hash,checkpoint_sha256=digest(cp),fit_seconds=elapsed_before+time.perf_counter()-start,
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),finished_at=stamp())
    save_json(folder/'complete.json',info);print(f'{stamp()} COMPLETE {stage} seed={seed} chosen_epoch={info["selected_epoch"]}',flush=True)
    return info


def train_all(cfg):
    check_lock(cfg);out=Path(cfg['output_root']);assert torch.cuda.is_available();environment(cfg)
    assert digest(out/'full_eeg_scaled.npy')==json.loads((out/'prepared.json').read_text())['cache_sha256']
    d=pd.read_csv(out/'split_manifest.csv');source=d[d.split=='source'].reset_index(drop=True)
    inputs=FullInputs(cfg,source);y=torch.tensor(source.label.to_numpy(),dtype=torch.long,device='cuda:0')
    smoke(cfg,source,inputs,y);selected=[]
    for seed in cfg['seeds']:selected.append(fit_stage(cfg,seed,source,inputs,y,'selection'))
    pd.DataFrame(selected).to_csv(out/'selected_epochs.csv',index=False)
    for s in selected:
        final=fit_stage(cfg,s['seed'],source,inputs,y,'final',s['selected_epoch'])
        assert s['initial_state_sha256']==final['initial_state_sha256']
    finals={str(s):digest(out/'fits'/f'seed_{s}'/'final'/'checkpoint.pt') for s in cfg['seeds']}
    if not (out/'training_seal.json').exists():
        save_json(out/'training_seal.json',dict(status='sealed',created_at=stamp(),final_checkpoints=finals,
            selected_epochs={str(s['seed']):s['selected_epoch'] for s in selected},configuration_sha256=digest(out/'config.json'),split_sha256=digest(out/'split_manifest.csv'),test_inference_started=False))
    else:assert json.loads((out/'training_seal.json').read_text())['final_checkpoints']==finals


def evaluate(cfg):
    check_lock(cfg);out=Path(cfg['output_root']);seal=json.loads((out/'training_seal.json').read_text())
    for s in cfg['seeds']:assert digest(out/'fits'/f'seed_{s}'/'final'/'checkpoint.pt')==seal['final_checkpoints'][str(s)]
    if (out/'evaluation_complete.json').exists():return
    save_json(out/'evaluation_started.json',dict(started_at=stamp(),training_seal_sha256=digest(out/'training_seal.json')))
    d=pd.read_csv(out/'split_manifest.csv');test=d[d.split=='test'].reset_index(drop=True);inputs=FullInputs(cfg,test)
    rows=[];replay=[];indices=np.arange(len(test))
    for s in cfg['seeds']:
        set_seed(s,cfg['train']['torch_threads']);model=FullTrialGRU(cfg).cuda().eval();path=out/'fits'/f'seed_{s}'/'final'/'checkpoint.pt'
        cp=torch.load(path,map_location='cuda:0',weights_only=False);model.load_state_dict(cp['model']);before=state_hash(model)
        p=predict(model,inputs,indices,cfg['train']['batch_size'])
        restored=FullTrialGRU(cfg).cuda().eval();restored.load_state_dict(torch.load(path,map_location='cuda:0',weights_only=False)['model'])
        reverse=predict(restored,inputs,indices[::-1],17)[::-1]
        err=float(np.max(np.abs(reverse-p)));assert err<=cfg['numerical_checks']['probability_atol'];assert state_hash(model)==before
        q=test[['trial_uid','group_id','logical_trial_id','video_id','session_id','date','acquisition_time_beijing','label']].rename(columns={'label':'true_label'}).copy()
        q['seed']=s;q['model']='gru';q['condition']='fulltrial';q['stage']='final';q['split']='test';q['predicted_label']=p.argmax(1)
        for c in range(3):q[f'prob_{c}']=p[:,c]
        rows.append(q);replay.append(dict(seed=s,max_probability_abs_difference=err,reverse_order_batch17=True,checkpoint_sha256=digest(path)))
    pred=pd.concat(rows,ignore_index=True);verify_predictions(pred,test);pred.to_csv(out/'predictions.csv',index=False)
    save_json(out/'checkpoint_replay.json',dict(status='passed',fits=replay))
    save_json(out/'evaluation_complete.json',dict(status='complete',finished_at=stamp(),prediction_rows=len(pred),n_test=len(test),predictions_sha256=digest(out/'predictions.csv'),all_models_sealed_before_test=True))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','train','evaluate','analyze','audit','run']);p.add_argument('--config',default=DEFAULT_CONFIG)
    args=p.parse_args();cfg=load_config(args.config);out=Path(cfg['output_root']);out.mkdir(parents=True,exist_ok=True)
    if args.command=='prepare':prepare(cfg);return
    if args.command in ['analyze','audit']:
        from .fulltrial_report import analyze,audit
        (analyze if args.command=='analyze' else audit)(cfg);return
    with (out/'controller.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command in ['train','run']:train_all(cfg)
        if args.command in ['evaluate','run']:evaluate(cfg)
        if args.command=='run':
            from .fulltrial_report import analyze
            analyze(cfg)

if __name__=='__main__':main()
