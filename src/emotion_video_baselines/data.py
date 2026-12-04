from __future__ import annotations
import hashlib
import json
from pathlib import Path
from itertools import combinations
import h5py
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.integrate import trapezoid
from sklearn.model_selection import train_test_split
from .common import digest, save_json, stamp


def connect_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Union video identity and session-local logical identity, transitively."""
    d = df.reset_index(drop=True).copy()
    assert d.trial_uid.is_unique and d.video_id.notna().all()
    parent = np.arange(len(d))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for keys in [['video_id'], ['session_id', 'trial_id']]:
        for indices in d.groupby(keys, sort=True).indices.values():
            for i in indices[1:]: parent[root(i)] = root(indices[0])
    buckets = {}
    for i in range(len(d)): buckets.setdefault(root(i), []).append(i)
    d['group_id'] = ''
    for rows in buckets.values():
        uid = '|'.join(sorted(d.loc[rows, 'trial_uid']))
        d.loc[rows, 'group_id'] = 'g_' + hashlib.sha256(uid.encode()).hexdigest()[:16]
    if (d.groupby('group_id').label.nunique() != 1).any():
        raise ValueError('Conflicting labels within connected stimulus/logical group')
    d['logical_trial_id'] = d.session_id.astype(str) + ':' + d.trial_id.astype(str)
    d['row_index'] = np.arange(len(d))
    return d


def group_holdout(d: pd.DataFrame, fraction: float, seed: int) -> tuple[set, set]:
    groups = d.groupby('group_id', sort=True).label.first()
    a, b = train_test_split(groups.index, test_size=fraction, stratify=groups.values, random_state=seed)
    return set(a), set(b)


def purge(d: pd.DataFrame, ranks: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = d.copy()
    rank = d.split.map(ranks)
    highest = rank.groupby(d.group_id).transform('max')
    dropped = d.loc[rank < highest].copy()
    dropped['reason'] = 'connected_group_in_higher_priority_partition; earlier/lower-priority presentation removed'
    return d.loc[rank == highest].copy(), dropped


def check_split(d: pd.DataFrame, protocol: str) -> dict:
    assert d.trial_uid.is_unique, 'Presentation duplicated inside fold'
    rows = []
    for a, b in combinations(sorted(d.split.unique()), 2):
        da, db = d[d.split == a], d[d.split == b]
        for field in ['trial_uid', 'group_id', 'video_id', 'logical_trial_id']:
            overlap = set(da[field]) & set(db[field])
            if overlap: raise ValueError(f'LEAKAGE: {protocol} {a}/{b} {field}: {overlap}')
        if protocol == 'C' and set(da.session_id) & set(db.session_id):
            raise ValueError('Session overlap in protocol C')
        if protocol == 'B' and not {a, b} <= {'train', 'source_reference'}:
            if set(da.date) & set(db.date): raise ValueError('Date overlap in protocol B')
        rows.append(dict(a=a,b=b,overlap=0))
    assert {'train', 'val'} <= set(d.split)
    for role, part in d.groupby('split'):
        if set(part.label) != {0,1,2}: raise ValueError(f'Missing class in {protocol}/{role}')
    return dict(status='passed', pairs=rows)


def make_splits(d: pd.DataFrame, cfg: dict, out: Path) -> pd.DataFrame:
    chunks, exclusions, checks = [], [], []
    a = d.copy(); train, rest = group_holdout(a, .30, cfg['split_seed'])
    val, test = group_holdout(a[a.group_id.isin(rest)], .50, cfg['split_seed'] + 1)
    a['split'] = np.where(a.group_id.isin(train), 'train', np.where(a.group_id.isin(val), 'val','test'))
    a['protocol']='A'; a['fold']='mixed'; chunks.append(a)
    dates = sorted(d.date.unique()); assert len(dates) == 14
    b = d.copy()
    b['split'] = np.where(b.date.isin(dates[:8]), 'source', np.where(b.date.isin(dates[8:11]), 'val','future'))
    b['protocol']='B'; b['fold']='future'; b, drop = purge(b, {'source':0,'val':1,'future':2}); exclusions.append(drop)
    train, ref = group_holdout(b[b.split == 'source'], .20, cfg['split_seed'] + 2)
    b.loc[b.split == 'source', 'split'] = b.loc[b.split == 'source', 'group_id'].map(lambda g:'train' if g in train else 'source_reference')
    chunks.append(b)
    sessions = sorted(d.session_id.unique())
    for pos, sid in enumerate(sessions):
        validation = [sessions[(pos+j)%len(sessions)] for j in (1,2,3)]
        c = d.copy(); c['protocol']='C'; c['fold']=f'session_{sid:02d}'
        c['split'] = np.where(c.session_id == sid,'test',np.where(c.session_id.isin(validation),'val','train'))
        c, drop = purge(c, {'train':0,'val':1,'test':2}); exclusions.append(drop); chunks.append(c)
    for x in chunks:
        checks.append(dict(protocol=x.protocol.iloc[0],fold=x.fold.iloc[0],**check_split(x,x.protocol.iloc[0])))
    result = pd.concat(chunks,ignore_index=True)
    result.to_csv(out/'split_manifest.csv',index=False)
    pd.concat(exclusions,ignore_index=True).to_csv(out/'excluded_presentations.csv',index=False)
    save_json(out/'leakage_checks.json',checks)
    summary = []
    for (p,f,s), x in result.groupby(['protocol','fold','split'],sort=False):
        summary.append(dict(protocol=p,fold=f,split=s,n=len(x),n_groups=x.group_id.nunique(),
                            n0=int((x.label==0).sum()),n1=int((x.label==1).sum()),n2=int((x.label==2).sum()),
                            dates=';'.join(sorted(x.date.unique())),sessions=';'.join(map(str,sorted(x.session_id.unique())))))
    pd.DataFrame(summary).to_csv(out/'split_summary.csv',index=False)
    return result


def band_features(x: np.ndarray, cfg: dict) -> tuple[np.ndarray,np.ndarray]:
    w = cfg['welch']
    f, psd = welch(x, fs=cfg['input']['sampling_rate'], axis=-1, return_onesided=True,
                   **{k:w[k] for k in ['window','nperseg','noverlap','nfft','detrend','scaling','average']})
    powers = np.stack([trapezoid(psd[..., (f>=lo)&(f<=hi)], f[(f>=lo)&(f<=hi)], axis=-1)
                       for lo,hi in w['bands']], axis=-1)
    return np.log(powers + w['epsilon']).reshape(-1), powers


def prepare(cfg: dict) -> None:
    out=Path(cfg['output_root']); out.mkdir(parents=True,exist_ok=True)
    root=Path(cfg['data_root']); d=connect_groups(pd.read_csv(root/'trials.csv'))
    manifest=json.loads((root/'manifest.json').read_text()); contract=json.loads((root/'config.json').read_text())
    assert len(d)==1021 and d.logical_trial_id.nunique()==1018
    assert len(set(d.session_id))==19 and d.trial_qc_pass.all()
    assert (d.n_samples>=2000).all() and (d.n_channels==59).all()
    observed_dates=pd.to_datetime(d.start_time,utc=True,format='ISO8601').dt.tz_convert('Asia/Shanghai').dt.strftime('%Y-%m-%d')
    assert (observed_dates==d.date).all(), 'Use acquisition timestamps, not filenames'
    assert contract['sampling_rate_hz']==200 and contract['car_applied'] and contract['unit']=='uV'
    frozen=out/'config.json'
    if frozen.exists(): assert json.loads(frozen.read_text())==cfg, 'Changed config requires new run_id'
    save_json(frozen,cfg)
    # ALL assignments are persisted before any EEG or fitted transforms are constructed.
    make_splits(d,cfg,out)
    entries={e['trial_uid']:e for e in manifest['files']}
    assert set(entries)==set(d.trial_uid)
    x=np.lib.format.open_memmap(out/'eeg_scaled.npy',mode='w+',dtype='float32',shape=(len(d),59,2000))
    features=[]; audits=[]; rms=[]; bads=[]; power_means=[]
    for i,row in d.iterrows():
        e=entries[row.trial_uid]; path=root/e['path']
        assert path.stat().st_size==e['size'] and digest(path)==e['sha256'], str(path)
        assert e['path']==row.artifact_path
        with h5py.File(path,'r') as f:
            for key in ['trial_uid','session_id','trial_id','attempt_id']:
                assert f.attrs[key]==row[key], key
            assert f['channel_names'].asstr()[:].tolist()==contract['channel_names']
            assert f['data'].dtype==np.dtype('float32') and f['data'].shape==(59,row.n_samples)
            assert int(f['label'][()])==row.label==e['label']
            assert bool(f['qc_pass'][()]) and bool(f['has_label'][()])
            assert f.attrs['unit']=='uV' and f.attrs['sampling_rate_hz']==200 and f.attrs['car_applied']
            assert not f.attrs['windowing_applied'] and list(f.attrs['bandpass_hz'])==[1.,70.]
            assert f.attrs['notch_hz']==50 and f.attrs['model_input_amplitude_divisor']==100
            bad=f['bad_channel_mask'][:]; assert np.array_equal(~bad,f['reference_channel_mask'][:])
            assert int(bad.sum())==row.excluded_from_reference_count
            eeg=f['data'][:,:2000]; assert np.isfinite(eeg).all()
        x[i]=eeg/np.float32(100)
        feat,powers=band_features(eeg.astype('float64'),cfg); features.append(feat)
        rms.append(float(np.sqrt(np.mean(eeg.astype('float64')**2)))); bads.append(int(bad.sum()));power_means.append(powers.mean(axis=0))
        audits.append(dict(trial_uid=row.trial_uid,path=e['path'],sha256=e['sha256'],verified=True))
        if (i+1)%200==0: print(f'{stamp()} prepared {i+1}/{len(d)}',flush=True)
    x.flush(); np.save(out/'log_bandpower.npy',np.asarray(features,dtype='float64'))
    d['rms_uv']=rms;d['bad_channel_count']=bads
    for j,name in enumerate(['delta','theta','alpha','beta','gamma']): d[f'power_{name}_uv2']=np.array(power_means)[:,j]
    d.to_csv(out/'presentations.csv',index=False)
    pd.DataFrame(audits).to_csv(out/'data_integrity.csv',index=False)
    keys=set().union(*(e['metadata'].keys() for e in manifest['files']))
    subject_fields=sorted(k for k in keys if any(t in k.lower() for t in ['subject','participant','person']))
    mismatch=d.groupby('group_id').agg(videos=('video_id','nunique'),logical=('logical_trial_id','nunique'))
    save_json(out/'data_audit.json',dict(status='passed',created_at=stamp(),presentations=len(d),logical_trials=d.logical_trial_id.nunique(),
        connected_groups=d.group_id.nunique(),connected_relation_disagreements=int(((mismatch.videos>1)|(mismatch.logical>1)).sum()),
        explicit_subject_fields=subject_fields,subject_identity_confirmed=False,
        identity_note='No explicit subject registry/identity field. Source path tokens are not verified participant identifiers; no cross-subject claim.',
        dates=sorted(d.date.unique()),channels=contract['channel_names'],input_shape=[59,2000],amplitude_divisor=100,
        hash_verified_files=len(audits),source_document_hashes={str(p.relative_to(root)):digest(p) for p in
        [root/'README.md',root/'config.json',root/'manifest.json',root/'trials.csv',root/'validation.json',*sorted((root/'provenance').glob('*.py'))]}))
    save_json(out/'prepared.json',dict(status='complete',created_at=stamp(),presentations=len(d),
        cache_sha256={p.name:digest(p) for p in [out/'eeg_scaled.npy',out/'log_bandpower.npy',out/'presentations.csv',out/'split_manifest.csv']}))
    print(pd.read_csv(out/'split_summary.csv').query("protocol != 'C'").to_string(index=False),flush=True)
