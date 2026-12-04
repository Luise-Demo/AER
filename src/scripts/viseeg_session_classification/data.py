"""Construct permissions before fitting; target prefix selection reads no conditions."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from .common import ROOT, read, write, digest, moments_np, now

SAFE = ['subject', 'session', 'date', 'trial_uid', 'source_uuid', 'session_array_index', 'onset_sample', 'role']

def anonymous(value):
    return hashlib.sha256(('viseeg-blind-v1/' + value).encode()).hexdigest()[:24]

def prepare(c, out):
    if (out / 'prepared.json').exists():
        assert read(out / 'config.json') == c
        return
    bundle = ROOT / c['bundle']; cross = bundle / 'result_report/VISEEG_EEGNet_cross_day' / c['subject']
    dataset = bundle / 'DATA_selection/VISEEG'
    for folder in ('source', 'blind_input', 'private', 'audits'): (out / folder).mkdir(parents=True, exist_ok=True)
    write(out / 'config.json', c)
    sessions = pd.read_csv(dataset / 'sessions.csv')
    sessions = sessions[sessions.subject == c['subject']].sort_values(['date', 'session'])
    assert set(sessions.date) == {c['source_date'], *c['target_dates']}
    roles = pd.read_csv(cross / 'all_trial_roles.csv', usecols=SAFE)
    assert len(roles) == 6323 and roles.trial_uid.is_unique
    assert not roles.duplicated(['source_uuid', 'onset_sample']).any()
    ref = pd.read_csv(cross / 'reference_day_splits.csv')
    assert len(ref) == 1710 and set(ref.date) == {c['source_date']}
    assert set(ref.trial_uid) == set(roles[roles.date == c['source_date']].trial_uid)
    assert ref.set_index('trial_uid')['split'].sort_index().equals(roles[roles.date == c['source_date']].set_index('trial_uid')['role'].sort_index().rename('split'))
    sums = dict((line.split(maxsplit=1)[1], line.split(maxsplit=1)[0]) for line in (bundle / 'SHA256SUMS.txt').read_text().splitlines())
    hashes = []; all_x = []; source_x = []; private = []; blind = []; prefix_rows = []; session_rows = []; stats_rows = []
    channels = None; offset = source_offset = 0; source_prefix = {}; source_end = {}
    for row in sessions.itertuples(index=False):
        folder = dataset / c['subject'] / row.session
        metadata = read(folder / 'metadata.json')
        if channels is None: channels = metadata['channels']
        assert metadata['channels'] == channels and len(channels) == 31
        assert metadata['unit'] == 'V' and metadata['sfreq'] == 200
        for path in (folder/'X.npy', folder/'metadata.json', folder/'trials.csv'):
            h = digest(path); rel = str(path.relative_to(bundle)); assert h == sums[rel]
            hashes.append({'path': rel, 'sha256': h})
        x = np.load(folder / 'X.npy', allow_pickle=False)
        assert x.dtype == np.float32 and x.shape == (row.trials, 31, 150) and np.isfinite(x).all()
        g = roles[roles.session == row.session].sort_values(['onset_sample', 'trial_uid']).copy()
        assert len(g) == len(x) and set(g.session_array_index) == set(range(len(x)))
        if len(g):
            original = pd.read_csv(folder/'trials.csv', usecols=['trial_id', 'onset_sample', 'array_index'])
            expected_uids = metadata['source_uuid'] + '/' + original.trial_id
            check = g.merge(pd.DataFrame({'trial_uid': expected_uids, 'original_index':original.array_index, 'original_onset':original.onset_sample}), on='trial_uid', validate='one_to_one')
            assert len(check) == len(g)
            assert (check.session_array_index == check.original_index).all() and (check.onset_sample == check.original_onset).all()
        source = row.date == c['source_date']
        prefix = (g[g.role == 'train'] if source else g).head(c['prefix_trials'])
        pset = set(prefix.trial_uid); endpoint = int(prefix.onset_sample.max()) if len(prefix) else -1
        if source and len(g):
            assert len(prefix) == 16
            source_prefix[row.session] = prefix.trial_uid.tolist(); source_end[row.session] = endpoint
        xuv = (x.transpose(0, 2, 1) * np.float32(c['volts_multiplier'])).copy()
        all_x.append(xuv)
        if source: source_x.append(xuv)
        aid = anonymous(row.session)
        if len(prefix):
            mean, std, triggered = moments_np(xuv[prefix.session_array_index], c['std_floor_uv'])
            for ch, m, st in zip(channels, mean, std): stats_rows.append(dict(kind='prefix', session=row.session, channel=ch, mean_uv=m, std_uv=st, floor_triggered=st <= c['std_floor_uv']))
        else: triggered = 0
        for order, r in enumerate(g.itertuples(index=False)):
            puid = anonymous(r.trial_uid); isprefix = r.trial_uid in pset
            scope = 'context_only'
            if not source and not isprefix: scope = 'target'
            if source and r.role == 'test': scope = 'source_paired' if r.onset_sample > endpoint else 'source_extra'
            bi = dict(anonymous_uid=puid, anonymous_session=aid, array_index=offset + r.session_array_index, order=order, prefix=isprefix, scope=scope)
            blind.append(bi)
            private.append(dict(**bi, trial_uid=r.trial_uid, session=row.session, date=row.date, onset_sample=r.onset_sample, source_array_index=source_offset+r.session_array_index if source else -1, original_role=r.role))
            if isprefix: prefix_rows.append(dict(trial_uid=r.trial_uid, session=row.session, date=row.date, onset_sample=r.onset_sample, original_role=r.role, prefix_position=len([p for p in prefix_rows if p['session']==row.session])))
        session_rows.append(dict(session=row.session, date=row.date, n=len(g), prefix_n=len(prefix), suffix_n=len(g)-len(prefix), prefix_end=endpoint, source=source, status='empty' if len(g)==0 else ('no_scoring_suffix' if not source and len(g)<=16 else 'included'), std_floor_triggers=triggered, recording_status=row.source_recording_status))
        offset += len(x)
        if source: source_offset += len(x)
    np.save(out/'blind_input/eeg_uv.npy', np.concatenate(all_x))
    np.save(out/'source/eeg_uv.npy', np.concatenate(source_x))
    pd.DataFrame(blind).to_csv(out/'blind_input/index.csv', index=False)
    pd.DataFrame(private).to_csv(out/'private/link_map.csv', index=False)
    pframe = pd.DataFrame(prefix_rows); pframe.to_csv(out/'prefix_manifest.csv', index=False)
    pd.DataFrame(session_rows).to_csv(out/'session_order.csv', index=False)
    pd.DataFrame(stats_rows).to_csv(out/'prefix_channel_statistics.csv', index=False)
    pd.DataFrame(hashes).to_csv(out/'audits/raw_hashes.csv', index=False)
    source_map = pd.DataFrame(private).query('source_array_index >= 0').set_index('trial_uid')
    source_prefix_uids = set(sum(source_prefix.values(), []))
    permissions = []; eligible = []; excluded = []
    expected = {'position5':(500,62,64,60), 'rotation5':(560,69,72,71), 'brightness4':(409,51,52,52)}
    for task, conditions in c['tasks'].items():
        # Task split files contain SOURCE records only in this release; verify explicitly.
        p = pd.read_csv(cross/task/'splits.csv')
        assert set(p.date) == {c['source_date']}
        p = p.sort_values(['session','onset_sample','trial_uid']).copy()
        assert p.trial_uid.is_unique
        assert np.array_equal(p.label, p.condition_id.map({v:i for i,v in enumerate(conditions)}))
        assert p.set_index('trial_uid')['split'].equals(ref.set_index('trial_uid').loc[p.trial_uid,'split'])
        tr, va, te, paired = expected[task]
        assert tuple(int((p.split==s).sum()) for s in ('train','validation','test')) == (tr,va,te)
        p['prefix'] = p.trial_uid.isin(source_prefix_uids)
        p['query_eligible'] = p.onset_sample > p.session.map(source_end)
        p['stage'] = np.where(p.prefix, 'prefix', np.where(p.query_eligible, p.split, 'before_prefix_end'))
        for session, g in p[(p.split=='train') & p.query_eligible & ~p.prefix].groupby('session', sort=True):
            ids = g.index.to_numpy(); n = len(ids); nf, nl = n//2, int(.2*n)
            p.loc[ids[:nf],'stage']='F'; p.loc[ids[nf:nf+nl],'stage']='L'; p.loc[ids[nf+nl:],'stage']='S'
            counts={s:p.loc[ids[p.loc[ids,'stage']==s],'label'].value_counts().reindex(range(len(conditions)),fill_value=0).tolist() for s in ('F','L','S')}
            ok = min(counts['F'])>=2 and min(counts['L'])>=1 and sum(counts['S'])>0
            reasons = [s for s, bad in [('F_class_count_below_2',min(counts['F'])<2),('L_missing_class',min(counts['L'])<1),('S_empty',sum(counts['S'])==0)] if bad]
            eligible.append(dict(task=task, session=session, teacher_eligible=ok, reason=';'.join(reasons), **{f'{s}_counts':str(v) for s,v in counts.items()}, **{f'{s}_n':sum(v) for s,v in counts.items()}))
        assert int(((p.split=='test') & p.query_eligible).sum()) == paired
        for r in p.itertuples(index=False):
            item=dict(task=task, trial_uid=r.trial_uid, session=r.session, date=r.date, onset_sample=r.onset_sample, original_role=r.split, prefix=r.prefix, query_eligible=r.query_eligible, stage=r.stage, label=int(r.label), condition_id=r.condition_id, source_array_index=int(source_map.loc[r.trial_uid,'source_array_index']))
            permissions.append(item)
            if r.stage in ('prefix','before_prefix_end'): excluded.append(dict(task=task, trial_uid=r.trial_uid, original_role=r.split, reason='unlabeled_prefix_no_gradient' if r.prefix else 'original_query_before_prefix_end'))
    perms=pd.DataFrame(permissions)
    assert not perms.duplicated(['task','trial_uid']).any()
    c01=perms[perms.condition_id=='C01']; a=c01[c01.task=='position5'].set_index('trial_uid'); b=c01[c01.task=='rotation5'].set_index('trial_uid')
    assert a[['original_role','prefix','query_eligible']].sort_index().equals(b[['original_role','prefix','query_eligible']].sort_index())
    perms.to_csv(out/'source_permissions.csv', index=False)
    perms[perms.stage.isin(['F','L','S','validation'])].to_csv(out/'source/training_rows.csv', index=False)
    pd.DataFrame(eligible).to_csv(out/'teacher_eligibility.csv', index=False)
    pd.DataFrame(excluded).to_csv(out/'excluded_queries.csv', index=False)
    source_prefix_frame = pframe[pframe.date==c['source_date']].copy()
    source_prefix_frame['source_array_index']=source_prefix_frame.trial_uid.map(source_map.source_array_index)
    source_prefix_frame.to_csv(out/'source/prefix.csv',index=False)
    ref_session=sorted(source_prefix)[0]
    ref_idx=source_prefix_frame[source_prefix_frame.session==ref_session].source_array_index.to_numpy()
    np.save(out/'blind_input/reference_uv.npy',np.concatenate(source_x)[ref_idx])
    write(out/'audits/split_checks.json',dict(all_pass=True, uid_unique=True, physical_source_onset_unique=True, C01_roles_and_prefix_identical=True, F_L_S_disjoint=True, target_conditions_read=False, reference_session=ref_session, reference_uids=source_prefix[ref_session], stage_counts=perms.groupby(['task','stage']).size().unstack(fill_value=0).to_dict('index')))
    write(out/'prepared.json',dict(created=now(),channels=channels,n_trials=offset,n_source=source_offset,raw_files_verified=len(hashes),source_reference_session=ref_session,config_sha256=digest(out/'config.json')))
