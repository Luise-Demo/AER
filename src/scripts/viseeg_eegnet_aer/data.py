import hashlib
import shutil
import numpy as np
import pandas as pd
from .common import *
def anon(s):return hashlib.sha256(('eegnet_aer/'+s).encode()).hexdigest()[:24]
def prepare():
 OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
 if (OUT/'DATA_READY.json').exists():return
 for f in ['source','blind','private','specification']:(OUT/f).mkdir(exist_ok=True)
 spec=PROPOSAL/'EEGNet_AER_执行提示词.txt';supp=Path('/home/liudemao/.codex/attachments/411ad00f-d578-4c9c-b8aa-091a687a290e/已粘贴的文本.txt');split=PROPOSAL/'position5_session_split.csv'
 for p,name in [(spec,'full_specification.txt'),(supp,'clarifications.txt'),(split,'session_split.csv'),(CONFIG,'config.json')]:shutil.copyfile(p,OUT/'specification'/name)
 safe=['trial_uid','source_uuid','session','date','session_array_index','onset_sample','role']
 roles=pd.read_csv(CROSS.parent/'all_trial_roles.csv',usecols=safe);assert roles.trial_uid.is_unique
 sessions=pd.read_csv(split);frames=[];xall=[];source=[];blind=[];private=[];prefixes=[];offset=0;hashes=[];channels=None
 published=dict((l.split(maxsplit=1)[1],l.split()[0]) for l in (BUNDLE/'SHA256SUMS.txt').read_text().splitlines())
 for sr in sessions.itertuples():
  folder=BUNDLE/'DATA_selection/VISEEG/sub-87737672'/sr.session;meta=read(folder/'metadata.json')
  if channels is None:channels=meta['channels']
  assert meta['channels']==channels and meta['sfreq']==200 and meta['unit']=='V'
  for name in ['X.npy','metadata.json','trials.csv']:
   path=folder/name;h=digest(path);assert published[str(path.relative_to(BUNDLE))]==h;hashes.append(dict(path=str(path),sha256=h))
  x=np.load(folder/'X.npy');assert x.dtype==np.float32 and x.shape==(sr.n_all_qc_trials,31,150) and np.isfinite(x).all()
  g=roles[roles.session==sr.session].sort_values(['onset_sample','trial_uid']).copy();g['index']=offset+g.session_array_index
  assert len(g)==len(x) and set(g.session_array_index)==set(range(len(x)))
  pre=(g[g.role=='train'] if sr.date=='2026-11-08' else g).head(16);pend=pre.onset_sample.max() if len(pre) else -1
  assert len(pre)==sr.n_unlabeled_prefix
  if len(pre):assert pend==sr.last_prefix_onset_sample
  pids=set(pre.trial_uid);g['prefix']=g.trial_uid.isin(pids);g['after_prefix']=g.onset_sample>pend;g['primary_role']=sr.primary_role
  g['anonymous_uid']=g.trial_uid.map(anon);g['anonymous_session']=anon(sr.session)
  # The blind suffix selection does not read condition IDs, even for the final date.
  for r in g.itertuples():
   scope='none'
   if r.after_prefix and sr.primary_role=='final_test':scope='final_test'
   if r.after_prefix and sr.primary_role=='validation':scope='validation'
   if r.after_prefix and sr.primary_role=='original_source_day' and r.role=='test':scope='source_paired'
   blind.append(dict(anonymous_uid=r.anonymous_uid,anonymous_session=r.anonymous_session,index=r.index,prefix=r.prefix,scope=scope))
  private.append(g)
  for r in pre.itertuples():prefixes.append(dict(trial_uid=r.trial_uid,session=sr.session,index=r.index,onset_sample=r.onset_sample,primary_role=sr.primary_role,historical_base_supervised=(r.role=='train' and sr.date=='2026-11-08')))
  if sr.primary_role!='final_test' and len(g):
   labels=pd.read_csv(folder/'trials.csv',usecols=['trial_id','condition_id','array_index','onset_sample']);labels['trial_uid']=meta['source_uuid']+'/'+labels.trial_id
   g=g.merge(labels[['trial_uid','condition_id','array_index','onset_sample']],on='trial_uid',suffixes=('','_raw'),validate='one_to_one');assert (g.session_array_index==g.array_index).all() and (g.onset_sample==g.onset_sample_raw).all()
   g['label']=g.condition_id.map({f'C0{i+1}':i for i in range(5)});g['aer_train']=g.after_prefix & ((g.primary_role=='added_train')|((g.primary_role=='original_source_day')&(g.role=='train'))) & g.label.notna()
   g['expanded_train']=((g.aer_train & (g.primary_role=='added_train'))|((g.primary_role=='original_source_day')&(g.role=='train')&g.label.notna()))
   g['validation']=g.after_prefix & (g.primary_role=='validation') & g.label.notna();source.append(g)
  xall.append(x);offset+=len(x)
 fullx=np.concatenate(xall);s=pd.concat(source,ignore_index=True);p=pd.concat(private,ignore_index=True)
 s.to_csv(OUT/'source/permissions.csv',index=False);pd.DataFrame(prefixes).to_csv(OUT/'prefix_manifest.csv',index=False);p.to_csv(OUT/'private/link_map.csv',index=False)
 pd.DataFrame(blind).to_csv(OUT/'blind/index.csv',index=False);np.save(OUT/'blind/eeg_V.npy',fullx)
 nsource=int(p[p.date!='2026-11-17']['index'].max())+1;np.save(OUT/'source/eeg_V.npy',fullx[:nsource])
 pool=s[s.aer_train];old=pool[pool.date=='2026-11-08'];added=pool[pool.primary_role=='added_train'];val=s[s.validation];expanded=s[s.expanded_train]
 assert (len(old),len(added),len(pool),len(val),len(expanded))==(454,767,1221,376,1267)
 assert old.label.value_counts().reindex(range(5)).tolist()==[99,91,90,88,86]
 assert pool.session.nunique()==12 and old.session.nunique()==5
 for sr in sessions.itertuples():
  if sr.primary_role in ('added_train','original_source_day'):assert len(pool[pool.session==sr.session])==sr.n_eligible_position_queries
  if sr.primary_role=='validation':assert len(val[val.session==sr.session])==188
 assert not pool.prefix.any();assert set(pool.trial_uid).isdisjoint(val.trial_uid)
 # Fixed constrained sampling: one uniform trial per session, then fill per-class quotas uniformly without replacement.
 rng=np.random.default_rng(20261202);chosen=[]
 for session,g in pool.groupby('session',sort=True):chosen.append(int(rng.choice(g['index'].to_numpy())))
 for label,target in enumerate([99,91,90,88,86]):
  g=pool[pool.label==label];n=target-int(g['index'].isin(chosen).sum());assert n>=0
  chosen.extend(rng.choice(g.loc[~g['index'].isin(chosen),'index'].to_numpy(),n,replace=False).tolist())
 matched=pool[pool['index'].isin(chosen)].sort_values('index');assert len(matched)==454 and matched.session.nunique()==12
 assert matched.label.value_counts().reindex(range(5)).tolist()==[99,91,90,88,86]
 matched.to_csv(OUT/'matched_454.csv',index=False)
 historical=set(s[(s.date=='2026-11-08')&(s.role=='train')&s.label.notna()].trial_uid);assert len(historical)==500
 counts=[]
 for name,g in [('S1_source5_454',old),('S1_train12_1221',pool),('S1_train12_454matched',matched),('S1_static12_1221',pool),('Expanded_EEGNet',expanded)]:
  ids=set(g.trial_uid);counts.append(dict(model=name,candidate_n=len(ids),sessions=g.session.nunique(),historically_supervised_n=len(ids&historical),new_label_n=len(ids-historical),union_with_historical_500=len(ids|historical),class_counts=g.label.value_counts().reindex(range(5),fill_value=0).astype(int).tolist()))
 pd.DataFrame(counts).to_csv(OUT/'candidate_counts.csv',index=False)
 pd.DataFrame(hashes).to_csv(OUT/'raw_hashes.csv',index=False)
 shutil.copyfile(CROSS/'best_model.pt',OUT/'historical_base.pt')
 write(OUT/'DATA_READY.json',dict(created=now(),n_all=offset,n_source=nsource,channels=channels,empty_sessions=sessions[sessions.n_all_qc_trials==0].session.tolist(),target_conditions_read=False,matched_algorithm='sorted sessions: 1 uniformly sampled UID each; then per-class fill remaining quotas without replacement',matched_sha256=digest(OUT/'matched_454.csv'),input_hashes={str(q):digest(q) for q in [spec,supp,split,CONFIG,CROSS/'best_model.pt']}))
 print('PREPARED',counts,flush=True)
