"""Transparent post-export diagnostics; no filtering or model selection."""
from .common import *
from .analyze import reference
from src.scripts.viseeg_session_classification.score import metrics

def supplement():
 m=metadata();y=m.label.to_numpy();records=[];influence=[];competitors=[];G=pd.read_csv(OUT/'group_metrics.csv')
 raw=np.load(PREVIOUS/'blind/eeg_V.npy',mmap_mode='r')
 for key in KEYS:
  a=bundle(key);z=a['z'].astype(float);mu,r=reference(m,bundle(key if key.startswith('Expanded') else 'Frozen')['z'].astype(float))
  for group,idx in groups(m).items():
   if not group.startswith('ses-261117'):continue
   for c in range(5):
    ids=idx[y[idx]==c];v=z[ids];center=v.mean(0);sq=((v-center)**2).sum(1);top=ids[np.argmax(sq)];loo=(v.sum(0)-z[top])/(len(v)-1);row=m.iloc[top];x=np.array(raw[int(row['index'])],dtype=float)
    influence.append(dict(model=key,group=group,label=c,n=len(ids),largest_scatter_share=sq.max()/sq.sum(),largest_trial_uid=row.trial_uid,largest_mode=row.presentation_mode,largest_block=row.block_uid,full_drift=np.linalg.norm(center-mu[c])/r[c],leave_largest_one_out_drift=np.linalg.norm(loo-mu[c])/r[c],raw_rms_uv=np.sqrt((x*x).mean())*1e6,raw_max_abs_uv=np.abs(x).max()*1e6,diagnostic_only_no_exclusions=True))
    l=a['logits'][ids];wrong=l.copy();wrong[np.arange(len(ids)),c]=-np.inf;margin=l[:,c]-wrong.max(1)
    records.append(dict(model=key,group=group,label=c,median_margin=float(np.median(margin)),q25_margin=float(np.quantile(margin,.25)),q75_margin=float(np.quantile(margin,.75))))
 # Every fixed competitor, not only the after-condition maximum; exact shared-head identity.
 for before,after in [('Frozen','Moments')]+[('Moments',f'S1_seed{s}') for s in range(3)]:
  a,b=bundle(before),bundle(after)
  for i in np.flatnonzero(m.display & m.session.str.startswith('ses-261117')):
   c=y[i]
   for j in range(5):
    if j==c:continue
    delta=float((a['W'][c]-a['W'][j])@(b['z'][i]-a['z'][i]));ga=float(a['logits'][i,c]-a['logits'][i,j]);gb=float(b['logits'][i,c]-b['logits'][i,j]);assert np.isclose(delta,gb-ga,atol=2e-5,rtol=2e-5)
    competitors.append(dict(trial_uid=m.iloc[i].trial_uid,session=m.iloc[i].session,label=int(c),competitor=j,before=before,after=after,gap_before=ga,gap_after=gb,projected_change=delta,identity_error=abs(delta-(gb-ga))))
 pd.DataFrame(influence).to_csv(OUT/'extreme_trial_influence_diagnostic.csv',index=False);pd.DataFrame(records).to_csv(OUT/'margin_robust_summary.csv',index=False);pd.DataFrame(competitors).to_csv(OUT/'fixed_competitor_score_changes.csv',index=False)
 # Date and session tables include empty display scopes explicitly.
 daily=G[G.group.isin(['source_holdout','date_1111','date_1117'])].copy();daily['date']=daily.group.map({'source_holdout':'2026-11-08','date_1111':'2026-11-11','date_1117':'2026-11-17'});daily.to_csv(OUT/'per_date_metrics.csv',index=False)
 inv=pd.read_csv(OUT/'session_inventory.csv');rows=[]
 for key in KEYS:
  q=G[G.model.eq(key)&G.group.str.startswith('ses-')].copy().rename(columns={'group':'session'})
  q=inv[['date','session','primary_role']].merge(q,on='session',how='left');q['model']=key
  empty=q.n.isna()
  for column,value in metrics([],[],5).items():q.loc[empty,column]=value
  rows.append(q)
 pd.concat(rows).to_csv(OUT/'per_session_metrics.csv',index=False)
 # Seed mean/sample SD are training variability, not sampling intervals.
 rows=[]
 for family in ['S1','Expanded']:
  for group,q in G[G.model.str.startswith(family)].groupby('group'):
   row=dict(model_family=family,group=group,n_seeds=len(q),n=int(q.n.iloc[0]))
   for v in ['accuracy','balanced_accuracy','macro_f1','mean_standardized_drift','mean_residual_drift','mean_scatter_ratio','scaled_margin']:
    row[v+'_mean']=q[v].mean();row[v+'_sample_sd']=q[v].std(ddof=1)
   rows.append(row)
 pd.DataFrame(rows).to_csv(OUT/'seed_summary.csv',index=False)
 # Full cross-model comparisons on their own source scales, not PCA distances.
 f=G[G.model.eq('Frozen')].set_index('group');e=G[G.model.str.startswith('Expanded')].copy()
 for v in ['balanced_accuracy','mean_standardized_drift','mean_residual_drift','mean_scatter_ratio']:
  e[v+'_minus_Frozen']=e[v]-e.group.map(f[v])
 e.to_csv(OUT/'expanded_vs_frozen.csv',index=False)
 # Paired model contrasts: average class recalls (BA) and standardized shifts from identical block draws.
 boot=np.load(OUT/'block_bootstrap_geometry.npz');cg=pd.read_csv(OUT/'class_geometry.csv');rows=[]
 for key in [k for k in KEYS if k!='Frozen']:
  for group in ['source_holdout','validation_376','ses-26111701','ses-26111702','date_1117']:
   a=boot['Frozen__'+group];b=boot[key+'__'+group];nb=cg[(cg.model=='Frozen')&(cg.group==group)].n_blocks.min()
   for measure,j in [('mean_standardized_drift',0),('balanced_accuracy',3)]:
    d=(b[:,:,j]-a[:,:,j]).mean(1);finite=np.isfinite(d);ok=nb>=C['minimum_blocks_for_interval'] and finite.mean()>=.9
    lo,hi=np.quantile(d[finite],[.025,.975]) if ok else (np.nan,np.nan);point=G[(G.model==key)&(G.group==group)][measure].iloc[0]-G[(G.model=='Frozen')&(G.group==group)][measure].iloc[0]
    rows.append(dict(model=key,reference='Frozen',group=group,measure=measure,difference=point,ci95_low=lo,ci95_high=hi,interval_available=ok,min_class_blocks=nb,valid_fraction=finite.mean()))
 pd.DataFrame(rows).to_csv(OUT/'model_comparison_block_intervals.csv',index=False)
 # Five-class common translation and residual after the same future-two M/S reweighting.
 weights=pd.read_csv(OUT/'mode_control_weights.csv');weights=weights[weights.control.eq('future_two')];rows=[];vectors={};source=np.flatnonzero(m.source_train)
 for key in KEYS:
  a=bundle(key);z=a['z'].astype(float);rz=bundle(key if key.startswith('Expanded') else 'Frozen')['z'].astype(float);_,r=reference(m,rz)
  for group in ['ses-26111701','ses-26111702']:
   ids=groups(m)[group];delta=[]
   for c in range(5):
    d=np.zeros(64)
    for row in weights[weights.label.eq(c)].itertuples():
     si=source[(y[source]==c)&(m.loc[source,'presentation_mode'].to_numpy()==row.mode)];ti=ids[(y[ids]==c)&(m.loc[ids,'presentation_mode'].to_numpy()==row.mode)];d+=row.weight*(z[ti].mean(0)-rz[si].mean(0))
    delta.append(d)
   delta=np.stack(delta);common=delta.mean(0);vectors[key+'__'+group+'_delta']=delta
   for c in range(5):rows.append(dict(model=key,group=group,label=c,controlled_drift=np.linalg.norm(delta[c])/r[c],controlled_residual=np.linalg.norm(delta[c]-common)/r[c],controlled_common_norm=np.linalg.norm(common),controlled_common_energy_fraction=5*(common@common)/(delta**2).sum()))
 pd.DataFrame(rows).to_csv(OUT/'mode_control_common_translation.csv',index=False);np.savez(OUT/'mode_control_vectors.npz',**vectors)
