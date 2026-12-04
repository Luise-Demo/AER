import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE,trustworthiness
from scipy.stats import spearmanr
from .common import *
from src.scripts.viseeg_session_classification.score import metrics

def moments(z):
 return z.mean(0),np.sqrt(z.var(0,ddof=1).sum()) if len(z)>1 else np.nan

def reference(meta,z):
 y=meta.label.to_numpy();idx=meta.index[meta.source_train].to_numpy();means=[];r=[]
 for c in range(5):
  mu,scale=moments(z[idx[y[idx]==c]]);means.append(mu);r.append(scale)
 return np.stack(means),np.asarray(r)

def primary():
 meta=metadata();group=groups(meta);y=meta.label.to_numpy();src=meta.source_train.to_numpy();frozen=bundle('Frozen');mu0,r0=reference(meta,frozen['z']);records=[];overview=[];distances=[];trials=[];pca_audit=[];allvec={};bootdata={};boot_summ=[]
 # Same resampled blocks for all methods; dates stay fixed and each session resamples internally.
 rng=np.random.default_rng(C['bootstrap_seed']);plans={};blocks={}
 for name,idx in group.items():
  keys=sorted(meta.loc[idx,'block_uid'].unique());block_sessions=[b.split('/')[0] for b in keys];draw=np.zeros((C['bootstrap_repeats'],len(keys)),dtype='int16')
  for session in sorted(set(block_sessions)):
   ids=np.flatnonzero(np.array(block_sessions)==session);samples=rng.choice(ids,(len(draw),len(ids)),replace=True)
   for b in ids:draw[:,b]=(samples==b).sum(1)
  plans[name]=draw;blocks[name]=keys
 np.savez_compressed(OUT/'block_bootstrap_plans.npz',**plans);write(OUT/'block_bootstrap_order.json',blocks)
 for key in KEYS:
  a=bundle(key);z=a['z'].astype('float64');l=a['logits'].astype('float64');pred=l.argmax(1);wrong=l.copy();wrong[np.arange(len(l)),y]=-np.inf;margin=l[np.arange(len(l)),y]-wrong.max(1)
  refkey=key if key.startswith('Expanded') else 'Frozen';refz=bundle(refkey)['z'].astype('float64');mu,r=reference(meta,refz)
  refl=bundle(refkey)['logits'].astype('float64');wl=refl.copy();wl[np.arange(len(wl)),y]=-np.inf;refmargin=refl[np.arange(len(wl)),y]-wl.max(1);margin_scale=refmargin[src].std(ddof=1)
  pca=PCA(n_components=64,svd_solver='full').fit(refz[src]);coords=pca.transform(z)
  np.savez(OUT/f'pca_{key}.npz',mean=pca.mean_,components=pca.components_,explained_variance=pca.explained_variance_,explained_variance_ratio=pca.explained_variance_ratio_,reference_centers=mu,reference_r=r,margin_scale=margin_scale)
  t=meta.copy();t['model']=key;t['predicted']=pred;t['correct']=pred==y;t['margin']=margin;t['scaled_margin']=margin/margin_scale;t['highest_wrong']=wrong.argmax(1);t['PC1']=coords[:,0];t['PC2']=coords[:,1];trials.append(t)
  np.save(OUT/f'coordinates_{key}.npy',coords)
  pca_audit.append(dict(model=key,reference_model=refkey,n_fit=500,pc1=pca.explained_variance_ratio_[0],pc2=pca.explained_variance_ratio_[1],sum_pc12=pca.explained_variance_ratio_[:2].sum(),participation_ratio=pca.explained_variance_.sum()**2/(pca.explained_variance_**2).sum(),margin_source_sd=margin_scale))
  for name,idx in group.items():
   counts=np.bincount(y[idx],minlength=5);cent=np.full((5,64),np.nan);scat=np.full(5,np.nan)
   for c in range(5):
    ids=idx[y[idx]==c]
    if len(ids):cent[c],scat[c]=moments(z[ids])
   delta=cent-mu;complete=np.all(counts>0);g=delta.mean(0) if complete else np.full(64,np.nan);norms=np.linalg.norm(delta,axis=1)/r;res=np.linalg.norm(delta-g,axis=1)/r
   energy=(delta**2).sum();commonfraction=5*(g@g)/energy if complete and energy>0 else np.nan
   stat=metrics(y[idx],pred[idx],5);overview.append(dict(model=key,group=name,**stat,common_translation_norm=np.linalg.norm(g),common_translation_scaled=np.linalg.norm(g)/np.mean(r),common_energy_fraction=commonfraction,mean_standardized_drift=np.nanmean(norms),mean_residual_drift=np.nanmean(res) if complete else np.nan,mean_scatter_ratio=np.nanmean(scat/r),mean_margin=margin[idx].mean(),scaled_margin=(margin[idx]/margin_scale).mean(),blocks=len(blocks[name])))
   allvec[key+'__'+name+'_centers']=cent;allvec[key+'__'+name+'_delta']=delta;allvec[key+'__'+name+'_common']=g
   for c in range(5):
    ids=idx[y[idx]==c];records.append(dict(model=key,group=name,label=c,position=CN[c],n=len(ids),n_blocks=meta.loc[ids,'block_uid'].nunique(),standardized_drift=norms[c],residual_drift=res[c],scatter_ratio=scat[c]/r[c],source_r=r[c],recall=float((pred[ids]==c).mean()) if len(ids) else np.nan,mean_margin=margin[ids].mean() if len(ids) else np.nan,scaled_margin=(margin[ids]/margin_scale).mean() if len(ids) else np.nan))
   for i in range(5):
    for j in range(i+1,5):
     d0=np.linalg.norm(mu[i]-mu[j]);d=np.linalg.norm(cent[i]-cent[j]);distances.append(dict(model=key,group=name,class_a=i,class_b=j,source_distance=d0,distance=d,ratio=d/d0 if d0>0 else np.nan,change=d-d0))
   # Sufficient statistics permit block resampling without treating time bins as samples.
   keys=blocks[name];ns=np.zeros((len(keys),5));sums=np.zeros((len(keys),5,64));squares=np.zeros((len(keys),5));correct=np.zeros((len(keys),5));margins=np.zeros((len(keys),5))
   for bi,b in enumerate(keys):
    bix=idx[meta.loc[idx,'block_uid'].to_numpy()==b]
    for c in range(5):
     ids=bix[y[bix]==c];ns[bi,c]=len(ids)
     if len(ids):sums[bi,c]=z[ids].sum(0);squares[bi,c]=(z[ids]**2).sum();correct[bi,c]=(pred[ids]==c).sum();margins[bi,c]=margin[ids].sum()
   draw=plans[name];n=draw@ns
   with np.errstate(divide='ignore',invalid='ignore'):
    centers=np.einsum('bk,kcd->bcd',draw,sums)/n[:,:,None];disp=centers-mu;gn=disp.mean(1);drift=np.linalg.norm(disp,axis=2)/r;residual=np.linalg.norm(disp-gn[:,None],axis=2)/r;scatter=np.sqrt(np.maximum(0,((draw@squares)-(centers**2).sum(2)*n)/(n-1)))/r;recall=(draw@correct)/n;mm=(draw@margins)/n
   arr=np.stack([drift,residual,scatter,recall,mm],axis=-1);bootdata[key+'__'+name]=arr
   for c in range(5):
    nblock=int((ns[:,c]>0).sum())
    for j,measure in enumerate(['standardized_drift','residual_drift','scatter_ratio','recall','mean_margin']):
     v=arr[:,c,j];finite=np.isfinite(v);ok=nblock>=C['minimum_blocks_for_interval'] and finite.mean()>=.9;lo,hi=np.quantile(v[finite],[.025,.975]) if ok else (np.nan,np.nan)
     boot_summ.append(dict(model=key,group=name,label=c,measure=measure,blocks_with_class=nblock,valid_fraction=finite.mean(),ci95_low=lo,ci95_high=hi,status='conditional_block_interval' if ok else 'too_few_blocks_or_missing_bootstrap_classes'))
  print('GEOMETRY',key,flush=True)
 pd.DataFrame(records).to_csv(OUT/'class_geometry.csv',index=False);pd.DataFrame(overview).to_csv(OUT/'group_metrics.csv',index=False);pd.DataFrame(distances).to_csv(OUT/'interclass_distances.csv',index=False);pd.concat(trials).to_csv(OUT/'trial_coordinates_and_margins.csv',index=False);pd.DataFrame(pca_audit).to_csv(OUT/'pca_audit.csv',index=False);pd.DataFrame(boot_summ).to_csv(OUT/'block_intervals.csv',index=False);np.savez_compressed(OUT/'geometry_vectors.npz',**allvec);np.savez_compressed(OUT/'block_bootstrap_geometry.npz',**bootdata)
 f=pd.DataFrame(overview).query('model == "Frozen"').set_index('group')
 for g,v in [('source_holdout',.6303),('date_1111',.3856),('ses-26111701',.5448),('ses-26111702',.3945),('date_1117',.4808)]:assert abs(f.loc[g,'balanced_accuracy']-v)<.0001,(g,f.loc[g,'balanced_accuracy'])


def nonlinear():
 meta=metadata();ids=np.flatnonzero(meta.display);z=bundle('Frozen')['z'][ids];records=[]
 for spec in C['tsne']:
  name=f'tsne_p{spec["perplexity"]}_s{spec["seed"]}';path=OUT/(name+'.csv')
  if path.exists():continue
  t=TSNE(n_components=2,perplexity=spec['perplexity'],random_state=spec['seed'],init='pca',learning_rate='auto',max_iter=C['tsne_iterations'],n_jobs=2);coords=t.fit_transform(z)
  df=meta.iloc[ids].copy();df['x']=coords[:,0];df['y']=coords[:,1];df.to_csv(path,index=False);records.append(dict(name=name,n=len(z),kl_divergence=t.kl_divergence_,trustworthiness15=trustworthiness(z,coords,n_neighbors=15),init='pca',iterations=C['tsne_iterations']))
  print('TSNE',name,flush=True)
 if records:
  audit=OUT/'tsne_audit.csv';old=pd.read_csv(audit) if audit.exists() else pd.DataFrame();pd.concat([old,pd.DataFrame(records)]).drop_duplicates('name',keep='last').to_csv(audit,index=False)


def split_halves():
 meta=metadata();z=bundle('Frozen')['z'].astype('float64');mu,r=reference(meta,z);rng=np.random.default_rng(C['split_half_seed']);records=[];draws={};source=meta[meta.source_train]
 selected={k:v for k,v in groups(meta).items() if k.startswith('ses-') or k=='source_holdout'}
 for g,idx in selected.items():
  for c in range(5):
   ids=idx[meta.loc[idx,'label'].to_numpy()==c];ref=source[source.label==c].index.to_numpy();cells=[v.index.to_numpy() for _,v in meta.loc[ids].groupby('block_uid')];half=sum(len(v)//2 for v in cells)
   if len(ids)<C['split_half_min_class_n'] or half<3:
    records.append(dict(group=g,label=c,n=len(ids),n_half=half,status='insufficient_trials'));continue
   assert half<=len(ref)
   within=[];cross=[]
   for _ in range(C['split_half_repeats']):
    a=[];b=[]
    for cell in cells:
     order=rng.permutation(cell);n=len(cell)//2;a.extend(order[:n]);b.extend(order[n:2*n])
    sr=rng.choice(ref,len(a),replace=False);within.append(np.linalg.norm(z[a].mean(0)-z[b].mean(0))/r[c]);cross.append(np.linalg.norm(z[a].mean(0)-z[sr].mean(0))/r[c])
   within=np.array(within);cross=np.array(cross);q=np.quantile(within,.95);dr=np.linalg.norm(z[ids].mean(0)-mu[c])/r[c];draws[g+f'__c{c}']=np.stack([within,cross])
   records.append(dict(group=g,label=c,n=len(ids),n_half=half,n_blocks=len(cells),full_drift=dr,within_median=np.median(within),within_q95=q,cross_matched_median=np.median(cross),cross_q025=np.quantile(cross,.025),cross_q975=np.quantile(cross,.975),cross_median_over_within95=np.median(cross)/q,exceeds_within95=np.median(cross)>q,cross_fraction_above_within95=(cross>q).mean(),status='descriptive_same_block_half_reference'))
 pd.DataFrame(records).to_csv(OUT/'split_half_reference.csv',index=False);np.savez_compressed(OUT/'split_half_draws.npz',**draws)


def mode_controls():
 meta=metadata();g=groups(meta);refids=np.flatnonzero(meta.source_train);counts=meta.groupby(['source_train','display','session','label','presentation_mode','block_uid']).size().rename('n').reset_index();counts.to_csv(OUT/'mode_block_composition.csv',index=False)
 comparable=[name for name,idx in g.items() if name.startswith('ses-') and len(idx)>=20 and meta.loc[idx,'label'].nunique()==5];sets={'all_comparable':comparable,'future_two':['ses-26111701','ses-26111702']};rows=[];weights=[];gap=[]
 for family,names in sets.items():
  names=names+['source_holdout','date_1111','date_1117'] if family=='all_comparable' else names
  mode_by_class={}
  for c in range(5):
   ix=refids[meta.loc[refids,'label'].to_numpy()==c];available=set(meta.loc[ix].presentation_mode.value_counts()[lambda x:x>=2].index)
   for name in names:
    ids=g[name];cls=meta.loc[ids];available &= set(cls[cls.label==c].presentation_mode.value_counts()[lambda x:x>=2].index)
   mode_by_class[c]=sorted(available)
   count=meta.loc[ix].presentation_mode.value_counts();total=sum(count.get(m,0) for m in available)
   for mode in sorted(available):weights.append(dict(control=family,label=c,mode=mode,weight=count[mode]/total,groups=';'.join(names),source_supported_n=total))
  for key in KEYS:
   a=bundle(key);z=a['z'].astype('float64');logits=a['logits'];pred=logits.argmax(1);y=meta.label.to_numpy();wrong=logits.copy();wrong[np.arange(len(y)),y]=-np.inf;margin=logits[np.arange(len(y)),y]-wrong.max(1);refkey=key if key.startswith('Expanded') else 'Frozen';rz=bundle(refkey)['z'].astype('float64');mu,r=reference(meta,rz);centers={}
   for name in names:
    idx=g[name]
    for c in range(5):
     modes=mode_by_class[c]
     if not modes:continue
     sids=refids[y[refids]==c];tids=idx[y[idx]==c];count=meta.loc[sids].presentation_mode.value_counts();w=np.array([count[m] for m in modes],float);w/=w.sum();refmus=[];targetmus=[];second=[];rec=[];mar=[];eff=0.;n=0
     for mode,wm in zip(modes,w):
      si=sids[meta.loc[sids,'presentation_mode'].to_numpy()==mode];ti=tids[meta.loc[tids,'presentation_mode'].to_numpy()==mode];refmus.append(rz[si].mean(0));targetmus.append(z[ti].mean(0));second.append((z[ti]**2).sum(1).mean());rec.append((pred[ti]==c).mean());mar.append(margin[ti].mean());eff+=wm*wm/len(ti);n+=len(ti)
     rm=w@np.stack(refmus);tm=w@np.stack(targetmus);centers[name,c]=tm;raw=np.linalg.norm(z[tids].mean(0)-mu[c])/r[c];controlled=np.linalg.norm(tm-rm)/r[c];scatter=np.sqrt(max(0,w@second-tm@tm)/(1-eff))/r[c]
     rows.append(dict(control=family,model=key,group=name,label=c,modes=';'.join(modes),raw_n=len(tids),supported_n=n,effective_n=1/eff,raw_drift=raw,controlled_drift=controlled,drift_change=controlled-raw,drift_reduction_percent=100*(raw-controlled)/raw if raw else np.nan,controlled_scatter_ratio=scatter,raw_recall=(pred[tids]==c).mean(),controlled_recall=w@rec,controlled_margin=w@mar))
   if family=='future_two':
    for c in range(5):
     if all((s,c) in centers for s in names):
      i=g[names[0]];i=i[y[i]==c];j=g[names[1]];j=j[y[j]==c];raw=np.linalg.norm(z[i].mean(0)-z[j].mean(0))/r[c];controlled=np.linalg.norm(centers[names[0],c]-centers[names[1],c])/r[c];gap.append(dict(model=key,label=c,raw_inter_session_gap=raw,controlled_inter_session_gap=controlled,relative_reduction_percent=100*(raw-controlled)/raw))
 pd.DataFrame(rows).to_csv(OUT/'mode_control_metrics.csv',index=False);pd.DataFrame(weights).to_csv(OUT/'mode_control_weights.csv',index=False);pd.DataFrame(gap).to_csv(OUT/'mode_control_future_gap.csv',index=False)


def paired():
 meta=metadata();y=meta.label.to_numpy();methods=[('Frozen','Moments')]+[('Moments',f'S1_seed{i}') for i in range(3)];records=[];summary=[]
 # All display UIDs are exported; formal paired evaluations separately mark source60, validation376 and future516.
 for before,after in methods:
  a,b=bundle(before),bundle(after);assert np.array_equal(a['W'],b['W']) and np.array_equal(a['b'],b['b']);la=a['logits'];lb=b['logits'];pa=la.argmax(1);pb=lb.argmax(1);dz=b['z']-a['z'];wrong=lb.copy();wrong[np.arange(len(y)),y]=-np.inf;competitor=wrong.argmax(1)
  wa=a['W'][y]-a['W'][competitor];change=np.einsum('nd,nd->n',wa,dz);direct=(lb[np.arange(len(y)),y]-lb[np.arange(len(y)),competitor])-(la[np.arange(len(y)),y]-la[np.arange(len(y)),competitor]);np.testing.assert_allclose(change,direct,atol=2e-5,rtol=2e-5)
  ma=la.copy();ma[np.arange(len(y)),y]=-np.inf;mb=lb.copy();mb[np.arange(len(y)),y]=-np.inf;margin_a=la[np.arange(len(y)),y]-ma.max(1);margin_b=lb[np.arange(len(y)),y]-mb.max(1)
  for i in np.flatnonzero(meta.display):
   r=meta.iloc[i];state='correct_to_wrong' if pa[i]==y[i] and pb[i]!=y[i] else 'wrong_to_correct' if pa[i]!=y[i] and pb[i]==y[i] else 'stay_correct' if pa[i]==y[i] else 'stay_wrong'
   records.append(dict(trial_uid=r.trial_uid,session=r.session,date=r.date,label=int(y[i]),presentation_mode=r.presentation_mode,block_uid=r.block_uid,before=before,after=after,pred_before=int(pa[i]),pred_after=int(pb[i]),transition=state,margin_before=float(margin_a[i]),margin_after=float(margin_b[i]),margin_change=float(margin_b[i]-margin_a[i]),competitor_after=int(competitor[i]),pairgap_before=float(la[i,y[i]]-la[i,competitor[i]]),pairgap_after=float(lb[i,y[i]]-lb[i,competitor[i]]),projected_score_change=float(change[i]),score_change_error=float(abs(change[i]-direct[i])),feature_move_norm=float(np.linalg.norm(dz[i])),formal_paired_scope=r.primary_role in ['validation','final_test'] or r.date=='2026-11-08'))
 frame=pd.DataFrame(records);frame.to_csv(OUT/'paired_trial_transitions.csv',index=False)
 for (before,after,s,c),g in frame.groupby(['before','after','session','label']):
  summary.append(dict(before=before,after=after,session=s,label=c,n=len(g),correct_before=int((g.pred_before==c).sum()),correct_after=int((g.pred_after==c).sum()),**{state:int((g.transition==state).sum()) for state in ['correct_to_wrong','wrong_to_correct','stay_correct','stay_wrong']},mean_margin_change=g.margin_change.mean(),**{f'pred_after_{j}':int((g.pred_after==j).sum()) for j in range(5)}))
 s=pd.DataFrame(summary);s.to_csv(OUT/'paired_transition_summary.csv',index=False);center=s[(s.before=='Frozen')&(s.after=='Moments')&(s.session=='ses-26111702')&(s.label==0)].iloc[0];assert (center.n,center.correct_before,center.correct_after)==(50,17,5)
 # Same block resampling plan, paired geometry and recall intervals conditional on fixed reference.
 boots=np.load(OUT/'block_bootstrap_geometry.npz');interval=[]
 for before,after in methods:
  for group in groups(meta):
   a=boots[before+'__'+group];b=boots[after+'__'+group];d=b-a
   for c in range(5):
    idx=groups(meta)[group];idx=idx[y[idx]==c];nb=meta.loc[idx,'block_uid'].nunique()
    for j,measure in enumerate(['standardized_drift','residual_drift','scatter_ratio','recall','mean_margin']):
     v=d[:,c,j];finite=np.isfinite(v);ok=nb>=4 and finite.mean()>=.9;lo,hi=np.quantile(v[finite],[.025,.975]) if ok else (np.nan,np.nan)
     interval.append(dict(before=before,after=after,group=group,label=c,measure=measure,blocks=nb,ci95_low=lo,ci95_high=hi,interval_available=ok))
 pd.DataFrame(interval).to_csv(OUT/'paired_block_intervals.csv',index=False)
 # Descriptive geometry-decoding associations, avoid small sparse cells.
 geometry=pd.read_csv(OUT/'class_geometry.csv');corr=[]
 for key,g in geometry[geometry.group.str.startswith('ses-')&(geometry.n>=10)].groupby('model'):
  for x in ['standardized_drift','residual_drift','scatter_ratio']:
   for outcome in ['recall','scaled_margin']:
    q=g[[x,outcome]].dropna();rho=spearmanr(q[x],q[outcome]).statistic;corr.append(dict(model=key,geometry=x,outcome=outcome,n_cells=len(q),spearman_rho=rho,interpretation='descriptive, dependent class/session cells; not independent inference'))
 pd.DataFrame(corr).to_csv(OUT/'geometry_decoding_associations.csv',index=False)
