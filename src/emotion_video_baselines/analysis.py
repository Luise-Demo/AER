from __future__ import annotations
import json
import hashlib
import joblib
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, cdist
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from .common import save_json,stamp
from .train import task_list,task_id,scores

KEYS=['protocol','fold','model','seed','split']
MEASURES=['accuracy','balanced_accuracy','macro_f1']


def cm_scores(cm):
    cm=np.asarray(cm,dtype=float).reshape(-1,3,3);tp=np.diagonal(cm,axis1=1,axis2=2);true=cm.sum(2);pred=cm.sum(1)
    recall=np.divide(tp,true,out=np.zeros_like(tp),where=true>0)
    f1=np.divide(2*tp,true+pred,out=np.zeros_like(tp),where=true+pred>0)
    return np.column_stack([tp.sum(1)/cm.sum((1,2)),recall.sum(1)/(true>0).sum(1),f1.mean(1)])


class Bootstrap:
    def __init__(self,cfg):self.cfg=cfg;self.cache={}
    def draws(self,groups):
        groups=tuple(sorted(groups));key=groups
        if key not in self.cache:
            # Independent streams for different source/future cohorts; identical
            # draws only when models use the very same observed groups.
            cohort_seed=int.from_bytes(hashlib.sha256('|'.join(groups).encode()).digest()[:8],'little')
            rng=np.random.default_rng(np.random.SeedSequence([self.cfg['bootstrap_seed'],cohort_seed]))
            n=len(groups);self.cache[key]=rng.multinomial(n,np.full(n,1/n),size=self.cfg['bootstrap_replicates'])
        return self.cache[key]
    def distribution(self,p):
        groups=sorted(p.group_id.unique());pos={g:i for i,g in enumerate(groups)};cm=np.zeros((len(groups),9))
        np.add.at(cm,([pos[g] for g in p.group_id],3*p.true_label.to_numpy()+p.predicted_label.to_numpy()),1)
        return cm_scores(self.draws(groups)@cm)
    def seeds(self,p):
        return np.stack([self.distribution(g) for _,g in p.groupby('seed')]).mean(0)


def collect(cfg):
    out=Path(cfg['output_root']);pred=[];fits=[]
    missing=[]
    for task in task_list(cfg):
        folder=out/'fits'/task_id(task)
        if not (folder/'complete.json').exists():missing.append(task_id(task));continue
        pred.append(pd.read_csv(folder/'predictions.csv'));fits.append(json.loads((folder/'complete.json').read_text()))
    if missing:raise RuntimeError(f'{len(missing)} formal fits incomplete: {missing}')
    p=pd.concat(pred,ignore_index=True);p.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(fits).to_csv(out/'fit_summary.csv',index=False)
    return p,pd.DataFrame(fits)


def performance(p,cfg,boot):
    out=Path(cfg['output_root']);rows=[];by_date=[];by_session=[]
    for key,g in p.groupby(KEYS):
        row=dict(zip(KEYS,key));row.update(scores(g.true_label.to_numpy(),g.predicted_label.to_numpy()))
        dist=boot.distribution(g)
        for j,m in enumerate(MEASURES):row[m+'_ci_low'],row[m+'_ci_high']=np.quantile(dist[:,j],[.025,.975])
        row['bootstrap_unit']='connected_logical_group';row['n_groups']=g.group_id.nunique();rows.append(row)
        for field,target in [('date',by_date),('session_id',by_session)]:
            for value,gg in g.groupby(field):
                r=dict(zip(KEYS,key));r[field]=value;r.update(scores(gg.true_label.to_numpy(),gg.predicted_label.to_numpy()))
                r['unstable']=len(gg)<cfg['small_group_n'] or gg.true_label.nunique()<3;target.append(r)
    metrics=pd.DataFrame(rows);metrics.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(by_date).to_csv(out/'per_date_metrics.csv',index=False);pd.DataFrame(by_session).to_csv(out/'per_session_metrics.csv',index=False)
    # A/B direct test metrics; C pooled out-of-fold predictions, once per presentation per seed.
    aggregate=[];summary=[]
    for (protocol,model,split),g in p.groupby(['protocol','model','split']):
        seed_rows=[]
        for seed,gg in g.groupby('seed'):
            assert gg.trial_uid.is_unique
            r=dict(protocol=protocol,model=model,split=split,seed=seed,**scores(gg.true_label.to_numpy(),gg.predicted_label.to_numpy()))
            aggregate.append(r);seed_rows.append(r)
        dist=boot.seeds(g);r=dict(protocol=protocol,model=model,split=split,n=g[g.seed==g.seed.min()].shape[0],n_seeds=len(seed_rows))
        for j,m in enumerate(MEASURES):
            values=[q[m] for q in seed_rows];r[m+'_mean']=np.mean(values);r[m+'_sd']=np.std(values,ddof=1) if len(values)>1 else np.nan
            r[m+'_ci_low'],r[m+'_ci_high']=np.quantile(dist[:,j],[.025,.975])
        summary.append(r)
    pd.DataFrame(aggregate).to_csv(out/'pooled_seed_metrics.csv',index=False)
    summary=pd.DataFrame(summary);summary.to_csv(out/'performance_summary.csv',index=False)
    c=metrics[metrics.protocol=='C'];equal=c.groupby(['model','seed'])[MEASURES].mean().reset_index()
    equal.to_csv(out/'C_equal_session_seed_metrics.csv',index=False)
    delta=[];delta_seed=[]
    for model,g in p[p.protocol=='B'].groupby('model'):
        source=g[g.split=='source_reference'];future=g[g.split=='future']
        dist=(boot.seeds(source)-boot.seeds(future))*100
        for seed,gs in source.groupby('seed'):
            gf=future[future.seed==seed]
            s=scores(gs.true_label.to_numpy(),gs.predicted_label.to_numpy());f=scores(gf.true_label.to_numpy(),gf.predicted_label.to_numpy())
            row=dict(model=model,seed=seed)
            for m in MEASURES:row.update({m+'_source':s[m],m+'_future':f[m],m+'_drop_pp':100*(s[m]-f[m])})
            delta_seed.append(row)
        vals=[r for r in delta_seed if r['model']==model];r=dict(model=model,n_source=len(source)//source.seed.nunique(),n_future=len(future)//future.seed.nunique())
        for j,m in enumerate(MEASURES):
            values=[q[m+'_drop_pp'] for q in vals];r[m+'_drop_pp']=np.mean(values);r[m+'_drop_sd']=np.std(values,ddof=1) if len(values)>1 else np.nan
            r[m+'_ci_low'],r[m+'_ci_high']=np.quantile(dist[:,j],[.025,.975])
        delta.append(r)
    pd.DataFrame(delta_seed).to_csv(out/'B_per_seed_drop.csv',index=False);pd.DataFrame(delta).to_csv(out/'B_performance_drop.csv',index=False)
    pairs=[]
    for (protocol,split),g in p.groupby(['protocol','split']):
        models=sorted(set(g.model)-{'metadata'});n_pairs=len(models)*(len(models)-1)//2
        for a,b in combinations(models,2):
            pa,pb=g[g.model==a],g[g.model==b]
            assert set(pa.trial_uid)==set(pb.trial_uid)
            da,db=boot.seeds(pa),boot.seeds(pb);diff=100*(da[:,2]-db[:,2])
            sa=summary[(summary.protocol==protocol)&(summary.split==split)&(summary.model==a)].iloc[0]
            sb=summary[(summary.protocol==protocol)&(summary.split==split)&(summary.model==b)].iloc[0]
            lo,hi=np.quantile(diff,[.025,.975]);clo,chi=np.quantile(diff,[.025/n_pairs,1-.025/n_pairs])
            pairs.append(dict(protocol=protocol,split=split,model_a=a,model_b=b,macro_f1_difference_pp=100*(sa.macro_f1_mean-sb.macro_f1_mean),
                              ci_low=lo,ci_high=hi,familywise_ci_low=clo,familywise_ci_high=chi,pairs_in_family=n_pairs,
                              evidence_excludes_zero=bool(clo>0 or chi<0),scope='conditional trial-group bootstrap; overlapping C training folds not independent'))
    pd.DataFrame(pairs).to_csv(out/'paired_model_differences.csv',index=False)
    return summary


def mmd(a,b,gamma):
    if len(a)<2 or len(b)<2:return np.nan
    aa=np.exp(-gamma*cdist(a,a,'sqeuclidean'));bb=np.exp(-gamma*cdist(b,b,'sqeuclidean'));ab=np.exp(-gamma*cdist(a,b,'sqeuclidean'))
    return (aa.sum()-np.trace(aa))/(len(a)*(len(a)-1))+(bb.sum()-np.trace(bb))/(len(b)*(len(b)-1))-2*ab.mean()


def drift(p,cfg):
    out=Path(cfg['output_root']);meta=pd.read_csv(out/'presentations.csv');split=pd.read_csv(out/'split_manifest.csv');b=split[split.protocol=='B']
    features=np.load(out/'log_bandpower.npy');train=b[b.split=='train'].row_index.to_numpy();scaler=StandardScaler().fit(features[train])
    z=scaler.transform(features);gamma=1/np.median(pdist(z[train],'sqeuclidean'));source=b[b.split=='source_reference'].row_index.to_numpy();future=b[b.split=='future'].row_index.to_numpy()
    np.savez(out/'drift_train_scaler.npz',mean=scaler.mean_,scale=scaler.scale_,gamma=gamma)
    columns=['duration_seconds','bad_channel_count','rms_uv']+[f'power_{s}_uv2' for s in ['delta','theta','alpha','beta','gamma']]
    domains=[];distances=[]
    for role,g in b.groupby('split'):
        for label,part in [('all',g)]+[(str(l),gg) for l,gg in g.groupby('label')]:
            raw=meta.iloc[part.row_index];row=dict(split=role,label=label,n=len(raw),n_groups=part.group_id.nunique())
            for c in range(3):row[f'label_{c}_proportion']=float((raw.label==c).mean())
            for name in columns:
                values=raw[name].to_numpy();row[name+'_mean']=values.mean();row[name+'_median']=np.median(values);row[name+'_sd']=np.std(values,ddof=1)
            domains.append(row)
    pd.DataFrame(domains).to_csv(out/'domain_descriptives.csv',index=False)
    comparisons=[('source_reference','future',source,future),('train','future',train,future)]
    for date,gg in b[b.split=='future'].groupby('date'):comparisons.append(('source_reference',date,source,gg.row_index.to_numpy()))
    for src,tgt,a,bx in comparisons:
        for label in ['all',0,1,2]:
            ai=a if label=='all' else a[meta.iloc[a].label.to_numpy()==label]
            bi=bx if label=='all' else bx[meta.iloc[bx].label.to_numpy()==label]
            shift=z[bi].mean(0)-z[ai].mean(0)
            distances.append(dict(source=src,target=tgt,label=str(label),n_source=len(ai),n_target=len(bi),
                                  standardized_mean_shift_rms=float(np.sqrt(np.mean(shift**2))),mmd2_unbiased=float(mmd(z[ai],z[bi],gamma)),gamma=gamma))
    pd.DataFrame(distances).to_csv(out/'feature_drift.csv',index=False)
    shift=z[future].mean(0)-z[source].mean(0);names=json.loads((out/'data_audit.json').read_text())['channels'];bands=['delta','theta','alpha','beta','gamma']
    pd.DataFrame([dict(channel=names[c],band=bands[k],standardized_mean_shift=shift[c*5+k],
                       source_log_power_mean=features[source,c*5+k].mean(),future_log_power_mean=features[future,c*5+k].mean()) for c in range(59) for k in range(5)]).to_csv(out/'feature_shift_by_channel_band.csv',index=False)
    # Exact decomposition of marginal mean difference into composition and within-class terms.
    ps=np.array([(meta.iloc[source].label==k).mean() for k in range(3)]);pf=np.array([(meta.iloc[future].label==k).mean() for k in range(3)])
    ms=np.stack([z[source[meta.iloc[source].label.to_numpy()==k]].mean(0) for k in range(3)])
    mf=np.stack([z[future[meta.iloc[future].label.to_numpy()==k]].mean(0) for k in range(3)])
    composition=(pf-ps)@ms;within=np.sum(pf[:,None]*(mf-ms),axis=0)
    np.testing.assert_allclose(shift,composition+within,atol=1e-12)
    save_json(out/'drift_decomposition.json',dict(gamma=gamma,source_class_proportions=ps,future_class_proportions=pf,
       total_shift_rms=np.sqrt(np.mean(shift**2)),composition_component_rms=np.sqrt(np.mean(composition**2)),within_class_component_rms=np.sqrt(np.mean(within**2)),
       note='Vector decomposition exact; component RMS norms do not add. Test labels used only for post-hoc diagnosis.'))
    metadata=meta[['trial_uid','group_id','label','bad_channel_count','rms_uv','date']].copy()
    metadata['distance_train_mean']=np.sqrt(np.mean((z-z[train].mean(0))**2,axis=1))
    class_centroids=np.stack([z[train[meta.iloc[train].label.to_numpy()==k]].mean(0) for k in range(3)])
    metadata['distance_train_class_mean']=np.sqrt(np.mean((z-class_centroids[meta.label.to_numpy()])**2,axis=1))
    associations=[];trial_error=[]
    for (model,role),pp in p[p.protocol=='B'].groupby(['model','split']):
        q=pp.assign(error=(pp.true_label!=pp.predicted_label).astype(float)).groupby('trial_uid').error.mean().reset_index().merge(metadata,on='trial_uid',validate='one_to_one')
        q['model']=model;q['split']=role;trial_error.append(q)
        for feature in ['bad_channel_count','rms_uv','distance_train_mean','distance_train_class_mean']:
            for label,gg in [('all',q)]+[(str(l),v) for l,v in q.groupby('label')]:
                if gg[feature].nunique()>1 and gg.error.nunique()>1:
                    rho,pval=spearmanr(gg[feature],gg.error)
                else:rho,pval=np.nan,np.nan
                associations.append(dict(model=model,split=role,label=label,feature=feature,n=len(gg),spearman_rho=rho,nominal_p=pval,
                                         interpretation='exploratory; repeated groups/date dependence and multiple comparisons; no causal claim'))
    pd.concat(trial_error).to_csv(out/'B_trial_error_features.csv',index=False);pd.DataFrame(associations).to_csv(out/'drift_error_associations.csv',index=False)


def permutation_control(cfg):
    out=Path(cfg['output_root']);s=pd.read_csv(out/'split_manifest.csv');s=s[s.protocol=='A'];train=s[s.split=='train'];val=s[s.split=='val']
    features=np.load(out/'log_bandpower.npy');groups=train.groupby('group_id',sort=True).label.first();rng=np.random.default_rng(cfg['permutation_seed'])
    mapping=pd.Series(rng.permutation(groups.to_numpy()),index=groups.index);yp=train.group_id.map(mapping).to_numpy()
    ti=train.row_index.to_numpy();vi=val.row_index.to_numpy();rows=[];best=-1;selected=None
    for C in cfg['logreg_C']:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=C,solver='lbfgs',max_iter=3000,random_state=0));model.fit(features[ti],yp)
        result=scores(val.label.to_numpy(),model.predict(features[vi]));rows.append(dict(C=C,**result))
        if result['macro_f1']>best:best=result['macro_f1'];selected=model
    pd.DataFrame(rows).to_csv(out/'permutation_development_metrics.csv',index=False)
    mapping.rename('permuted_label').to_csv(out/'permutation_group_labels.csv')
    prob=selected.predict_proba(features[vi]);q=val[['trial_uid','group_id','label']].copy();q['predicted_label']=prob.argmax(1)
    for k in range(3):q[f'prob_{k}']=prob[:,k]
    q.to_csv(out/'permutation_development_predictions.csv',index=False)
    joblib.dump(selected,out/'permutation_development_checkpoint.joblib')
    original=json.loads((out/'fits'/'A_mixed_logreg_seed0'/'complete.json').read_text())
    save_json(out/'permutation_control.json',dict(status='complete',development_only=True,evaluation_split='A validation',seed=cfg['permutation_seed'],
        n_train=len(train),n_val=len(val),permuted_group_count=len(groups),label_change_fraction=float(np.mean(yp!=train.label.to_numpy())),
        best_C=float(selected[-1].C),best_val_macro_f1=best,original_label_val_macro_f1=original['best_val_macro_f1'],
        note='One group-level training-label permutation is a diagnostic, not a calibrated permutation significance test; validation selected C, no test access.'))


def analyze(cfg):
    p,fits=collect(cfg);boot=Bootstrap(cfg);summary=performance(p,cfg,boot);drift(p,cfg);permutation_control(cfg)
    from .report import plots,report
    plots(p,summary,fits,cfg);report(p,summary,fits,cfg)
    save_json(Path(cfg['output_root'])/'analysis_complete.json',dict(status='complete',created_at=stamp(),formal_fits=len(fits),prediction_rows=len(p)))
    from .audit import audit
    audit(cfg)
