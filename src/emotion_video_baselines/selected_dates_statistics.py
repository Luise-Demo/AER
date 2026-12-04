"""Presentation-level metrics and paired source contrasts, with explicit NA."""
from __future__ import annotations
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix
from .common import save_json,digest,stamp

PROPORTIONS=['accuracy','balanced_accuracy','macro_f1','negative_recall','neutral_recall','positive_recall','positive_precision',
             'positive_fpr','negative_fpr','predicted_fraction0','predicted_fraction1','predicted_fraction2']
COUNTS=['positive_tp','positive_fp','negative_tp','negative_fp','predicted_n0','predicted_n1','predicted_n2']
METRICS=PROPORTIONS+COUNTS+['negative_bias_pp','abs_negative_bias_pp']
PRIMARY=['macro_f1','abs_negative_bias_pp','positive_recall']


def from_confusion(cm):
    cm=np.asarray(cm,dtype=float);n=cm.sum();support=cm.sum(1);predicted=cm.sum(0);tp=np.diag(cm)
    assert n>0
    rec=np.divide(tp,support,out=np.full(3,np.nan),where=support>0)
    f1=np.divide(2*tp,support+predicted,out=np.zeros(3),where=support+predicted>0)
    nfp=predicted[0]-tp[0];pfp=predicted[2]-tp[2];bias=100*(predicted[0]/n-support[0]/n)
    return dict(accuracy=float(tp.sum()/n),balanced_accuracy=float(np.nanmean(rec)),macro_f1=float(f1.mean()),
        negative_recall=rec[0],neutral_recall=rec[1],positive_recall=rec[2],
        positive_precision=tp[2]/predicted[2] if predicted[2]>0 else np.nan,
        positive_tp=tp[2],positive_fp=pfp,positive_fpr=pfp/(n-support[2]) if n>support[2] else np.nan,
        negative_tp=tp[0],negative_fp=nfp,negative_fpr=nfp/(n-support[0]) if n>support[0] else np.nan,
        **{f'predicted_n{c}':predicted[c] for c in range(3)},**{f'predicted_fraction{c}':predicted[c]/n for c in range(3)},
        negative_bias_pp=bias,abs_negative_bias_pp=abs(bias))


def metrics(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=int)
    cm=np.bincount(3*y+p,minlength=9).reshape(3,3)
    return from_confusion(cm)


def mean_sd(a):
    a=np.asarray(a,dtype=float);a=a[np.isfinite(a)]
    return (float(a.mean()) if len(a) else np.nan,float(a.std(ddof=1)) if len(a)>=2 else np.nan,int(len(a)))


def meta(p):
    unique=p.drop_duplicates('trial_uid')
    return dict(n=len(unique),n_groups=unique.group_id.nunique(),n0=int((unique.true_label==0).sum()),
        n1=int((unique.true_label==1).sum()),n2=int((unique.true_label==2).sum()),
        dates=';'.join(sorted(unique.date.unique())),sessions=';'.join(map(str,sorted(unique.session_id.unique()))),
        small_n=len(unique)<20,missing_classes=';'.join(str(c) for c in range(3) if not (unique.true_label==c).any()))


def summarize_metrics(pred,cfg,out):
    from .selected_dates import verify_predictions
    rows=[];cm_rows=[]
    for scope,rule in cfg['test_scopes'].items():
        part=pd.read_csv(out/f'test_{scope}_manifest.csv')
        for (source,inp),allp in pred.groupby(['source','input']):
            if source not in rule['source_models']:continue
            p=allp[allp.trial_uid.isin(part.trial_uid)];verify_predictions(p,part)
            for key,g in [('all',p)]+list(p.groupby('date',sort=True)):
                metadata=meta(g);granularity='overall' if key=='all' else 'date'
                for seed,h in g.groupby('seed'):
                    rows.append(dict(scope=scope,source=source,input=inp,granularity=granularity,date=key,seed=seed,**metadata,**metrics(h.true_label,h.predicted_label)))
                    cm=confusion_matrix(h.true_label,h.predicted_label,labels=[0,1,2])
                    for y in range(3):
                        for yp in range(3):cm_rows.append(dict(scope=scope,source=source,input=inp,granularity=granularity,date=key,seed=seed,true_label=y,predicted_label=yp,count=int(cm[y,yp])))
    seed=pd.DataFrame(rows);summary=[]
    keys=['scope','source','input','granularity','date']
    for values,g in seed.groupby(keys,sort=True):
        r=dict(zip(keys,values));r.update({k:g.iloc[0][k] for k in ['n','n_groups','n0','n1','n2','dates','sessions','small_n','missing_classes']})
        for metric in METRICS:
            avg,sd,valid=mean_sd(g[metric]);r.update({metric+'_mean':avg,metric+'_std':sd,metric+'_valid_seed_n':valid})
        summary.append(r)
    summary=pd.DataFrame(summary);seed.to_csv(out/'per_seed_metrics.csv',index=False)
    seed[seed.granularity=='overall'].to_csv(out/'overall_seed_metrics.csv',index=False);seed[seed.granularity=='date'].to_csv(out/'per_date_seed_metrics.csv',index=False)
    summary[summary.granularity=='overall'].to_csv(out/'overall_metrics.csv',index=False);summary[summary.granularity=='date'].to_csv(out/'per_date_metrics.csv',index=False)
    summary[(summary.granularity=='date')&(summary.scope=='other_dates')].to_csv(out/'selected_three_dates_daily_metrics.csv',index=False)
    pd.DataFrame(cm_rows).to_csv(out/'confusion_matrices.csv',index=False)
    return seed,summary


def paired_predictions(pred,cfg,out):
    part=pd.read_csv(out/'test_common_future_manifest.csv');q=pred[pred.trial_uid.isin(part.trial_uid)]
    keys=['trial_uid','input','seed'];identity=['group_id','logical_trial_id','video_id','session_id','date','true_label']
    pair=None
    for source in ['A','B','C']:
        p=q[q.source==source][keys+identity+['predicted_label']+[f'prob_{c}' for c in range(3)]].copy()
        assert len(p)==393*6 and not p.duplicated(keys).any()
        p=p.rename(columns={k:f'{k}_{source}' for k in identity+['predicted_label']+[f'prob_{c}' for c in range(3)]})
        if pair is None:pair=p
        else:
            pair=pair.merge(p,on=keys,how='outer',validate='one_to_one',indicator=True);assert (pair._merge=='both').all();pair=pair.drop(columns='_merge')
    for key in identity:
        assert (pair[key+'_A']==pair[key+'_B']).all() and (pair[key+'_A']==pair[key+'_C']).all()
        pair[key]=pair[key+'_A'];pair=pair.drop(columns=[key+'_'+s for s in ['A','B','C']])
    for source in ['A','B','C']:pair['correct_'+source]=pair['predicted_label_'+source]==pair.true_label
    pair.to_csv(out/'common_future_paired_predictions.csv',index=False)
    strict=pd.read_csv(out/'test_unseen_session_future_manifest.csv');pair[pair.trial_uid.isin(strict.trial_uid)].to_csv(out/'unseen_session_future_paired_predictions.csv',index=False)
    save_json(out/'pairing_checks.json',dict(status='passed',outer_joins=True,all_metadata_match=True,keys=keys,n_rows=len(pair),n_presentations=393,conditions=6,seed_count=3,no_unmatched_records=True))
    return pair


def source_contrasts(pair,out):
    rows=[]
    future_dates=sorted(pair.date.unique())
    subsets=[('common_future','none',pair),('unseen_session_future','2026-11-09',pair[pair.date!='2026-11-09'])]
    subsets += [('leave_one_date_out',date,pair[pair.date!=date]) for date in future_dates]
    for scope,omitted,q in subsets:
        for (inp,seed),p in q.groupby(['input','seed']):
            a=metrics(p.true_label,p.predicted_label_A);b=metrics(p.true_label,p.predicted_label_B)
            for m in METRICS:
                scale=100 if m in PROPORTIONS else 1
                rows.append(dict(scope=scope,omitted_date=omitted,input=inp,seed=seed,metric=m,
                    A_value=a[m],B_value=b[m],delta=(a[m]-b[m])*scale,unit='pp' if m in PROPORTIONS or m.endswith('_pp') else 'count',
                    n=len(p),n_groups=p.group_id.nunique()))
    seed=pd.DataFrame(rows);summary=[];keys=['scope','omitted_date','input','metric','unit']
    for vals,g in seed.groupby(keys,sort=True):
        mean,sd,valid=mean_sd(g.delta);r=dict(zip(keys,vals));r.update(delta_mean=mean,delta_std=sd,valid_seed_n=valid,n=int(g.n.iloc[0]),n_groups=int(g.n_groups.iloc[0]));summary.append(r)
    summary=pd.DataFrame(summary);seed.to_csv(out/'paired_differences_per_seed.csv',index=False);summary.to_csv(out/'paired_differences_summary.csv',index=False)
    seed[seed.scope=='leave_one_date_out'].to_csv(out/'leave_one_date_out_seed.csv',index=False);summary[summary.scope=='leave_one_date_out'].to_csv(out/'leave_one_date_out_summary.csv',index=False)
    return seed,summary


def bootstrap(pair,cfg,out):
    p=pair[pair.input=='fulltrial'];groups=sorted(p.group_id.unique());ng=len(groups);assert ng==390
    group_to_index={g:i for i,g in enumerate(groups)};cube=np.zeros((3,2,ng,3,3),dtype=np.int64)
    for seed,g in p.groupby('seed'):
        ix=g.group_id.map(group_to_index).to_numpy();y=g.true_label.to_numpy()
        for i,source in enumerate(['A','B']):np.add.at(cube[seed,i],(ix,y,g['predicted_label_'+source].to_numpy()),1)
    rng=np.random.default_rng(cfg['bootstrap_seed']);weights=np.zeros((cfg['bootstrap_replicates'],ng),dtype=np.int16);rows=[]
    for rep in range(cfg['bootstrap_replicates']):
        w=np.bincount(rng.integers(ng,size=ng),minlength=ng);weights[rep]=w;cm=np.einsum('g,scgij->scij',w,cube)
        row=dict(replicate=rep,n_presentations=int(cm[0,0].sum()));effects=[]
        for seed in range(3):
            a=from_confusion(cm[seed,0]);b=from_confusion(cm[seed,1]);delta=[]
            for m in PRIMARY:
                scale=100 if m in PROPORTIONS else 1;diff=(a[m]-b[m])*scale
                row[f'seed{seed}_A_{m}']=a[m];row[f'seed{seed}_B_{m}']=b[m];row[f'seed{seed}_delta_{m}']=diff;delta.append(diff)
            effects.append(delta)
        for m,value in zip(PRIMARY,np.mean(effects,axis=0)):row['delta_'+m]=value
        rows.append(row)
    raw=pd.DataFrame(rows);assert np.isfinite(raw.to_numpy()).all();raw.to_csv(out/'bootstrap_replicates.csv',index=False)
    np.savez_compressed(out/'bootstrap_group_weights.npz',group_ids=np.asarray(groups,dtype=str),weights=weights)
    intervals=[]
    for m in PRIMARY:
        lo,hi=np.quantile(raw['delta_'+m],[.025,.975],method='linear');point=[]
        for _,g in p.groupby('seed'):
            a=metrics(g.true_label,g.predicted_label_A);b=metrics(g.true_label,g.predicted_label_B);point.append((a[m]-b[m])*(100 if m in PROPORTIONS else 1))
        intervals.append(dict(metric=m,delta_mean_pp=np.mean(point),ci_lower_pp=lo,ci_upper_pp=hi,seed_std_pp=np.std(point,ddof=1)))
    intervals=pd.DataFrame(intervals);intervals.to_csv(out/'bootstrap_intervals.csv',index=False)
    save_json(out/'bootstrap_parameters.json',dict(scope='common_future',input='fulltrial',contrast='A-B',metrics=PRIMARY,seed=cfg['bootstrap_seed'],replicates=cfg['bootstrap_replicates'],groups=ng,group_draws_per_replicate=ng,
        sampling='uniform connected groups with replacement, all their presentations and multiplicities; shared weights across sources and all3seeds',
        statistic='mean seedwise differences, each metric recomputed from weighted confusion, including signed g then abs(g)',quantiles=[.025,.975],quantile_method='linear',delta_units='percentage points',
        min_presentations=int(raw.n_presentations.min()),max_presentations=int(raw.n_presentations.max()),
        uncertainty='individual/marginal intervals conditional on current test data and fixed trained models; no historical date-selection correction; no new-subject/date/retraining guarantee',weights_sha256=digest(out/'bootstrap_group_weights.npz')))
    return intervals


def audit_statistics(cfg):
    out=Path(cfg['output_root']);pred=pd.read_csv(out/'predictions.csv');seed=pd.read_csv(out/'per_seed_metrics.csv');verified=0
    for r in seed.itertuples():
        allowed=pd.read_csv(out/f'test_{r.scope}_manifest.csv').trial_uid
        p=pred[(pred.source==r.source)&(pred.input==r.input)&(pred.seed==r.seed)&pred.trial_uid.isin(allowed)]
        if r.granularity=='date':p=p[p.date==r.date]
        assert len(p)==r.n
        y=p.true_label.to_numpy();yp=p.predicted_label.to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');independent=[accuracy_score(y,yp),balanced_accuracy_score(y,yp),f1_score(y,yp,labels=[0,1,2],average='macro',zero_division=0)]
        np.testing.assert_allclose([r.accuracy,r.balanced_accuracy,r.macro_f1],independent,atol=1e-14,rtol=0)
        bias=100*((yp==0).mean()-(y==0).mean());assert abs(bias-r.negative_bias_pp)<1e-12 and abs(abs(bias)-r.abs_negative_bias_pp)<1e-12
        np.testing.assert_allclose(r.positive_recall,((yp[y==2]==2).mean() if (y==2).any() else np.nan),atol=1e-14,rtol=0,equal_nan=True)
        np.testing.assert_allclose(r.positive_precision,((y[yp==2]==2).mean() if (yp==2).any() else np.nan),atol=1e-14,rtol=0,equal_nan=True)
        assert r.negative_fp==int(((y!=0)&(yp==0)).sum()) and r.positive_fp==int(((y!=2)&(yp==2)).sum())
        verified+=1
    for name in ['overall_metrics.csv','per_date_metrics.csv']:
        summary=pd.read_csv(out/name)
        for r in summary.itertuples():
            p=seed[(seed.scope==r.scope)&(seed.source==r.source)&(seed.input==r.input)&(seed.granularity==r.granularity)&(seed.date==r.date)]
            assert len(p)==3
            for m in METRICS:
                mean,sd,n=mean_sd(p[m]);np.testing.assert_allclose([getattr(r,m+'_mean'),getattr(r,m+'_std')],[mean,sd],atol=1e-12,rtol=0,equal_nan=True);assert getattr(r,m+'_valid_seed_n')==n
    pair=pd.read_csv(out/'common_future_paired_predictions.csv');raw=pd.read_csv(out/'bootstrap_replicates.csv');saved=np.load(out/'bootstrap_group_weights.npz')
    assert saved['weights'].shape==(2000,390) and (saved['weights'].sum(1)==390).all()
    group_lookup={g:i for i,g in enumerate(saved['group_ids'])}
    for rep in [0,1,27,999,1999]:
        values=[]
        for s,g in pair[pair.input=='fulltrial'].groupby('seed'):
            w=saved['weights'][rep,g.group_id.map(group_lookup).to_numpy()];v=[]
            assert w.sum()==raw.loc[rep,'n_presentations']
            for source in ['A','B']:
                y=g.true_label.to_numpy();yp=g['predicted_label_'+source].to_numpy()
                mf=f1_score(y,yp,labels=[0,1,2],average='macro',zero_division=0,sample_weight=w)
                absbias=abs(100*(np.average(yp==0,weights=w)-np.average(y==0,weights=w)))
                pr=np.average((yp==2)[y==2],weights=w[y==2]);v.append(np.array([100*mf,absbias,100*pr]))
            values.append(v[0]-v[1])
        np.testing.assert_allclose(np.mean(values,axis=0),raw.loc[rep,['delta_'+m for m in PRIMARY]].to_numpy(dtype=float),atol=1e-12,rtol=0)
    return dict(independent_metric_rows=verified,bootstrap_independent_replays=5,summary_na_sd_checks='passed',abs_g_recomputed_inside_bootstrap=True)
