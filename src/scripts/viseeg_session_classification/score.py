"""Truth and historical predictions may be read ONLY after all-task blind sealing."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from .common import *

METRICS=['accuracy','balanced_accuracy','macro_f1']
COMPARISONS=[('Moments','Frozen'),('G5','Moments'),('KDstudent','G5'),('KDstudent','E-step'),('KDstudent','E-label')]

def metrics(truth,pred,k):
    truth=np.asarray(truth,dtype=int);pred=np.asarray(pred,dtype=int)
    cm=confusion_matrix(truth,pred,labels=np.arange(k)) if len(truth) else np.zeros((k,k),int)
    counts=cm.sum(1); predicted=cm.sum(0);recall=np.divide(cm.diagonal(),counts,out=np.full(k,np.nan),where=counts>0)
    precision=np.divide(cm.diagonal(),predicted,out=np.zeros(k,dtype=float),where=predicted>0)
    denom=counts+predicted;f1=np.divide(2*cm.diagonal(),denom,out=np.zeros(k,dtype=float),where=denom>0)
    missing=bool((counts==0).any())
    return dict(n=len(truth),missing_classes=missing,small_n=len(truth)<20,class_counts=json.dumps(counts.tolist()),accuracy=float(cm.trace()/cm.sum()) if cm.sum() else np.nan,balanced_accuracy=float(recall.mean()) if not missing else np.nan,macro_f1=float(f1.mean()) if not missing else np.nan,**{f'n_class_{i}':int(counts[i]) for i in range(k)},**{f'recall_{i}':float(recall[i]) for i in range(k)},**{f'precision_{i}':float(precision[i]) for i in range(k)},**{f'f1_{i}':float(f1[i]) if counts[i] else np.nan for i in range(k)},confusion_matrix=json.dumps(cm.tolist()))

def summary(frame,keys):
    valuecols=[v for v in frame if v in METRICS or v.startswith(('recall_','precision_','f1_'))]
    rows=[]
    for identity,g in frame.groupby(keys,dropna=False,sort=False):
        if not isinstance(identity,tuple):identity=(identity,)
        row=dict(zip(keys,identity));row['seed_n']=g.seed.nunique()
        for key in ['n','class_counts','missing_classes','small_n','sessions','n_groups']:
            if key in g:row[key]=g[key].iloc[0]
        for v in valuecols:row[v+'_mean']=g[v].mean();row[v+'_std']=g[v].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)

def check_seal(out):
    seal=read(out/'BLIND_SEAL.json')
    assert seal['all_tasks']==['position5','rotation5','brightness4']
    assert digest(out/'MODEL_LOCK.json')==seal['model_lock_sha256']
    for f,h in seal['files'].items():assert digest(out/f)==h
    return seal

def score(c,out,report):
    seal=check_seal(out);started=now();scorepath=out/'scoring';scorepath.mkdir(exist_ok=True)
    bundle=ROOT/c['bundle'];cross=bundle/'result_report/VISEEG_EEGNet_cross_day'/c['subject']
    # First target-condition read by the experimental pipeline, after verification above.
    truth=pd.read_csv(cross/'all_trial_roles.csv',usecols=['trial_uid','condition_id','subject'])
    assert truth.trial_uid.is_unique and set(truth.subject)=={c['subject']}
    links=pd.read_csv(out/'private/link_map.csv')
    meta=links.merge(truth,on='trial_uid',validate='one_to_one');assert len(meta)==len(links)
    meta.to_csv(scorepath/'conditions_truth_join.csv',index=False)
    session_order=pd.read_csv(out/'session_order.csv');tables=[];allmetrics=[];uidman=[];extra_results=[]
    counts_expected={'position5':[1143,516],'rotation5':[1168,559],'brightness4':[943,447]}
    original_expected={'position5':64,'rotation5':72,'brightness4':52}
    for task,conditions in c['tasks'].items():
        k=len(conditions);taskmeta=meta[meta.condition_id.isin(conditions)].copy()
        taskmeta['true_label']=taskmeta.condition_id.map({cond:i for i,cond in enumerate(conditions)})
        approved=taskmeta[taskmeta.scope.isin(['target','source_paired'])]
        for date,n in zip(c['target_dates'],counts_expected[task]):assert len(approved[(approved.scope=='target')&(approved.date==date)])==n,(task,date)
        uidman.append(approved.assign(task=task))
        for seed in c['seeds']:
            file=out/'blind_predictions'/f'{task}_seed{seed}.csv';blind=pd.read_csv(file)
            assert not blind.duplicated(['method','anonymous_uid']).any()
            fullset=set(meta[meta.scope.isin(['target','source_paired'])].anonymous_uid)
            assert set(blind.method)==set(METHODS)
            for method,g in blind.groupby('method'):assert set(g.anonymous_uid)==fullset
            joined=blind.merge(approved,on='anonymous_uid',validate='many_to_one')
            assert len(joined)==len(approved)*len(METHODS)
            probabilities=joined[[f'probability_{i}' for i in range(k)]].to_numpy();logits=joined[[f'logit_{i}' for i in range(k)]].to_numpy()
            ex=np.exp(logits-logits.max(1,keepdims=True));ex/=ex.sum(1,keepdims=True)
            np.testing.assert_allclose(probabilities.sum(1),1,atol=2e-6);np.testing.assert_allclose(probabilities,ex,atol=2e-6)
            assert np.array_equal(probabilities.argmax(1),joined.predicted_label)
            tables.append(joined)
            for method,g in joined.groupby('method',sort=False):
                for date in [c['source_date'],*c['target_dates']]:
                    q=g[g.date==date];level='source_paired' if date==c['source_date'] else 'target_date'
                    allmetrics.append(dict(task=task,seed=seed,method=method,level=level,date=date,session='',sessions=';'.join(sorted(q.session.unique())),n_groups=q.trial_uid.nunique(),**metrics(q.true_label,q.predicted_label,k)))
                q=g[g.scope=='target']
                allmetrics.append(dict(task=task,seed=seed,method=method,level='target_pooled',date='',session='',sessions=';'.join(sorted(q.session.unique())),n_groups=q.trial_uid.nunique(),**metrics(q.true_label,q.predicted_label,k)))
                # Include empty and missing-class sessions with their n and explicit NA.
                for r in session_order.itertuples(index=False):
                    q=g[g.session==r.session]
                    allmetrics.append(dict(task=task,seed=seed,method=method,level='source_session' if r.source else 'target_session',date=r.date,session=r.session,sessions=r.session,n_groups=q.trial_uid.nunique(),**metrics(q.true_label,q.predicted_label,k)))
            exfile=out/'blind_predictions'/f'{task}_seed{seed}_Frozen_extra.csv'
            ext=pd.read_csv(exfile).merge(taskmeta[taskmeta.scope=='source_extra'],on='anonymous_uid',validate='one_to_one')
            original=pd.concat([joined[(joined.method=='Frozen')&(joined.scope=='source_paired')],ext],ignore_index=True)
            assert len(original)==original_expected[task] and original.trial_uid.is_unique
            original['evaluation']='Frozen_original_source_test';extra_results.append(original)
            allmetrics.append(dict(task=task,seed=seed,method='Frozen',level='source_original_extra_reference',date=c['source_date'],session='',sessions=';'.join(sorted(original.session.unique())),n_groups=len(original),**metrics(original.true_label,original.predicted_label,k)))
    predictions=pd.concat(tables,ignore_index=True);predictions.to_csv(scorepath/'predictions.csv',index=False)
    pd.concat(extra_results,ignore_index=True).to_csv(scorepath/'Frozen_original_source_predictions.csv',index=False)
    manifest=pd.concat(uidman,ignore_index=True);manifest.to_csv(scorepath/'scoring_uid_manifest.csv',index=False)
    metricframe=pd.DataFrame(allmetrics)
    equal=[]
    for (task,seed,method),g in metricframe[metricframe.level=='target_date'].groupby(['task','seed','method']):
        assert len(g)==2
        equal.append(dict(task=task,seed=seed,method=method,level='target_date_equal',date='',session='',n=g.n.sum(),n_groups=g.n_groups.sum(),missing_classes=g.missing_classes.any(),small_n=False,**{v:g[v].mean() for v in METRICS}))
    metricframe=pd.concat([metricframe,pd.DataFrame(equal)],ignore_index=True)
    metricframe.to_csv(scorepath/'metrics.csv',index=False)
    daily=metricframe[metricframe.level.isin(['source_paired','target_date'])];sessions=metricframe[metricframe.level.isin(['source_session','target_session'])]
    daily.to_csv(scorepath/'per_date_metrics.csv',index=False);sessions.to_csv(scorepath/'per_session_metrics.csv',index=False)
    overall=metricframe[metricframe.level.isin(['source_paired','source_original_extra_reference','target_pooled','target_date_equal'])]
    overall.to_csv(scorepath/'overall_metrics.csv',index=False)
    summary(daily,['task','method','level','date']).to_csv(scorepath/'per_date_summary.csv',index=False)
    summary(sessions,['task','method','level','date','session']).to_csv(scorepath/'per_session_summary.csv',index=False)
    summary(overall,['task','method','level']).to_csv(scorepath/'overall_summary.csv',index=False)
    cmrows=[]
    for r in metricframe[metricframe.level!='target_date_equal'].itertuples(index=False):
        for i,row in enumerate(json.loads(r.confusion_matrix)):
            for j,n in enumerate(row):cmrows.append(dict(task=r.task,seed=r.seed,method=r.method,level=r.level,date=r.date,session=r.session,true_label=i,predicted_label=j,count=n))
    pd.DataFrame(cmrows).to_csv(scorepath/'confusion_matrices.csv',index=False)
    pairrows=[];key=['task','seed','level','date','session']
    valid=metricframe[metricframe.level!='source_original_extra_reference'].fillna({'date':'','session':''})
    for a,b in COMPARISONS:
        merge=valid[valid.method==a].merge(valid[valid.method==b],on=key,suffixes=('_a','_b'),validate='one_to_one')
        for r in merge.to_dict('records'):
            assert r['n_a']==r['n_b']
            item={k:r[k] for k in key};item.update(comparison=a+' - '+b,n=r['n_a'])
            for v in METRICS+[f'recall_{i}' for i in range(5)]:item[v]=100*(r.get(v+'_a',np.nan)-r.get(v+'_b',np.nan))
            pairrows.append(item)
    pairs=pd.DataFrame(pairrows);pairs.to_csv(scorepath/'paired_differences.csv',index=False)
    summary(pairs,['task','level','date','session','comparison']).to_csv(scorepath/'paired_summary.csv',index=False)
    decline=[]
    for task in c['tasks']:
        for seed in c['seeds']:
            g=metricframe[(metricframe.task==task)&(metricframe.seed==seed)&(metricframe.method=='Frozen')]
            src=g[g.level=='source_paired'].iloc[0]
            for date in c['target_dates']:
                target=g[(g.level=='target_date')&(g.date==date)].iloc[0]
                decline.append(dict(task=task,seed=seed,date=date,**{v:100*(src[v]-target[v]) for v in METRICS}))
    pd.DataFrame(decline).to_csv(scorepath/'Frozen_source_to_target_decline.csv',index=False)
    classrows=[]
    for r in pairs[pairs.level=='target_date'].to_dict('records'):
        k=len(c['tasks'][r['task']])
        for i in range(k):classrows.append({key:r[key] for key in ['task','seed','date','comparison']}|dict(class_index=i,condition=c['tasks'][r['task']][i],recall_difference_pp=r[f'recall_{i}'],BA_contribution_pp=r[f'recall_{i}']/k))
    pd.DataFrame(classrows).to_csv(scorepath/'class_contributions.csv',index=False)
    historical=[]
    for task,conditions in c['tasks'].items():
        for filename,scope in [('test_predictions.csv','source_original'),('later_predictions.csv','target')]:
            old=pd.read_csv(cross/task/filename);assert old.trial_uid.is_unique
            if scope=='source_original':selected=old.copy()
            else:
                ids=manifest[(manifest.task==task)&(manifest.scope=='target')].trial_uid
                selected=old[old.trial_uid.isin(ids)].copy();assert set(selected.trial_uid)==set(ids)
            assert np.array_equal(selected.label,selected.condition_id.map({cond:i for i,cond in enumerate(conditions)}))
            for date,g in selected.groupby('date'):
                historical.append(dict(task=task,date=date,scope=scope,method='historical_EEGNet',**metrics(g.label,g.predicted,len(conditions))))
    hist=pd.DataFrame(historical);hist.to_csv(scorepath/'historical_EEGNet_check.csv',index=False)
    pos=hist[hist.task=='position5'].set_index('date')
    assert pos.loc[c['source_date'],'n']==64 and abs(pos.loc[c['source_date'],'accuracy']-.625)<1e-10
    assert abs(pos.loc['2026-11-11','accuracy']-.3858)<.0001 and abs(pos.loc['2026-11-17','accuracy']-.4787)<.0001
    write(out/'SCORING_RECEIPT.json',dict(started=started,completed=now(),blind_sealed_at=seal['sealed_at'],seal_sha256=digest(out/'BLIND_SEAL.json'),truth_sha256=digest(cross/'all_trial_roles.csv'),predictions_sha256=digest(scorepath/'predictions.csv'),all_task_counts_match=True,UID_joins_and_probability_checks=True,n_scored_predictions=len(predictions),n_metric_rows=len(metricframe),historical_position_accuracy=pos.accuracy.to_dict()))
    print('SCORING COMPLETE',len(predictions),'predictions',len(metricframe),'metric rows',flush=True)

def verify(c,out,report):
    from .model import Classifier,G5Classifier,basis_state
    seal=check_seal(out);rows=pd.read_csv(out/'scoring/predictions.csv');table=pd.read_csv(out/'scoring/metrics.csv')
    audited=0
    for r in table[table.level.isin(['source_paired','target_date','target_pooled','source_session','target_session'])].itertuples(index=False):
        q=rows[(rows.task==r.task)&(rows.seed==r.seed)&(rows.method==r.method)]
        if r.level=='target_pooled':q=q[q.scope=='target']
        elif r.level in ('source_session','target_session'):q=q[q.session==r.session]
        else:q=q[q.date==r.date]
        truth=q.true_label.to_numpy();pred=q.predicted_label.to_numpy();k=len(c['tasks'][r.task]);cm=confusion_matrix(truth,pred,labels=np.arange(k)) if len(q) else np.zeros((k,k),int)
        assert np.array_equal(cm,np.asarray(json.loads(r.confusion_matrix))) and len(q)==r.n
        if len(q):assert abs(accuracy_score(truth,pred)-r.accuracy)<1e-12
        if len(set(truth))==k:assert abs(f1_score(truth,pred,labels=np.arange(k),average='macro',zero_division=0)-r.macro_f1)<1e-12
        else:assert pd.isna(r.balanced_accuracy) and pd.isna(r.macro_f1)
        audited+=1
    model_lock=read(out/'MODEL_LOCK.json');checkpoints=0
    for task in c['tasks']:
        for seed in c['seeds']:
            p=out/'training'/task/f'seed{seed}';base=load_checkpoint(p/'base/selected.pt')['model'];g5=load_checkpoint(p/'g5/selected.pt')['model']
            assert tensor_hash(base)==tensor_hash({n[5:]:v for n,v in g5.items() if n.startswith('base.')})
            basis={n:v for n,v in g5.items() if not n.startswith(('base.','qx.','qz.','head.'))}
            for item in [i for i in model_lock['models'] if i['task']==task and i['seed']==seed]:
                assert digest(out/item['path'])==item['sha256'];state=load_checkpoint(out/item['path'])['model'];checkpoints+=1
                if item['method'] not in ('Frozen','Moments'):
                    assert tensor_hash(base)==tensor_hash({n[5:]:v for n,v in state.items() if n.startswith('base.')})
                if item['method'] in ('KDstudent','E-step','E-label'):assert tensor_hash(basis)==tensor_hash({n:v for n,v in state.items() if not n.startswith(('base.','qx.','qz.','head.'))})
            match=read(p/'exposure_matching.json');assert match['difference']==0
    # Replay three target queries per task/seed/method using only sealed blind inputs.
    x=np.load(out/'blind_input/eeg_uv.npy',mmap_mode='r');idx=pd.read_csv(out/'blind_input/index.csv').set_index('anonymous_uid');refraw=torch.tensor(np.load(out/'blind_input/reference_uv.npy'))
    norm=np.load(out/'blind_input/deployment_normalization.npz');max_error=0.;replayed=0
    for item in model_lock['models']:
        task=item['task'];seed=item['seed'];method=item['method'];k=len(c['tasks'][task]);mean=torch.tensor(norm[task+'_mean']);std=torch.tensor(norm[task+'_std'])
        base=Classifier(k);m=base if method in ('Frozen','Moments') else G5Classifier(base,mean,std)
        m.load_state_dict(load_checkpoint(out/item['path'])['model']);m.eval();m.requires_grad_(False)
        q=rows[(rows.task==task)&(rows.seed==seed)&(rows.method==method)&(rows.scope=='target')]
        q=q.iloc[[0,len(q)//2,len(q)-1]]
        with torch.no_grad():
            if method not in ('Frozen','Moments'):
                rm,rs,_=moments_np(refraw.numpy(),c['std_floor_uv']);ref=m.features(refraw,torch.tensor(rm),torch.tensor(rs))
            for r in q.itertuples(index=False):
                entry=idx.loc[r.anonymous_uid];g=idx[(idx.anonymous_session==entry.anonymous_session)&idx.prefix];prefix=np.array(x[g.array_index.to_numpy()]);cm,cs,_=moments_np(prefix,c['std_floor_uv']);raw=torch.tensor(np.array(x[[entry.array_index]]));cm=torch.tensor(cm);cs=torch.tensor(cs)
                if method=='Frozen':logit=m((raw-mean)/std)
                elif method=='Moments':logit=m((raw-cm)/cs)
                else:
                    ctx=m.features(torch.tensor(prefix),cm,cs);logit=m(raw,ctx,m.code(ref,ctx))
                expected=np.array([getattr(r,f'logit_{i}') for i in range(k)])
                actual=logit.numpy()[0];np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=2e-4)
                max_error=max(max_error,float(abs(actual-expected).max()));replayed+=1
    write(out/'COMPLETION_AUDIT.json',dict(completed=now(),all_pass=True,metric_rows_independently_recomputed=audited,selected_checkpoint_references_verified=checkpoints,CPU_replayed_predictions=replayed,max_CPU_GPU_logit_difference=max_error,base_weights_shared_and_frozen=True,student_bases_frozen=True,exposure_match_exact=True,blind_files_sealed_and_unchanged=True,source_only_smoke='completed, not a test result',formal_tasks=list(c['tasks']),formal_seeds=c['seeds'],formal_methods=METHODS,uncompleted=[]))
    print('VERIFIED',audited,checkpoints,replayed,max_error,flush=True)
