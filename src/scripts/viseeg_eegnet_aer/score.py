import json
import numpy as np
import pandas as pd
from .common import *
from src.scripts.viseeg_session_classification.score import metrics
PAIRS=[('Expanded_EEGNet','Frozen'),('S1_train12_1221','Frozen'),('S1_train12_1221','Moments'),('S1_train12_1221','S1_static12_1221'),('S1_train12_1221','S1_source5_454'),('S1_train12_454matched','S1_source5_454'),('S2_input_pointwise_common','S2_input_continue_common'),('S2_input_pointwise_fixed200','S2_input_continue_fixed200'),('S2_input_pointwise_independent','S2_input_continue_independent'),('S2_input_pointwise_common','S1_train12_1221'),('S2_input_continue_common','S1_train12_1221'),('S1_train12_1221_mean_code','S1_train12_1221'),('S2_input_pointwise_common_mean_code','S2_input_pointwise_common')]
M=['accuracy','balanced_accuracy','macro_f1']+[f'recall_{i}' for i in range(5)]
def seal_check():
 seal=read(OUT/'BLIND_SEAL.json');assert digest(OUT/'MODEL_LOCK.json')==seal['model_lock_sha256']
 for p,h in seal['files'].items():assert digest(OUT/p)==h
 return seal
def summarize(frame,keys):
 records=[]
 for names,g in frame.groupby(keys,dropna=False,sort=False):
  if not isinstance(names,tuple):names=(names,)
  row=dict(zip(keys,names));row.update(n=int(g.n.iloc[0]),replicates=len(g),seed_type='deterministic historical base' if len(g)==1 else 'adapter or new model seeds')
  for col in M:row[col+'_mean']=g[col].mean();row[col+'_std']=g[col].std(ddof=1)
  if 'class_counts' in g:row['class_counts']=g.class_counts.iloc[0]
  records.append(row)
 return pd.DataFrame(records)
def score():
 seal=seal_check();started=now();folder=OUT/'scoring';folder.mkdir(exist_ok=True)
 # Final condition truth is first read here, after ALL predictions and choices are sealed.
 truth=pd.read_csv(CROSS.parent/'all_trial_roles.csv',usecols=['trial_uid','condition_id']);meta=pd.read_csv(OUT/'private/link_map.csv').merge(truth,on='trial_uid',validate='one_to_one');routing=pd.read_csv(OUT/'blind/index.csv')[['anonymous_uid','scope']];meta=meta.merge(routing,on='anonymous_uid',validate='one_to_one')
 meta=meta[(meta.scope!='none')&meta.condition_id.isin([f'C0{i}' for i in range(1,6)])].copy();meta['label']=meta.condition_id.str[1:].astype(int)-1
 assert meta.groupby('scope').size().to_dict()=={'final_test':516,'source_paired':60,'validation':376}
 assert meta[meta.scope=='final_test'].groupby('session').size().tolist()==[294,222]
 meta.to_csv(folder/'scoring_uids.csv',index=False);frames=[];records=[]
 for path in (OUT/'blind_predictions').glob('*_seed*.csv'):
  pred=pd.read_csv(path);g=pred.merge(meta,on='anonymous_uid',validate='one_to_one');assert len(g)==952
  p=g[[f'p_{i}' for i in range(5)]].to_numpy();l=g[[f'logit_{i}' for i in range(5)]].to_numpy();expected=np.exp(l-l.max(1,keepdims=True));expected/=expected.sum(1,keepdims=True);np.testing.assert_allclose(p,expected,atol=2e-6);np.testing.assert_allclose(p.sum(1),1,atol=2e-6);assert np.array_equal(g.predicted,p.argmax(1));frames.append(g)
  method=g.method.iloc[0];seed=int(g.seed.iloc[0])
  for scope,q in g.groupby('scope'):
   records.append(dict(method=method,seed=seed,scope=scope,session='pooled',**metrics(q.label,q.predicted,5)))
   for session,part in q.groupby('session'):records.append(dict(method=method,seed=seed,scope=scope,session=session,**metrics(part.label,part.predicted,5)))
  q=g[g.scope=='final_test'];parts=[metrics(v.label,v.predicted,5) for _,v in q.groupby('session')];records.append(dict(method=method,seed=seed,scope='final_test',session='session_equal',n=len(q),class_counts=json.dumps(q.label.value_counts().reindex(range(5)).tolist()),**{col:float(np.mean([part[col] for part in parts])) for col in M}))
 predictions=pd.concat(frames,ignore_index=True);predictions.to_csv(folder/'predictions.csv',index=False);df=pd.DataFrame(records);df.to_csv(folder/'metrics.csv',index=False);summarize(df,['method','scope','session']).to_csv(folder/'summary.csv',index=False)
 df[df.session!='pooled'].to_csv(folder/'per_session_metrics.csv',index=False);df[df.session=='pooled'].to_csv(folder/'per_date_metrics.csv',index=False)
 comparisons=[]
 for a,b in PAIRS:
  for seed in range(3):
   left=df[(df.method==a)&(df.seed==seed)];right=df[(df.method==b)&(df.seed==(-1 if b in ['Frozen','Moments'] else seed))]
   merged=left.merge(right,on=['scope','session'],suffixes=('_a','_b'),validate='one_to_one')
   for r in merged.to_dict('records'):
    assert r['n_a']==r['n_b'];comparisons.append(dict(comparison=a+' - '+b,seed=seed,scope=r['scope'],session=r['session'],n=r['n_a'],**{col:100*(r[col+'_a']-r[col+'_b']) for col in M}))
 pairs=pd.DataFrame(comparisons);pairs.to_csv(folder/'paired_differences.csv',index=False);summarize(pairs,['comparison','scope','session']).to_csv(folder/'paired_summary.csv',index=False)
 cm=[]
 for r in df[df.session!='session_equal'].itertuples():
  for i,row in enumerate(json.loads(r.confusion_matrix)):
   for j,n in enumerate(row):cm.append(dict(method=r.method,seed=r.seed,scope=r.scope,session=r.session,true_label=i,predicted=j,count=n))
 pd.DataFrame(cm).to_csv(folder/'confusion_matrices.csv',index=False)
 hist=pd.read_csv(CROSS/'later_predictions.csv');ids=set(meta[meta.scope=='final_test'].trial_uid);hist=hist[hist.trial_uid.isin(ids)];assert set(hist.trial_uid)==ids
 frozen=predictions[(predictions.method=='Frozen')&(predictions.scope=='final_test')].set_index('trial_uid');h=hist.set_index('trial_uid').loc[frozen.index];assert np.array_equal(frozen.predicted,h.predicted);np.testing.assert_allclose(frozen[[f'p_{i}' for i in range(5)]].to_numpy(),h[[f'p_C0{i}' for i in range(1,6)]].to_numpy(),atol=2e-5,rtol=2e-5)
 result=metrics(frozen.label,frozen.predicted,5);assert abs(result['accuracy']-.4787)<.0001 and abs(result['balanced_accuracy']-.4808)<.0001
 write(OUT/'SCORING_RECEIPT.json',dict(started=started,sealed_at=seal['sealed_at'],completed=now(),scored_predictions=len(predictions),model_conditions=predictions.groupby(['method','seed']).ngroups,metrics_rows=len(df),historical_final_accuracy=result['accuracy'],historical_final_BA=result['balanced_accuracy'],UID_sets_identical=True))
 print('SCORED',read(OUT/'SCORING_RECEIPT.json'),flush=True)
