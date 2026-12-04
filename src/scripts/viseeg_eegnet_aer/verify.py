import json
import pandas as pd
import numpy as np
import torch
from .common import *
from .model import *
from .score import seal_check,metrics

def same(a,b):
 if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
 if isinstance(a,torch.Tensor):return torch.equal(a.cpu(),b.cpu())
 return a==b

def verify():
 seal_check();metricsdf=pd.read_csv(OUT/'scoring/metrics.csv');pred=pd.read_csv(OUT/'scoring/predictions.csv');rows=pd.read_csv(OUT/'source/permissions.csv');hashbase=tensor_hash(load_checkpoint(OUT/'historical_base.pt')['state_dict']);ncheck=0
 for file in (OUT/'training').glob('seed*/*/step*.pt'):
  ck=load_checkpoint(file);state={n[5:]:v for n,v in ck['model'].items() if n.startswith('base.')};assert tensor_hash(state)==hashbase;ncheck+=1
 for seed in range(3):
  root=OUT/'training'/f'seed{seed}';r=read(root/'S1_train12_1221/complete.json');n=r['selected_step'];parent=load_checkpoint(root/f'S1_train12_1221/step{n}.pt');a=load_checkpoint(root/'S2_input_continue/step0.pt');b=load_checkpoint(root/'S2_input_pointwise/step0.pt')
  assert same(parent['model'],a['model']);assert same(parent['optimizer'],a['optimizer'])
  assert same(parent['model'],{k:v for k,v in b['model'].items() if not k.startswith('pw.')});assert same(parent['optimizer']['state'],b['optimizer']['state']);assert same(parent['optimizer']['param_groups'],b['optimizer']['param_groups'][:1]);assert len(b['optimizer']['param_groups'])==2
  assert np.array_equal(np.load(root/'S1_static12_1221/batches.npy'),np.load(root/'S1_train12_1221/batches.npy'))
  full=np.load(root/'full_continuation_plan.npy');assert np.array_equal(full[n:n+200],np.load(root/'S2_input_continue/batches.npy'));assert np.array_equal(full[n:n+200],np.load(root/'S2_input_pointwise/batches.npy'))
  for name in S1+S2:
   history=pd.read_csv(root/name/'history.csv');receipt=read(root/name/'complete.json');assert receipt['selected_step']==int(history.sort_values(['validation_ce','step']).iloc[0].step)
   planids=np.load(root/name/'batches.npy');allowed=set(rows[rows.aer_train]['index'])
   if name=='S1_source5_454':allowed=set(rows[rows.aer_train&(rows.date=='2026-11-08')]['index'])
   if name=='S1_train12_454matched':allowed=set(pd.read_csv(OUT/'matched_454.csv')['index'])
   assert set(planids.flatten())<=allowed
  both=pd.read_csv(root/'common_step_selection.csv');u=int(both.sort_values(['mean_ce','step']).iloc[0].step)
  for item in read(OUT/'MODEL_LOCK.json')['models']:
   if item['seed']==seed and item['method'] in ['S2_input_continue_common','S2_input_pointwise_common']:assert item['path'].endswith(f'step{u}.pt')
 for r in metricsdf[metricsdf.session!='session_equal'].itertuples():
  q=pred[(pred.method==r.method)&(pred.seed==r.seed)&(pred.scope==r.scope)]
  if r.session!='pooled':q=q[q.session==r.session]
  m=metrics(q.label,q.predicted,5);assert m['confusion_matrix']==r.confusion_matrix and len(q)==r.n
  for col in ['accuracy','balanced_accuracy','macro_f1']:
   assert (pd.isna(m[col]) and pd.isna(getattr(r,col))) or abs(m[col]-getattr(r,col))<1e-12
 # Independent CPU replay for final trials, including mean-code intervention.
 index=pd.read_csv(OUT/'blind/index.csv');x=np.load(OUT/'blind/eeg_V.npy',mmap_mode='r');base,hm,hs=historical('cpu');probe=Adapter(base,hm,hs).eval();router=read(OUT/'blind/router.json');ctx={s:probe.features(torch.tensor(np.array(x[g[g.prefix]['index'].to_numpy()]))) for s,g in index.groupby('anonymous_session') if g.prefix.any()};ref=ctx[router['reference']];idx=index.set_index('anonymous_uid');replayed=0;maxerr=0.
 items=[dict(method='Frozen',seed=-1),dict(method='Moments',seed=-1)]+read(OUT/'MODEL_LOCK.json')['models']
 for item in items:
  name=item['method'];mean,std=hm,hs
  if name in ['Frozen','Moments']:m=base
  else:
   ck=load_checkpoint(OUT/item['path']);m=make_base() if name=='Expanded_EEGNet' else Adapter(base,hm,hs,item['seed'],static=item['static'],pointwise=item['pointwise']);m.load_state_dict(ck['model'])
   if name=='Expanded_EEGNet':mean,std=ck['mean'],ck['std']
  m.eval();q=pred[(pred.method==name)&(pred.seed==item['seed'])&(pred.scope=='final_test')]
  with torch.no_grad():
   avg=torch.stack([m.code(ref,ctx[s]) for s in router['training_sessions']]).mean(0) if item.get('mean_code') else None
   for _,g in q.groupby('session'):
    r=g.iloc[len(g)//2];entry=idx.loc[r.anonymous_uid];raw=torch.tensor(np.array(x[[entry['index']]]));context=ctx[entry.anonymous_session]
    if name in ['Frozen','Expanded_EEGNet']:actual=m(norm(raw,mean,std))
    elif name=='Moments':actual=m(norm(raw,context.mean,context.std))
    else:actual=m(raw,context,avg if avg is not None else m.code(ref,context))
    expected=r[[f'logit_{i}' for i in range(5)]].to_numpy(dtype=float);error=float(abs(actual.numpy()[0]-expected).max());np.testing.assert_allclose(actual.numpy()[0],expected,atol=2e-4,rtol=2e-4);maxerr=max(maxerr,error);replayed+=1
 for p,h in read(OUT/'TRAINING_LOCK.json')['files'].items():assert digest(p)==h,p
 for p,h in read(OUT/'INFERENCE_LOCK.json')['code'].items():assert digest(p)==h,p
 write(OUT/'COMPLETION_AUDIT.json',dict(completed=now(),all_pass=True,formal_trajectories=len(list((OUT/'training').glob('seed*/*/complete.json'))),all_frozen_checkpoints_verified=ncheck,optimizer_at_selected_step_and_fork_identical=True,shared_batch_plans_verified=True,no_forbidden_gradient_UIDs=True,metric_rows_recomputed=int((metricsdf.session!='session_equal').sum()),CPU_predictions_replayed=replayed,max_CPU_GPU_logit_difference=maxerr,source_and_final_historical_predictions_reproduced=True,uncompleted=[]))
 print('VERIFIED',read(OUT/'COMPLETION_AUDIT.json'),flush=True)
if __name__=='__main__':verify()
