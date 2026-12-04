import os,sys,time
import pandas as pd
import torch
from .common import *
from .model import *
def predict(device):
 lock=read(OUT/'MODEL_LOCK.json')
 for item in lock['models']:assert digest(OUT/item['path'])==item['sha256']
 if (OUT/'BLIND_SEAL.json').exists():
  for p,h in read(OUT/'BLIND_SEAL.json')['files'].items():assert digest(OUT/p)==h
  return
 source=[Path(__file__).parent/n for n in ['blind.py','score.py','model.py','common.py']]
 write(OUT/'INFERENCE_LOCK.json',dict(time=now(),code={str(p):digest(p) for p in source},inputs={str(p):digest(p) for p in (OUT/'blind').glob('*')}))
 denied=[str(BUNDLE.resolve()),str((OUT/'private').resolve()),str((OUT/'source').resolve())];access=set()
 def guard(event,args):
  if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   name=os.path.realpath(os.fsdecode(args[0]));assert not any(name==p or name.startswith(p+os.sep) for p in denied),'Forbidden blind access '+name;access.add(name)
 sys.addaudithook(guard)
 index=pd.read_csv(OUT/'blind/index.csv');x=np.load(OUT/'blind/eeg_V.npy',mmap_mode='r');router=read(OUT/'blind/router.json');base,hm,hs=historical(device);probe=Adapter(base,hm,hs).to(device).eval()
 ctx={s:probe.features(torch.tensor(np.array(x[g[g.prefix]['index'].to_numpy()]),device=device)) for s,g in index.groupby('anonymous_session') if g.prefix.any()};ref=ctx[router['reference']]
 models=[dict(method='Frozen',seed=-1),dict(method='Moments',seed=-1)]+lock['models'];files=[];checks=[];codes=[]
 folder=OUT/'blind_predictions';folder.mkdir(exist_ok=True)
 for item in models:
  name=item['method'];seed=item['seed'];mean,std=hm,hs
  if name in ('Frozen','Moments'):m=base
  else:
   ck=load_checkpoint(OUT/item['path'],device)
   if name=='Expanded_EEGNet':m=make_base().to(device);mean=ck['mean'];std=ck['std']
   else:m=Adapter(base,hm,hs,seed,static=item['static'],pointwise=item['pointwise']).to(device)
   m.load_state_dict(ck['model'])
  m.eval();m.requires_grad_(False);before=tensor_hash(m.state_dict());records=[]
  with torch.inference_mode():
   mean_code=torch.stack([m.code(ref,ctx[s]) for s in router['training_sessions']]).mean(0) if item.get('mean_code') else None
   for s,g in index[index.scope!='none'].groupby('anonymous_session'):
    context=ctx[s];code=None
    if isinstance(m,Adapter):
     code=mean_code if mean_code is not None else m.code(ref,context);codes.append(dict(method=name,seed=seed,anonymous_session=s,code=code.cpu().tolist(),mean_code=item.get('mean_code',False)))
    for first in range(0,len(g),64):
     rows=g.iloc[first:first+64];raw=torch.tensor(np.array(x[rows['index'].to_numpy()]),device=device)
     if name in ('Frozen','Expanded_EEGNet'):logit=m(norm(raw,mean,std))
     elif name=='Moments':logit=m(norm(raw,context.mean,context.std))
     else:
      logit=m(raw,context,code);zero=m(raw,context,code.new_zeros(11));mom=base(norm(raw,context.mean,context.std));error=float((zero-mom).abs().max());assert torch.allclose(zero,mom,atol=2e-5,rtol=1e-5);checks.append(dict(method=name,seed=seed,anonymous_session=s,n=len(rows),max_zero_logit_error=error))
     probs=logit.softmax(-1);assert torch.isfinite(probs).all()
     for uid,l,p in zip(rows.anonymous_uid,logit.cpu().numpy(),probs.cpu().numpy()):records.append(dict(method=name,seed=seed,anonymous_uid=uid,predicted=int(p.argmax()),**{f'logit_{i}':l[i] for i in range(5)},**{f'p_{i}':p[i] for i in range(5)}))
  assert tensor_hash(m.state_dict())==before
  df=pd.DataFrame(records);assert df.anonymous_uid.is_unique and set(df.anonymous_uid)==set(index[index.scope!='none'].anonymous_uid)
  p=folder/f'{name}_seed{seed}.csv';df.to_csv(p,index=False);files.append(p);print('BLIND',name,seed,len(df),flush=True)
 pd.DataFrame(checks).to_csv(folder/'zero_checks.csv',index=False);write(folder/'codes.json',codes);write(folder/'access_audit.json',dict(forbidden=denied,opened=sorted(access),target_updates=0,weights_and_BN_unchanged=True))
 files += [folder/'zero_checks.csv',folder/'codes.json',folder/'access_audit.json']
 write(OUT/'BLIND_SEAL.json',dict(sealed_at=now(),model_lock_sha256=digest(OUT/'MODEL_LOCK.json'),files={str(p.relative_to(OUT)):digest(p) for p in files},all_final_suffix_before_condition_filter=True,deterministic_baselines_once=True))
