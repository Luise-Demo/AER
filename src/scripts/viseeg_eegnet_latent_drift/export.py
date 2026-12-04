import shutil
import numpy as np
import pandas as pd
import torch
from .common import *
from src.scripts.viseeg_eegnet_aer.model import historical,make_base,Adapter,norm

def export(device):
 OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True);(OUT/'features').mkdir(exist_ok=True)
 if (OUT/'FEATURE_SEAL.json').exists():
  for p,h in read(OUT/'FEATURE_SEAL.json')['files'].items():assert digest(OUT/p)==h
  return
 spec=ROOT/'reports/viseeg_eegnet_latent_drift/EEGNet_潜空间漂移_执行提示词.txt';shutil.copyfile(spec,OUT/'SPECIFICATION.txt');shutil.copyfile(CONFIG,OUT/'config.json')
 # Routing and UID selection only: do not read target condition/labels before export seal.
 original=pd.read_csv(CROSS/'splits.csv',usecols=['trial_uid','split']);train=set(original[original.split=='train'].trial_uid);test=set(original[original.split=='test'].trial_uid);assert len(train)==500 and len(test)==64
 uidold=ROOT/'outputs/viseeg_session_classification/20261201_sub87737672_g5_teacher/scoring/scoring_uid_manifest.csv'
 old=pd.read_csv(uidold,usecols=['task','trial_uid','scope']);display=set(old[old.task=='position5'].trial_uid);assert len(display)==1719
 routed=pd.read_csv(PREVIOUS/'private/link_map.csv',usecols=['trial_uid','session','date','index','onset_sample','primary_role','role','anonymous_uid','anonymous_session','prefix','after_prefix'])
 selected=routed[routed.trial_uid.isin(train|test|display)].sort_values(['date','session','onset_sample','trial_uid']).reset_index(drop=True)
 selected['source_train']=selected.trial_uid.isin(train);selected['display']=selected.trial_uid.isin(display);selected['source_test_original']=selected.trial_uid.isin(test)
 assert len(selected)==2223 and not selected.trial_uid.duplicated().any();assert len(train&display)==0
 assert selected[selected.display].groupby('date').size().to_dict()=={'2026-11-08':60,'2026-11-11':1143,'2026-11-17':516}
 pre=pd.read_csv(PREVIOUS/'prefix_manifest.csv',usecols=['trial_uid','session','index','onset_sample']);prefix_ids=set(pre.trial_uid)
 assert not selected[selected.display].trial_uid.isin(prefix_ids).any()
 for s,g in selected[selected.display].groupby('session'):assert (g.onset_sample>pre[pre.session==s].onset_sample.max()).all()
 selected.to_csv(OUT/'routing_without_labels.csv',index=False)
 # Raw V cache and index inherited from previously verified release mapping.
 raw=np.load(PREVIOUS/'blind/eeg_V.npy',mmap_mode='r');base,mean,std=historical(device);probe=Adapter(base,mean,std).to(device).eval()
 ctx={s:probe.features(torch.tensor(np.array(raw[g['index'].to_numpy()]),device=device)) for s,g in pre.groupby('session')};reference=ctx['ses-26110801']
 lock=read(PREVIOUS/'MODEL_LOCK.json');models=[dict(key='Frozen',method='Frozen',seed=42),dict(key='Moments',method='Moments',seed=42)]
 for seed in range(3):
  for method,key in [('S1_train12_1221',f'S1_seed{seed}'),('Expanded_EEGNet',f'Expanded_seed{seed}')]:
   item=next(i for i in lock['models'] if i['method']==method and i['seed']==seed);assert digest(PREVIOUS/item['path'])==item['sha256'];models.append(dict(item, key=key))
 audits=[]
 for item in models:
  key=item['key'];method=item['method'];mmean,mstd=mean,std
  if key in ['Frozen','Moments']:m=base
  elif key.startswith('S1'):m=Adapter(base,mean,std,item['seed']).to(device);m.load_state_dict(load_checkpoint(PREVIOUS/item['path'],device)['model'])
  else:
   ck=load_checkpoint(PREVIOUS/item['path'],device);m=make_base().to(device);m.load_state_dict(ck['model']);mmean,mstd=ck['mean'],ck['std']
  m.eval();m.requires_grad_(False);before=tensor_hash(m.state_dict());head=m.base[1] if isinstance(m,Adapter) else m[1];encoder=m.base[0] if isinstance(m,Adapter) else m[0];captured={}
  def head_hook(module,args):captured['z']=args[0].detach().clone()
  def late_hook(module,args,value):captured['late']=value.detach().clone()
  def early_hook(module,args,value):captured['early']=value.detach().clone()
  hooks=[head.register_forward_pre_hook(head_hook),encoder.block3[-1].register_forward_hook(late_hook),encoder.block2.register_forward_hook(early_hook)]
  z=np.empty((len(selected),64),dtype='float32');logits=np.empty((len(selected),5),dtype='float32');late=np.empty((len(selected),4,16),dtype='float32');early=np.empty((len(selected),37,16),dtype='float32');maxerror=0.
  with torch.inference_mode():
   for s,g in selected.groupby('session',sort=False):
    context=ctx[s];code=m.code(reference,context) if isinstance(m,Adapter) else None
    for a in range(0,len(g),64):
     frame=g.iloc[a:a+64];x=torch.tensor(np.array(raw[frame['index'].to_numpy()]),device=device)
     if isinstance(m,Adapter):l=m(x,context,code)
     elif key=='Moments':l=m(norm(x,context.mean,context.std))
     else:l=m(norm(x,mmean,mstd))
     zz=captured['z'];ll=captured['late'];ee=captured['early'];assert zz.shape==(len(frame),64) and ll.shape==(len(frame),16,1,4) and ee.shape==(len(frame),16,1,37)
     assert torch.equal(zz,ll.flatten(1));recomputed=torch.nn.functional.linear(zz,head.weight,head.bias);assert torch.allclose(l,recomputed,atol=2e-5,rtol=2e-5);maxerror=max(maxerror,float((l-recomputed).abs().max()))
     ix=frame.index.to_numpy();z[ix]=zz.cpu();logits[ix]=l.cpu();late[ix]=ll.squeeze(2).transpose(1,2).cpu();early[ix]=ee.squeeze(2).transpose(1,2).cpu()
  for hook in hooks:hook.remove()
  assert tensor_hash(m.state_dict())==before
  e=np.exp(logits-logits.max(1,keepdims=True));prob=e/e.sum(1,keepdims=True)
  np.savez_compressed(OUT/'features'/f'{key}.npz',z=z,logits=logits,probabilities=prob,W=head.weight.cpu().numpy(),b=head.bias.cpu().numpy(),late=late,early=early,trial_uid=selected.trial_uid.to_numpy(dtype=str))
  audits.append(dict(model=key,checkpoint=str(PREVIOUS/item['path']) if 'path' in item else str(PREVIOUS/'historical_base.pt'),checkpoint_sha256=digest(PREVIOUS/item['path']) if 'path' in item else digest(PREVIOUS/'historical_base.pt'),head_shape=[64,5],head_recompute_max_error=maxerror,flatten_exact=True,weights_BN_unchanged=True,n=len(z)))
  print('EXPORTED',key,len(z),flush=True)
 pd.DataFrame(audits).to_csv(OUT/'extraction_audit.csv',index=False)
 write(OUT/'FEATURE_SEAL.json',dict(sealed_at=now(),target_labels_read=False,files={str(p.relative_to(OUT)):digest(p) for p in (OUT/'features').glob('*.npz')},input_hashes={str(p):digest(p) for p in [spec,CONFIG,CROSS/'splits.csv',CROSS/'best_model.pt',uidold,PREVIOUS/'MODEL_LOCK.json',PREVIOUS/'prefix_manifest.csv',PROPOSAL/'position5_session_split.csv']}))

def annotate():
 seal=read(OUT/'FEATURE_SEAL.json')
 for p,h in seal['files'].items():assert digest(OUT/p)==h
 meta=pd.read_csv(OUT/'routing_without_labels.csv');truth=pd.read_csv(CROSS.parent/'all_trial_roles.csv',usecols=['trial_uid','condition_id','presentation_mode','segment_index','block']);meta=meta.merge(truth,on='trial_uid',validate='one_to_one');meta['label']=meta.condition_id.str[1:].astype(int)-1;assert meta.label.between(0,4).all()
 meta['block_uid']=meta.session+'/'+meta.segment_index.astype(str)+'/'+meta.block.astype(str);meta['historical_model_role']=np.where(meta.source_train,'train',np.where(meta.date=='2026-11-08','source_test','later_test'))
 meta['expanded_model_role']=np.where(meta.source_train,'train',np.where(meta.primary_role=='added_train','train',np.where(meta.primary_role=='validation','validation',np.where(meta.date=='2026-11-08','source_test','final_test'))))
 meta['display_group']=np.select([meta.date=='2026-11-08',meta.primary_role=='added_train',meta.primary_role=='validation',meta.session=='ses-26111701',meta.session=='ses-26111702'],['Source holdout','11-11 added train','11-11 validation','11-17 session 01','11-17 session 02'],default='other');meta.loc[meta.source_train,'display_group']='Source train'
 meta.to_csv(OUT/'trials.csv',index=False)
 inventory=pd.read_csv(PROPOSAL/'position5_session_split.csv');counts=meta[meta.display].groupby('session').agg(n=('trial_uid','size'),classes=('label','nunique'));inventory=inventory.merge(counts,on='session',how='left').fillna({'n':0,'classes':0});inventory['missing_class']=inventory.classes<5;inventory['small_n']=inventory.n<20;inventory.to_csv(OUT/'session_inventory.csv',index=False)
 # Archived class/probability comparisons are only read after export.
 previous=pd.read_csv(PREVIOUS/'scoring/predictions.csv');history=pd.concat([pd.read_csv(CROSS/'test_predictions.csv'),pd.read_csv(CROSS/'later_predictions.csv')],ignore_index=True).set_index('trial_uid');checks=[]
 for key in KEYS:
  data=bundle(key);assert np.array_equal(data['trial_uid'],meta.trial_uid);logits=data['z'].astype('float64')@data['W'].astype('float64').T+data['b'];np.testing.assert_allclose(logits,data['logits'],atol=2e-5,rtol=2e-5)
  if key=='Frozen':
   ids=meta.index[meta.trial_uid.isin(history.index)];arch=history.loc[meta.loc[ids,'trial_uid']];prob=arch[[f'p_C0{i}' for i in range(1,6)]].to_numpy();pred=arch.predicted.to_numpy()
  else:
   method='Moments' if key=='Moments' else 'S1_train12_1221' if key.startswith('S1') else 'Expanded_EEGNet';seed=-1 if key=='Moments' else int(key[-1]);arch=previous[(previous.method==method)&(previous.seed==seed)].set_index('trial_uid');ids=meta.index[meta.trial_uid.isin(arch.index)];arch=arch.loc[meta.loc[ids,'trial_uid']];prob=arch[[f'p_{i}' for i in range(5)]].to_numpy();pred=arch.predicted.to_numpy()
  np.testing.assert_allclose(data['probabilities'][ids],prob,atol=2e-5,rtol=2e-5);assert np.array_equal(data['probabilities'][ids].argmax(1),pred)
  checks.append(dict(model=key,n_archive=len(ids),max_probability_error=float(abs(data['probabilities'][ids]-prob).max()),classes_identical=True))
 pd.DataFrame(checks).to_csv(OUT/'archive_reproduction.csv',index=False)
 # Canonical temporal bundle for schema audit only; primary geometry uses genuine 2D head64 embeddings.
 from pathlib import Path
 mask=meta.display & (meta.session.isin(['ses-26111701','ses-26111702']))
 canonical=meta[mask][['trial_uid','session','condition_id']].rename(columns={'trial_uid':'trial_id','session':'group_id','condition_id':'condition'}).assign(entity_id='sub-87737672',task_id='position5',layer='block2',checkpoint='historical seed42',original_time_start=0,original_time_step=.005,latent_time_step=.020)
 canonical['split']='test';canonical.to_csv(OUT/'canonical_metadata.csv',index=False);np.save(OUT/'canonical_block2.npy',bundle('Frozen')['early'][mask.to_numpy()])
 write(OUT/'ANNOTATION_RECEIPT.json',dict(annotated_at=now(),features_sealed_at=seal['sealed_at'],n_display=int(meta.display.sum()),n_reference=int(meta.source_train.sum()),n_original_test=int(meta.source_test_original.sum()),archive_checks_pass=True))
 print('ANNOTATED',len(meta),meta[meta.display].groupby(['session','label','presentation_mode']).size().to_dict(),flush=True)
