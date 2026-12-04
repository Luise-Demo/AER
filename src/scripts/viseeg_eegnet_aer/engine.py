import copy,time,json
import pandas as pd
import numpy as np
import torch
from torch.nn import functional as F
from .common import *
from .model import *
class Data:
 def __init__(self,device):
  self.device=device;self.rows=pd.read_csv(OUT/'source/permissions.csv');self.raw=np.load(OUT/'source/eeg_V.npy');self.x=torch.tensor(self.raw,device=device);self.y=torch.full((len(self.x),),-1,dtype=torch.long,device=device)
  p=self.rows[self.rows.label.notna()];self.y[p['index'].to_numpy()]=torch.tensor(p.label.to_numpy().astype('int64'),device=device)
  self.sid={int(r.index):r.session for r in self.rows.itertuples()};self.val=self.rows[self.rows.validation]['index'].to_numpy();self.prefix=pd.read_csv(OUT/'prefix_manifest.csv');self.prefix=self.prefix[self.prefix.primary_role!='final_test'];self.base,self.mean,self.std=historical(device)
  self.train12=self.rows[self.rows.aer_train];self.pools={'S1_source5_454':self.train12[self.train12.date=='2026-11-08']['index'].to_numpy(),'S1_train12_1221':self.train12['index'].to_numpy(),'S1_static12_1221':self.train12['index'].to_numpy(),'S1_train12_454matched':pd.read_csv(OUT/'matched_454.csv')['index'].to_numpy()}
  self.probe=Adapter(self.base,self.mean,self.std).to(device);self.ctx={s:self.probe.features(self.x[g['index'].to_numpy()]) for s,g in self.prefix.groupby('session')};self.ref=self.ctx['ses-26110801']
 def groups(self,ids):
  return [(s,np.asarray([i for i in ids if self.sid[int(i)]==s],dtype=int)) for s in sorted({self.sid[int(i)] for i in ids})]
 @torch.no_grad()
 def validate(self,m):
  m.eval();total=0.
  for s,ids in self.groups(self.val):
   c=m.code(self.ref,self.ctx[s])
   for ix in np.array_split(ids,int(np.ceil(len(ids)/64))):total+=float(F.cross_entropy(m(self.x[ix],self.ctx[s],c),self.y[ix],reduction='sum'))
  return total/len(self.val)
 def loss(self,m,ids):
  ce=0.;reg=0.;rc=m.code(self.ref,self.ref)
  for s,ix in self.groups(ids):
   ctx=self.ctx[s];c=rc if ctx is self.ref else m.code(self.ref,ctx)
   ce=ce+F.cross_entropy(m(self.x[ix],ctx,c),self.y[ix],reduction='sum')/len(ids)
   reg=reg+m.regularizer(self.ref,ctx,c,rc)*(len(ix)/len(ids))
  return ce,reg*1e-4

def fit_adapter(d,m,path,batches,opt=None):
 path.mkdir(parents=True,exist_ok=True);steps=len(batches);np.save(path/'batches.npy',batches)
 fixed=tensor_hash(m.base.state_dict());initial=tensor_hash(m.state_dict())
 if opt is None:opt=torch.optim.AdamW(m.params(),lr=.001,weight_decay=.0001)
 if (path/'complete.json').exists():return read(path/'complete.json')
 at=0;history=[];best=float('inf');beststep=0;elapsed=0.
 if (path/'resume.pt').exists():
  ck=load_checkpoint(path/'resume.pt',d.device);m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);at=ck['step'];history=ck['history'];best=ck['best'];beststep=ck['beststep'];elapsed=ck['elapsed']
 start=time.perf_counter()
 def check(step,ce=None,reg=None):
  nonlocal best,beststep
  assert tensor_hash(m.base.state_dict())==fixed
  val=d.validate(m);history.append(dict(step=step,validation_ce=val,train_ce=ce,regularizer=reg))
  if val<best:best,beststep=val,step
  payload=dict(model=cpu_state(m),optimizer=opt.state_dict(),step=step,history=history,best=best,beststep=beststep,elapsed=elapsed+time.perf_counter()-start,torch_rng=torch.get_rng_state(),batch_cursor=step)
  save_checkpoint(path/f'step{step}.pt',payload);save_checkpoint(path/'resume.pt',payload);pd.DataFrame(history).to_csv(path/'history.csv',index=False)
 if at==0:check(0)
 with open(path/'executed.jsonl','a',buffering=1) as log:
  for i in range(at,steps):
   m.train();opt.zero_grad(set_to_none=True);ce,reg=d.loss(m,batches[i]);loss=ce+reg;assert torch.isfinite(loss);loss.backward()
   assert all(p.grad is None for p in m.base.parameters())
   if i==at:write(path/f'gradient_at_{i}.json',{n:float(p.grad.norm()) if p.grad is not None else None for n,p in m.named_parameters() if p.requires_grad})
   torch.nn.utils.clip_grad_norm_(m.params(),1.,error_if_nonfinite=True);opt.step();log.write(json.dumps(dict(step=i+1,exposures=len(batches[i]),ce=float(ce.detach()),regularizer=float(reg.detach())))+'\n')
   if (i+1)%20==0 or i+1==steps:check(i+1,float(ce.detach()),float(reg.detach()))
 receipt=dict(completed=now(),steps=steps,selected_step=beststep,selected_validation_ce=best,seconds=elapsed+time.perf_counter()-start,initial_sha256=initial,frozen_base_sha256=fixed,base_and_BN_unchanged=True,total_parameters=sum(p.numel() for p in m.parameters()),trainable_parameters=sum(p.numel() for p in m.params()),candidate_n=len(np.unique(batches)),actual_exposures=int(batches.size),selected_exposures=int(batches[:beststep].size),selected_unique_n=len(np.unique(batches[:beststep])))
 write(path/'complete.json',receipt);print('DONE',path.name,receipt,flush=True);return receipt

def fit_expanded(d,seed):
 path=OUT/'training'/f'seed{seed}'/'Expanded_EEGNet';path.mkdir(parents=True,exist_ok=True)
 if (path/'complete.json').exists():return
 seed_all(seed);m=make_base().to(d.device);opt=torch.optim.Adam(m.parameters(),lr=.001)
 ids=d.rows[d.rows.expanded_train]['index'].to_numpy();mean,std,triggers=moments(d.raw[ids]);mean=torch.tensor(mean,device=d.device);std=torch.tensor(std,device=d.device);xx=norm(d.x,mean,std)
 # Separate sampling RNG; dropout RNG is saved/restored for exact epoch-boundary resume.
 rng=np.random.default_rng(40000+seed);plans=np.stack([rng.permutation(ids) for _ in range(100)]);np.save(path/'epoch_plans.npy',plans)
 at=0;best=float('inf');history=[];bestepoch=0;elapsed=0.
 if (path/'resume.pt').exists():
  ck=load_checkpoint(path/'resume.pt',d.device);m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);at=ck['epoch'];history=ck['history'];best=ck['best'];bestepoch=ck['bestepoch'];elapsed=ck['elapsed'];torch.set_rng_state(ck['rng'].cpu())
  if d.device.type=='cuda':torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
 start=time.perf_counter()
 for epoch in range(at+1,101):
  m.train();total=0.
  for ix in np.array_split(plans[epoch-1],np.arange(64,len(ids),64)):
   opt.zero_grad();loss=F.cross_entropy(m(xx[ix]),d.y[ix]);loss.backward();opt.step();m[0]._apply_max_norm(m[0].block2[0],1.);m[0]._apply_max_norm(m[1],.25);total+=float(loss.detach())*len(ix)
  m.eval()
  with torch.no_grad():val=sum(float(F.cross_entropy(m(xx[ix]),d.y[ix],reduction='sum')) for ix in np.array_split(d.val,np.arange(64,len(d.val),64)))/len(d.val)
  history.append(dict(epoch=epoch,train_ce=total/len(ids),validation_ce=val))
  better=val<best
  if better:best=val;bestepoch=epoch
  ck=dict(model=cpu_state(m),optimizer=opt.state_dict(),epoch=epoch,mean=mean.cpu(),std=std.cpu(),best=best,bestepoch=bestepoch,history=history,elapsed=elapsed+time.perf_counter()-start,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if d.device.type=='cuda' else None)
  if better:save_checkpoint(path/'best.pt',ck)
  save_checkpoint(path/'resume.pt',ck);pd.DataFrame(history).to_csv(path/'history.csv',index=False)
 write(path/'complete.json',dict(seed=seed,epochs=100,steps=2000,selected_epoch=bestepoch,validation_ce=best,seconds=elapsed+time.perf_counter()-start,candidate_n=1267,actual_exposures=126700,selected_exposures=1267*bestepoch,selected_unique_n=1267,std_floor_triggers=triggers,total_parameters=sum(p.numel() for p in m.parameters()),trainable_parameters=sum(p.numel() for p in m.parameters())))
 print('DONE Expanded',seed,bestepoch,best,flush=True)

def smoke(d):
 path=OUT/'smoke';path.mkdir(exist_ok=True);r=d.rows;test=r[(r.date=='2026-11-08')&(r.role=='test')&r.label.notna()];assert len(test)==64
 with torch.no_grad():logits=d.base(norm(d.x[test['index'].to_numpy()],d.mean,d.std));prob=logits.softmax(-1).cpu().numpy()
 old=pd.read_csv(CROSS/'test_predictions.csv').set_index('trial_uid').loc[test.trial_uid];np.testing.assert_allclose(prob,old[[f'p_C0{i}' for i in range(1,6)]].to_numpy(),atol=2e-5,rtol=2e-5)
 assert (prob.argmax(1)==test.label).mean()==.625
 m=Adapter(d.base,d.mean,d.std,0).to(d.device);s='ses-26110803';ctx=d.ctx[s];ids=d.pools['S1_source5_454'][:12];raw=d.x[ids];fixed=tensor_hash(m.base.state_dict())
 with torch.no_grad():
  a=m(raw,ctx,torch.zeros(11,device=d.device));b=d.base(norm(raw,ctx.mean,ctx.std));assert torch.allclose(a,b,atol=2e-5,rtol=1e-5)
  zeroerr=float((a-b).abs().max());order=torch.arange(len(ids)-1,-1,-1,device=d.device);assert torch.allclose(m(raw[order],ctx,torch.zeros(11,device=d.device)),a[order],atol=2e-5,rtol=1e-5)
 opt=torch.optim.AdamW(m.params(),lr=.001,weight_decay=.0001)
 for i in range(5):
  opt.zero_grad();ce,reg=d.loss(m,ids);(ce+reg).backward();opt.step()
 pw=copy.deepcopy(m);pw.add_pointwise(0);codes=[m.code(d.ref,ctx).detach(),torch.linspace(-.5,.5,11,device=d.device)];errors=[]
 for code in codes:
  a=m(raw,ctx,code);b=pw(raw,ctx,code);assert torch.allclose(a,b,atol=2e-5,rtol=1e-5);errors.append(float((a-b).abs().max().detach()))
 pw.zero_grad();F.cross_entropy(pw(raw,ctx,codes[1]),d.y[ids]).backward();assert float(pw.pw.P.grad.norm())>0
 assert tensor_hash(m.base.state_dict())==fixed and tensor_hash(pw.base.state_dict())==fixed
 write(path/'audit.json',dict(passed=True,source_only=True,historical_source64_accuracy=.625,max_historical_probability_error=float(abs(prob-old[[f'p_C0{i}' for i in range(1,6)]].to_numpy()).max()),zero_code_logit_error=zeroerr,fork_logit_errors=errors,pointwise_P_gradient_norm=float(pw.pw.P.grad.norm()),qx_shape=[16,150,31],qz_shape=[16,37,16],base_BN_unchanged=True,query_order_invariant=True))
 print('SMOKE PASS',read(path/'audit.json'),flush=True)

def train(device):
 d=Data(device);selected=[]
 for seed in range(3):
  fit_expanded(d,seed);root=OUT/'training'/f'seed{seed}';initial=Adapter(d.base,d.mean,d.std,seed).to(device)
  basis={n:v for n,v in initial.state_dict().items() if n in ['G','B','U','V','P']};write(root/'initialization.json',dict(basis_sha256=tensor_hash(basis),basis_seed=10000+seed,generator_seed=11000+seed,pointwise_seed=30000+seed))
  fullplan=plan(d.pools['S1_train12_1221'],600,20000+seed);np.save(root/'full_continuation_plan.npy',fullplan)
  for name in S1:
   m=Adapter(d.base,d.mean,d.std,seed,static='static' in name).to(device);assert tensor_hash({n:v for n,v in m.state_dict().items() if n in basis})==tensor_hash(basis)
   batches=fullplan[:400] if name in ['S1_train12_1221','S1_static12_1221'] else plan(d.pools[name],400,20000+seed)
   fit_adapter(d,m,root/name,batches)
  n=read(root/'S1_train12_1221/complete.json')['selected_step'];start=load_checkpoint(root/f'S1_train12_1221/step{n}.pt',device)
  starts=[]
  for name in S2:
   m=Adapter(d.base,d.mean,d.std,seed).to(device);m.load_state_dict(start['model']);opt=torch.optim.AdamW(m.params(),lr=.001,weight_decay=.0001);opt.load_state_dict(copy.deepcopy(start['optimizer']))
   if name.endswith('pointwise'):
    m.add_pointwise(seed);opt.add_param_group({'params':list(m.pw.parameters())});assert all(p not in opt.state for p in m.pw.parameters())
    comparator=Adapter(d.base,d.mean,d.std,seed).to(device);comparator.load_state_dict(start['model']);errors=[]
    with torch.no_grad():
     for session,g in d.train12.groupby('session'):
      ctx=d.ctx[session];raw=d.x[g['index'].to_numpy()[:2]]
      for code in [m.code(d.ref,ctx),torch.linspace(-.5,.5,11,device=device)]:
       a=comparator(raw,ctx,code);b=m(raw,ctx,code);assert torch.allclose(a,b,atol=2e-5,rtol=1e-5);errors.append(float((a-b).abs().max()))
    write(root/'actual_fork_logit_audit.json',dict(max_error=max(errors),n_checks=len(errors),actual_and_fixed_nonzero_codes=True))
   starts.append(dict(branch=name,input_state_sha256=tensor_hash({k:v for k,v in m.state_dict().items() if not k.startswith('pw.')}),parent_step=n,parent_checkpoint_sha256=digest(root/f'S1_train12_1221/step{n}.pt'),optimizer_inherited=True,new_parameter_state_empty=name.endswith('pointwise')))
   fit_adapter(d,m,root/name,fullplan[n:n+200],opt)
  assert starts[0]['input_state_sha256']==starts[1]['input_state_sha256'];write(root/'fork_receipt.json',starts)
  a=pd.read_csv(root/S2[0]/'history.csv');b=pd.read_csv(root/S2[1]/'history.csv');both=a[['step','validation_ce']].merge(b[['step','validation_ce']],on='step',suffixes=('_input','_pointwise'));both['mean_ce']=(both.validation_ce_input+both.validation_ce_pointwise)/2;u=int(both.sort_values(['mean_ce','step']).iloc[0].step);both.to_csv(root/'common_step_selection.csv',index=False)
  specs=[('Expanded_EEGNet',root/'Expanded_EEGNet/best.pt',False,False)]
  for name in S1:
   step=read(root/name/'complete.json')['selected_step'];specs.append((name,root/name/f'step{step}.pt','static' in name,False))
  for name in S2:
   for suffix,step in [('common',u),('fixed200',200),('independent',read(root/name/'complete.json')['selected_step'])]:specs.append((name+'_'+suffix,root/name/f'step{step}.pt',False,name.endswith('pointwise')))
  specs += [('S1_train12_1221_mean_code',next(p for name,p,_,_ in specs if name=='S1_train12_1221'),False,False),('S2_input_pointwise_common_mean_code',root/'S2_input_pointwise'/f'step{u}.pt',False,True)]
  for name,p,static,pw in specs:selected.append(dict(method=name,seed=seed,path=str(p.relative_to(OUT)),sha256=digest(p),static=static,pointwise=pw,mean_code=name.endswith('mean_code')))
 write(OUT/'MODEL_LOCK.json',dict(created=now(),models=selected,historical_checkpoint_sha256=digest(OUT/'historical_base.pt'),all_selection_before_final_prediction=True))
