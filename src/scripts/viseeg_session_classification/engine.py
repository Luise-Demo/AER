"""Fixed-budget source-only training, paired batches, auditable restart checkpoints."""
import copy
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from .common import *
from .model import Classifier, G5Classifier, trainable, frozen_state, basis_state

def fit(model, path, c, stage, steps, objective, validation=None, milestones=(), selection=True):
    path.mkdir(parents=True, exist_ok=True)
    initial=tensor_hash(model.state_dict()); fixed=tensor_hash(frozen_state(model))
    params=[p for p in model.parameters() if p.requires_grad]
    train_names=[n for n,p in model.named_parameters() if p.requires_grad]
    optimizer=(torch.optim.Adam if stage['optimizer']=='Adam' else torch.optim.AdamW)(params, lr=stage['lr'], weight_decay=stage.get('weight_decay',0))
    contract=dict(initial_sha256=initial,frozen_sha256=fixed,trainable_names=train_names,steps=steps,stage=stage,batch_size=c['batch_size'],run_id=c['run_id'])
    if (path/'contract.json').exists(): assert read(path/'contract.json')==contract
    else: write(path/'contract.json',contract)
    if (path/'complete.json').exists():
        receipt=read(path/'complete.json'); assert digest(path/'selected.pt')==receipt['selected_file_sha256']
        model.load_state_dict(load_checkpoint(path/'selected.pt',next(model.parameters()).device)['model'])
        return receipt
    device=next(model.parameters()).device
    history=[]; at=0; best_ce=float('inf'); best_step=0; elapsed=0.
    if (path/'resume.pt').exists():
        ck=load_checkpoint(path/'resume.pt',device); model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
        history=ck['history']; at=ck['step']; best_ce=ck['best_ce']; best_step=ck['best_step']; elapsed=ck['elapsed']
    assert tensor_hash(frozen_state(model))==fixed
    start=time.perf_counter()
    def record(step, losses=None):
        nonlocal best_ce,best_step
        assert tensor_hash(frozen_state(model))==fixed
        ce=float(validation()) if validation is not None else None
        if ce is not None and not np.isfinite(ce): raise FloatingPointError('validation CE')
        payload=dict(step=step,model=model.state_dict())
        if selection and ce is not None and ce < best_ce:
            best_ce,best_step=ce,step;save_checkpoint(path/'selected.pt',payload)
        if step in milestones: save_checkpoint(path/f'step{step}.pt',payload)
        history.append(dict(step=step,validation_ce=ce,**(losses or {})))
        pd.DataFrame(history).to_csv(path/'training_log.csv',index=False)
        save_checkpoint(path/'resume.pt',dict(**payload,optimizer=optimizer.state_dict(),history=history,best_ce=best_ce,best_step=best_step,elapsed=elapsed+time.perf_counter()-start))
    if at==0: record(0)
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    with open(path/'executed_updates.jsonl','a',buffering=1) as events:
        events.write(json.dumps(dict(event='attempt_start',time=now(),resume=at))+'\n')
        for step in range(at+1,steps+1):
            for m in model.modules():
                if isinstance(m,nn.GRU):m.train()
            optimizer.zero_grad(set_to_none=True)
            ce,kl,penalty,total=objective(step-1)
            if not torch.isfinite(total):raise FloatingPointError(f'{path} step {step}')
            total.backward()
            if step==at+1:
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
                write(path/f'gradient_audit_from_{at}.json',dict(finite=True,frozen_have_no_grad=True,trainable_names=train_names,gradient_norms={n:float(p.grad.norm()) for n,p in model.named_parameters() if p.requires_grad}))
            norm=torch.nn.utils.clip_grad_norm_(params,c['clip_norm'],error_if_nonfinite=True)
            optimizer.step()
            losses=dict(train_ce=float(ce.detach()),kl=float(kl.detach()),penalty=float(penalty.detach()),total=float(total.detach()),gradient_norm=float(norm))
            events.write(json.dumps(dict(event='update',step=step,gradient_label_exposures=c['batch_size'],**losses))+'\n')
            if step%stage.get('check_every',c['check_every'])==0 or step==steps or step in milestones:record(step,losses)
    if not selection:
        best_step=steps;save_checkpoint(path/'selected.pt',dict(step=steps,model=model.state_dict()))
    selected=load_checkpoint(path/'selected.pt',device);model.load_state_dict(selected['model'])
    receipt=dict(completed=now(),actual_steps=steps,selected_step=int(selected['step']),selected_validation_ce=best_ce if np.isfinite(best_ce) else None,gradient_label_exposures=steps*c['batch_size'],elapsed_seconds=elapsed+time.perf_counter()-start,parameters_total=sum(p.numel() for p in model.parameters()),parameters_trainable=sum(p.numel() for p in params),initial_sha256=initial,weights_sha256=tensor_hash(model.state_dict()),frozen_sha256=fixed,selected_file_sha256=digest(path/'selected.pt'),peak_gpu_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0)
    write(path/'complete.json',receipt)
    print(f'COMPLETE {path.name} steps={steps} selected={receipt["selected_step"]} val={receipt["selected_validation_ce"]} seconds={receipt["elapsed_seconds"]:.1f}',flush=True)
    return receipt

class Source:
    def __init__(self,c,out,task,device):
        self.c,self.out,self.task,self.device=c,out,task,device
        self.xnp=np.load(out/'source/eeg_uv.npy'); self.x=torch.tensor(self.xnp,device=device)
        rows=pd.read_csv(out/'source/training_rows.csv');self.rows=rows[rows.task==task].copy()
        self.y=torch.full((len(self.x),),-1,dtype=torch.long,device=device)
        self.y[self.rows.source_array_index.to_numpy()]=torch.tensor(self.rows.label.to_numpy(),device=device)
        self.pools={stage:{s:g.source_array_index.to_numpy() for s,g in self.rows[self.rows.stage==stage].groupby('session')} for stage in ('F','L','S','validation')}
        fids=np.concatenate(list(self.pools['F'].values()))
        mean,std,triggered=moments_np(self.xnp[fids],c['std_floor_uv'])
        self.mean=torch.tensor(mean,device=device);self.std=torch.tensor(std,device=device)
        write(out/'source'/f'{task}_normalization.json',dict(fit_stage='F',n=len(fids),trial_uids=self.rows[self.rows.stage=='F'].trial_uid.tolist(),mean_uv=mean,std_uv=std,std_floor_uv=c['std_floor_uv'],floor_triggers=triggered))
        self.prefix=pd.read_csv(out/'source/prefix.csv');self.reference=read(out/'prepared.json')['source_reference_session']
        eligibility=pd.read_csv(out/'teacher_eligibility.csv');self.eligible=eligibility[(eligibility.task==task)&eligibility.teacher_eligible].session.tolist()
        self.classes=len(c['tasks'][task])
    def contexts(self,m):
        contexts={}
        for session,g in self.prefix.groupby('session'):
            idx=g.source_array_index.to_numpy();mean,std,_=moments_np(self.xnp[idx],self.c['std_floor_uv'])
            contexts[session]=m.features(self.x[idx],torch.tensor(mean,device=self.device),torch.tensor(std,device=self.device))
        return contexts
    @torch.no_grad()
    def validate_base(self,m):
        ids=np.concatenate(list(self.pools['validation'].values()))
        return sum(float(F.cross_entropy(m((self.x[idx]-self.mean)/self.std),self.y[idx],reduction='sum')) for idx in np.array_split(ids,max(1,int(np.ceil(len(ids)/64))))) / len(ids)
    @torch.no_grad()
    def validate_adapter(self,m,contexts):
        loss=0.;n=0;ref=contexts[self.reference]
        for s,ids in self.pools['validation'].items():
            code=m.code(ref,contexts[s]);n+=len(ids)
            for idx in np.array_split(ids,max(1,int(np.ceil(len(ids)/64)))):
                loss+=float(F.cross_entropy(m(self.x[idx],contexts[s],code),self.y[idx],reduction='sum'))
        return loss/n
    def plan(self,stage,steps,seed,path):
        pools={'pooled':np.concatenate(list(self.pools['F'].values()))} if stage=='base' else self.pools[stage]
        plan=batch_plan(pools,steps,seed,self.c['batch_size'])
        frame=pd.DataFrame([dict(step=i+1,session=s,source_array_indices=json.dumps(ids)) for i,(s,ids) in enumerate(plan)])
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert pd.read_csv(path).equals(frame)
        else:frame.to_csv(path,index=False)
        return plan

def build_adapter(base,d,seed):
    seed_all(10000+seed)
    return G5Classifier(copy.deepcopy(base),d.mean,d.std).to(d.device)

def adapter_objective(m,d,contexts,plan,soft=None,lam=0.):
    ref=contexts[d.reference];T=d.c['student']['temperature']
    def objective(i):
        s,ids=plan[i];ctx=contexts[s];code=m.code(ref,ctx);rc=code if s==d.reference else m.code(ref,ref)
        logits=m(d.x[ids],ctx,code);ce=F.cross_entropy(logits,d.y[ids]);kl=ce.new_zeros(())
        if lam and s in d.eligible:
            # Batch mean of the sum over classes; no class-mean factor.
            kl=F.kl_div(F.log_softmax(logits/T,dim=-1),soft[ids],reduction='batchmean')*T*T
        penalty=m.regularizer(ref,ctx,code,rc)*d.c['regularizer_coefficient']
        return ce,kl,penalty,ce+lam*kl+penalty
    return objective

@torch.no_grad()
def zero_audit(m,d,contexts,path):
    m.eval();errors=[]
    for s,ids in d.pools['validation'].items():
        ctx=contexts[s]
        a=m.base((d.x[ids]-ctx.mean)/ctx.std);b=m(d.x[ids],ctx,ctx.mean.new_zeros(11))
        assert torch.allclose(a,b,atol=d.c['zero_code_atol'],rtol=d.c['zero_code_rtol'])
        errors.append(dict(session=s,n=len(ids),max_absolute_logit_error=float((a-b).abs().max())))
    write(path,dict(passed=True,atol=d.c['zero_code_atol'],rtol=d.c['zero_code_rtol'],checks=errors))

def teachers(g5,d,contexts,path,seed):
    path.mkdir(parents=True,exist_ok=True);g5.requires_grad_(False);g5.eval();g5.base.encoder.gru.train()
    fixed=tensor_hash(g5.state_dict());ref=contexts[d.reference];soft=torch.full((len(d.x),d.classes),float('nan'),device=d.device)
    summaries=[]
    for s in d.eligible:
        plan=batch_plan({s:d.pools['F'][s]},d.c['teacher']['steps_per_initialization'],40000+seed+int(s[-2:])*100,d.c['batch_size'])
        pd.DataFrame([dict(step=i+1,session=s,source_array_indices=json.dumps(ids)) for i,(_,ids) in enumerate(plan)]).to_csv(path/f'{s}_paired_plan.csv',index=False)
        candidates=[];ctx=contexts[s];lids=d.pools['L'][s]
        for order,initialization in enumerate(d.c['teacher']['initialization_order']):
            with torch.no_grad():initial=g5.code(ref,ctx) if initialization=='native' else d.mean.new_zeros(11)
            code=nn.ParameterDict({'value':nn.Parameter(initial.detach().clone())})
            def objective(i):
                ids=plan[i][1];logits=g5(d.x[ids],ctx,code['value']);ce=F.cross_entropy(logits,d.y[ids]);pen=d.c['teacher']['code_l2']*code['value'].square().mean()
                return ce,ce.new_zeros(()),pen,ce+pen
            @torch.no_grad()
            def validation():return float(F.cross_entropy(g5(d.x[lids],ctx,code['value']),d.y[lids]))
            receipt=fit(code,path/s/initialization,d.c,d.c['teacher'],d.c['teacher']['steps_per_initialization'],objective,validation)
            candidates.append((receipt['selected_validation_ce'],receipt['selected_step'],order,initialization,code['value'].detach().clone(),receipt))
        chosen=min(candidates,key=lambda q:q[:3]);ce,step,order,init,value,receipt=chosen
        ids=d.pools['S'][s]
        with torch.no_grad():soft[ids]=F.softmax(g5(d.x[ids],ctx,value)/d.c['student']['temperature'],dim=-1)
        save_checkpoint(path/f'{s}_teacher.pt',dict(code=value,selected_initialization=init,selected_step=step,local_L_CE=ce,base_g5_sha256=fixed,soft_S_indices=ids,soft_S_probabilities=soft[ids]))
        summaries.append(dict(session=s,initialization=init,step=step,L_CE=ce,F_n=len(d.pools['F'][s]),L_n=len(lids),S_n=len(ids),executed_steps=2*d.c['teacher']['steps_per_initialization'],gradient_label_exposures=2*d.c['teacher']['steps_per_initialization']*d.c['batch_size']))
        assert tensor_hash(g5.state_dict())==fixed
    pd.DataFrame(summaries).to_csv(path/'selection.csv',index=False)
    save_checkpoint(path/'soft_targets.pt',dict(probabilities=soft.detach().cpu(),eligible_sessions=d.eligible,temperature=d.c['student']['temperature']))
    return soft

def train_task(c,out,task,device):
    d=Source(c,out,task,device);root=out/'training'/task; receipts={};models={};plans={}
    for seed in c['seeds']:
        seed_all(seed);path=root/f'seed{seed}';path.mkdir(parents=True,exist_ok=True)
        base=trainable(Classifier(d.classes).to(device),'base')
        bp=d.plan('base',c['base']['steps'],1000+seed,path/'base_plan.csv')
        def objective(i):
            ids=bp[i][1];ce=F.cross_entropy(base((d.x[ids]-d.mean)/d.std),d.y[ids]);z=ce.new_zeros(());return ce,z,z,ce
        fit(base,path/'base',c,c['base'],c['base']['steps'],objective,lambda:d.validate_base(base))
        base.eval();g5=trainable(build_adapter(base,d,seed),'adapter');ctx=d.contexts(g5)
        gp=d.plan('F',c['g5']['steps'],2000+seed,path/'g5_plan.csv')
        fit(g5,path/'g5',c,c['g5'],c['g5']['steps'],adapter_objective(g5,d,ctx,gp),lambda:d.validate_adapter(g5,ctx))
        zero_audit(g5,d,ctx,path/'source_zero_equivalence.json')
        common_state=copy.deepcopy(g5.state_dict());common_basis=tensor_hash(basis_state(g5))
        soft=teachers(g5,d,ctx,path/'teachers',seed)
        extra=len(d.eligible)*2*c['teacher']['steps_per_initialization']
        sp=d.plan('S',c['student']['steps']+extra,3000+seed,path/'student_shared_plan.csv');plans[seed]=sp
        receipts[seed]={}
        for lam in c['student']['lambdas']:
            student=build_adapter(base,d,seed);student.load_state_dict(common_state);trainable(student,'generator')
            receipt=fit(student,path/f'KD_lambda{lam:g}',c,c['student'],c['student']['steps'],adapter_objective(student,d,ctx,sp,soft,lam),lambda:d.validate_adapter(student,ctx))
            assert tensor_hash(basis_state(student))==common_basis
            receipts[seed][lam]=receipt
        models[seed]=(base,common_state,ctx,common_basis)
    means={lam:float(np.mean([receipts[s][lam]['selected_validation_ce'] for s in c['seeds']])) for lam in c['student']['lambdas']}
    selected_lambda=min(means,key=lambda x:(means[x],x))
    write(root/'lambda_selection.json',dict(selected_lambda=selected_lambda,mean_selected_validation_CE={str(k):v for k,v in means.items()},rule=c['lambda_rule'],seed_receipts=receipts,selected_before_target_predictions=True))
    selected=[]
    for seed in c['seeds']:
        path=root/f'seed{seed}';base,state,ctx,common_basis=models[seed]
        step=receipts[seed][selected_lambda]['selected_step'];extra=len(d.eligible)*2*c['teacher']['steps_per_initialization']
        e=build_adapter(base,d,seed);e.load_state_dict(state);trainable(e,'generator')
        fit(e,path/'E_supervised',c,c['student'],step+extra,adapter_objective(e,d,ctx,plans[seed]),None,milestones={step,step+extra},selection=False)
        assert tensor_hash(basis_state(e))==common_basis
        assert read(path/'E_supervised/contract.json')['initial_sha256']==read(path/f'KD_lambda{selected_lambda:g}/contract.json')['initial_sha256']
        paths={'Frozen':path/'base/selected.pt','Moments':path/'base/selected.pt','G5':path/'g5/selected.pt','KDstudent':path/f'KD_lambda{selected_lambda:g}/selected.pt','E-step':path/f'E_supervised/step{step}.pt','E-label':path/f'E_supervised/step{step+extra}.pt'}
        for method,p in paths.items():selected.append(dict(task=task,seed=seed,method=method,path=str(p.relative_to(out)),sha256=digest(p),lambda_value=selected_lambda if method=='KDstudent' else 0,selected_step=load_checkpoint(p)['step']))
        write(path/'exposure_matching.json',dict(student_selected_steps=step,teacher_actual_steps=extra,D_retained_gradient_exposures=(step+extra)*c['batch_size'],E_label_steps=step+extra,E_label_gradient_exposures=(step+extra)*c['batch_size'],difference=0,E_step_steps=step,teacher_eligible_sessions=d.eligible,lambda_candidate_search_steps=2*c['student']['steps'],note='Retained path matches teacher fitting plus selected student CE. Actual lambda-search execution is reported separately; neither E point is validation selected.'))
    pd.DataFrame(selected).to_csv(root/'selected_models.csv',index=False)
    return selected

def smoke(c,out,device):
    path=out/'smoke';path.mkdir(exist_ok=True);d=Source(c,out,'position5',device);seed_all(991)
    base=trainable(Classifier(5).to(device),'base');ids=np.concatenate(list(d.pools['F'].values()))[:16]
    opt=torch.optim.Adam(base.parameters(),lr=.003);losses=[]
    for i in range(60):
        opt.zero_grad();loss=F.cross_entropy(base((d.x[ids]-d.mean)/d.std),d.y[ids]);loss.backward();opt.step();losses.append(float(loss.detach()))
    assert np.mean(losses[-5:]) < np.mean(losses[:5])*.8
    base.eval()
    with torch.no_grad():
        x=(d.x[ids[:4]]-d.mean)/d.std;p=base(x);order=torch.tensor([2,0,3,1],device=device)
        assert torch.allclose(base(x[order]),p[order],atol=2e-5,rtol=1e-5)
        assert torch.allclose(base(x[:1]),p[:1],atol=2e-5,rtol=1e-5)
    m=trainable(build_adapter(base,d,0),'adapter');ctx=d.contexts(m);zero_audit(m,d,ctx,path/'zero_equivalence.json');trainable(m,'adapter')
    fixed=tensor_hash(m.base.state_dict());plan=batch_plan(d.pools['F'],2,81)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001)
    obj=adapter_objective(m,d,ctx,plan)
    for i in range(2):
        opt.zero_grad();ce,kl,pen,total=obj(i);total.backward()
        assert all(p.grad is None for p in m.base.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
        opt.step();assert tensor_hash(m.base.state_dict())==fixed
    trainable(m,'generator');before=tensor_hash(basis_state(m));opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001)
    opt.zero_grad();obj(0)[-1].backward();opt.step();assert tensor_hash(basis_state(m))==before
    write(path/'audit.json',dict(passed=True,development_only=True,source_only=True,first5_loss=np.mean(losses[:5]),last5_loss=np.mean(losses[-5:]),trial_state_reset_and_order_pass=True,frozen_base_and_basis_pass=True,gradient_pass=True,context_shapes=[16,150,31,16],base_parameter_count=sum(p.numel() for p in base.parameters()),adapter_total=sum(p.numel() for p in m.parameters()),generator_parameter_count=sum(p.numel() for p in m.parameters() if p.requires_grad)))
    pd.DataFrame({'step':np.arange(1,61),'loss':losses}).to_csv(path/'tiny_overfit.csv',index=False)
    print('SMOKE PASSED',read(path/'audit.json'),flush=True)
