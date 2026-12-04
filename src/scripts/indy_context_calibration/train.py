"""Source-only fixed-final-step training with addressable deterministic batches."""
import time
import random
from types import SimpleNamespace
import numpy as np
import torch
from src.body.data.reaching_aer_benchmark.io import NeuralReader
from src.body.models.reaching_aer_benchmark import current_model
from src.body.trainers.reaching_aer_benchmark.workflow import normalizer
from src.body.trainers.reaching_aer_benchmark.runtime import atomic_checkpoint,seed_all
from .common import *
from .data import source_item, slot_session, prefix
from .model import template,paired_model


def last_weights(model,directory,steps,device):
    record=read(directory/'complete.json'); path=directory/'last.pt'
    assert record['step']==steps and record['file_sha256']==digest(path)
    state=torch.load(path,map_location=device,weights_only=False)
    assert state['step']==steps and state['contract']==record['contract']
    model.load_state_dict(state['model']); assert tensor_hash(model.state_dict())==record['weights_sha256']
    return record


def fixed_fit(model,directory,contract,steps,loss_fn,*,interval=100,stop=None):
    directory.mkdir(parents=True,exist_ok=True); device=next(model.parameters()).device
    if (directory/'complete.json').exists():
        record=last_weights(model,directory,steps,device); assert record['contract']==contract
        return record
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.0001)
    frozen={k:t.detach().clone() for k,t in model.base.state_dict().items()} if hasattr(model,'base') else {}
    start=time.perf_counter(); at=0; trace=[]; last=directory/'last.pt'
    if last.exists():
        ck=torch.load(last,map_location=device,weights_only=False); assert ck['contract']==contract
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);at=ck['step'];trace=ck['trace']
        torch.set_rng_state(ck['torch_rng'].cpu()); np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
        if device.type=='cuda': torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
    log=directory/'attempts.jsonl'; event(log,kind='start',resume_at=at)
    model.train()
    if frozen: model.base.eval(); model.base.encoder.gru.train()
    for idx in range(at,steps):
        step=idx+1; optimizer.zero_grad(set_to_none=True)
        pred,y,penalty=loss_fn(model,idx); assert pred.shape==y.shape and y.ndim==2 and y.shape[1]==2
        mse=torch.nn.functional.mse_loss(pred,y);loss=mse+penalty
        if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at {step}')
        loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        if frozen and any(p.grad is not None or p.requires_grad for p in model.base.parameters()): raise RuntimeError('Base trainable')
        event(log,kind='update_attempt',step=step,batch=len(y));optimizer.step()
        if step%interval==0 or step==steps or step==stop:
            for k,t in frozen.items(): assert torch.equal(t,model.base.state_dict()[k])
            trace.append(dict(step=step,mse=float(mse.detach()),penalty=float(penalty.detach())))
            atomic_checkpoint(last,dict(model=model.state_dict(),contract=contract,optimizer=optimizer.state_dict(),step=step,trace=trace,
                torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None))
            event(log,kind='committed',step=step)
            if step==stop and step<steps: return None
    model.eval(); ck=torch.load(last,map_location=device,weights_only=False);assert ck['step']==steps
    model.load_state_dict(ck['model']); after=tensor_hash(model.state_dict())
    assert after==tensor_hash(ck['model']) and all(torch.equal(t,model.base.state_dict()[k]) for k,t in frozen.items())
    attempts=[r for r in map(json.loads,log.read_text().splitlines()) if r['kind']=='update_attempt']
    assert {r['step'] for r in attempts}==set(range(1,steps+1))
    info=dict(status='complete',step=steps,contract=contract,file_sha256=digest(last),weights_sha256=after,
              attempts=len(attempts),effective_exposures=steps*contract['batch_size'],attempted_exposures=sum(r['batch'] for r in attempts),
              frozen_tensors={k:tensor_hash({k:t}) for k,t in frozen.items()},trace=trace,utc=timestamp())
    if device.type=='cuda': info.update(resources(start))
    write_json(directory/'complete.json',info,exclusive=True)
    return last_weights(model,directory,steps,device)


def stats_tensors(stats,dev): return [torch.as_tensor(stats[k],device=dev) for k in ('neural_mean','neural_std','velocity_mean','velocity_std')]


def train_seed(out,seed,lock,dev):
    cfg=inputs(out); plan=read(out/'B/plans/steps.json')[str(seed)]; batch=cfg['batch_size']
    task=out/'B/models'/f'seed{seed}'; task.mkdir(parents=True,exist_ok=True)
    src=SOURCES[0]; base_log=AccessLedger(task/'base_access.jsonl',{src:'train'},'B_base')
    with np.load(out/'B/plans/base.npz') as f:
        data=source_item(src,f['relative_ms'],(60000,180000),base_log,dev,base=True,expected_indices=f['position_indices'])
    stats=normalizer([SimpleNamespace(counts=data.counts.cpu(),y=data.y.cpu(),sid=src,animal='indy')],balanced=True)
    confirmed(task/'normalization.json',stats);nm,ns,ym,ys=stats_tensors(stats,dev)
    seed_all(seed); base=current_model().to(dev)
    def base_objective(m,idx):
        start=plan['base_starts'][idx]; ids=slice(start,start+batch)
        x=data.x(ids)
        return m.velocity_decoder(m.encoder((x-nm)/ns)[:,-1]),(data.y[ids]-ym)/ys,x.new_zeros(())
    base_contract=dict(part='B',seed=seed,stage='base',source=[src],batch_size=batch,protocol=lock,normalization=digest(task/'normalization.json'))
    torch.cuda.reset_peak_memory_stats(); record=fixed_fit(base,task/'base',base_contract,cfg['steps_base'],base_objective)
    base.eval().requires_grad_(False); bh=record['weights_sha256']; assert tensor_hash(base.state_dict())==bh
    initial=template(base,stats,seed).to(dev); init_hash=tensor_hash(initial.state_dict())
    del data
    for n in (1,6):
        pool=SOURCES[:n]; name=f'n{n}'; root=task/name
        ledger=AccessLedger(root/'source_access.jsonl',dict.fromkeys(pool,'train'),f'B_{name}')
        readers={s:NeuralReader(dataset(s),TC,ledger) for s in pool};ref=prefix(readers[src],32,dev)
        ctx={sid:prefix(r,60,dev) for sid,r in readers.items()};slots=[]
        for j in range(24):
            sid=slot_session(n,j); offset=180000+5000*j
            with np.load(out/f'B/plans/{name}_slot{j:02d}.npz') as f:
                slot=source_item(sid,f['relative_ms'],(offset,offset+5000),ledger,dev,expected_indices=f['position_indices'])
            slots.append(slot)
        for group,gname in GROUPS.items():
            directory=root/gname;directory.mkdir(parents=True,exist_ok=True)
            seed_all(seed);m,checks=paired_model(base,stats,group,initial);m=m.to(dev)
            confirmed(directory/'initialization.json',dict(seed=seed,template_sha256=init_hash,tensors=checks))
            train_contract=dict(part='B',seed=seed,stage=gname,source=pool,batch_size=batch,protocol=lock,base_step=record['step'],
                base_file=record['file_sha256'],base_weights=bh,normalization=digest(task/'normalization.json'),plan=identity(plan['slot_order']),init=digest(directory/'initialization.json'))
            assert tensor_hash(m.base.state_dict())==bh
            r=m.features(ref,src,bh); cc={s:m.features(c,s,bh) for s,c in ctx.items()}
            confirmed(directory/'context_cache_keys.json',dict(reference=r.key,contexts={s:c.key for s,c in cc.items()}))
            def objective(model,idx):
                j=plan['slot_order'][idx];data_slot=slots[j];c=cc[slot_session(n,j)]
                emb=model.embedding(r) if group!=1 else None
                p=model.state(r,c,emb);pr=model.state(r,r,emb)
                diag,mix=model.channel_penalties(p)
                penalty=(model.parameter_penalty(p)+model.parameter_penalty(pr)+diag+mix)*cfg['regularization']
                return model.predict(data_slot.x(slice(None)),p),(data_slot.y-ym)/ys,penalty
            torch.cuda.reset_peak_memory_stats(); result=fixed_fit(m,directory,train_contract,cfg['steps_adapter'],objective)
            assert result['effective_exposures']==192000 and tensor_hash(m.base.state_dict())==bh
            print(f'finished seed={seed} {name} {gname} step={result["step"]}',flush=True)
            del m,r,cc
        del slots,ctx,ref


if __name__=='__main__':
    args=arguments('Train B on registered sources only',lambda p:p.add_argument('--seed',type=int,choices=range(3),required=True))
    train_seed(args.out,args.seed,protocol(args.out),cuda(True))
