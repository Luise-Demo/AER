"""Isolated, resumable C.3 source training; never evaluates temporal test data."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import datetime as dt
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from src.body.data.reaching_phasec import digest,read_json,write_json,write_csv
from src.body.data.reaching_phasec3 import PanelData,origins
from src.body.models.reaching_phasec3 import initial_source,EncoderFactorialSource
from src.body.trainers.reaching import set_seed


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def tensor_digest(state: dict[str,torch.Tensor]) -> str:
    value=hashlib.sha256()
    for key,tensor in sorted(state.items()):
        value.update(key.encode());value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def checkpoint_save(path: Path,contents: dict) -> None:
    temporary=path.with_suffix('.pt.tmp')
    torch.save(contents,temporary);temporary.replace(path)


def fit_path(root: Path,session: str,encoder: str,family: str,seed: int,history_ms: int) -> Path:
    return root/'sources'/f'history{history_ms}'/session/encoder/family/f'seed{seed}'


def permutation(size: int,seed: int,epoch: int) -> torch.Tensor:
    generator=torch.Generator(device='cpu').manual_seed(20260914+seed*100000+epoch)
    return torch.randperm(size,generator=generator)


def window_indices(centers: torch.Tensor,history_bins: int,future_steps: int=0) -> torch.Tensor:
    return centers[:,None]+torch.arange(1-history_bins,1+future_steps,device=centers.device)[None,:]


def objective(model: EncoderFactorialSource,sequence: torch.Tensor,
              current_truth: torch.Tensor,future_truth: torch.Tensor|None) -> tuple[torch.Tensor,dict]:
    output=model(sequence[:,:model.history_bins])
    losses={'current':F.mse_loss(output['current_velocity'],current_truth)}
    if model.family!='C':
        if future_truth is None:
            raise ValueError('Future objective requires actual future labels')
        losses['future_behavior']=F.mse_loss(output['future_velocity'],future_truth)
    if model.family=='F':
        losses['latent_teacher']=F.mse_loss(output['future_latent'],model.teacher(sequence))
    return sum(losses.values()),losses


@torch.inference_mode()
def current_validation(model: EncoderFactorialSource,x: torch.Tensor,y: torch.Tensor,
                       centers: torch.Tensor,batch_size: int) -> dict:
    model.eval();predictions=[]
    for offset in range(0,len(centers),batch_size):
        selected=centers[offset:offset+batch_size]
        z=model.state(x[window_indices(selected,model.history_bins)])
        predictions.append(model.velocity_decoder(z))
    prediction=torch.cat(predictions).double();truth=y[centers].double()
    sse=((prediction-truth)**2).sum(0)
    sst=((truth-truth.mean(0))**2).sum(0)
    if not bool(torch.isfinite(sse).all()) or not bool((sst>0).all()):
        raise FloatingPointError('Nonfinite predictions or constant validation labels')
    score=1-sse/sst
    return dict(mean_r2=float(score.mean()),r2_x=float(score[0]),r2_y=float(score[1]),
                normalized_mse=float(sse.sum()/(len(truth)*2)),num_samples=len(truth))


def train_source(config: dict,data: PanelData,encoder: str,family: str,seed: int,
                 history_ms: int=400,*,device: str='cuda:0') -> dict:
    if torch.device(device).type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('Formal C.3 training requires the reserved server GPU')
    root=Path(config['outputs']['phaseC3_root']).resolve()
    destination=fit_path(root,data.session,encoder,family,seed,history_ms)
    destination.mkdir(parents=True,exist_ok=True)
    settings=config['latent_model'];history_bins=history_ms//4
    set_seed(seed,True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=initial_source(encoder,family,seed,history_bins=history_bins)
    contract=dict(session_id=data.session,encoder=encoder,family=family,seed=seed,history_ms=history_ms,
        model_code_sha256=digest(Path('src/body/models/reaching_phasec3.py')),
        trainer_code_sha256=digest(Path(__file__)),
        data_code_sha256=digest(Path('src/body/data/reaching_phasec3.py')),
        config_sha256=digest(Path('configs/reaching/phaseC3_encoder_F_audit.yaml')),
        session_contract_sha256=digest(root/'session_contracts'/f'{data.session}.json'),
        origins_sha256=digest(root/'session_contracts'/f'{data.session}_origins.npz'),
        encoder_initial_sha256=tensor_digest(model.encoder.state_dict()),
        D0_initial_sha256=tensor_digest(model.velocity_decoder.state_dict()),
        parameters=sum(p.numel() for p in model.parameters()),
        encoder_parameters=sum(p.numel() for p in model.encoder.parameters()),
        current_decoder_parameters=sum(p.numel() for p in model.velocity_decoder.parameters()),
        future_parameters=sum(p.numel() for p in model.future_heads.parameters())+
                          (sum(p.numel() for p in model.dynamics.parameters()) if model.dynamics else 0),
        validation_criterion='maximum_current_mean_axis_R2',test_used_for_training=False,
        teacher='independently_reset_fixed_window',future_horizons_ms=[64,128,256,384],
        loss_weights=dict(current=1.,future_behavior=1.,latent_teacher=1.),
        optimizer=dict(name='AdamW',learning_rate=settings['learning_rate'],weight_decay=settings['weight_decay']),
        batch_size=settings['batch_size'],epochs=settings['epochs'],patience=settings['patience'],
        shuffle='CPU randperm seed20260914+seed*100000+epoch, paired across all models',tf32=False)
    contract_path=destination/'contract.json'
    if contract_path.exists():
        assert read_json(contract_path)==contract,'Cannot resume a changed experimental contract'
    else:
        write_json(contract_path,contract)
    done=destination/'FIT_COMPLETE.json'
    if done.exists():
        report=read_json(done)
        assert report['contract_sha256']==digest(contract_path)
        assert report['checkpoint_sha256']==digest(destination/'best_checkpoint.pt')
        return report
    model=model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    best=-float('inf');stale=0;start_epoch=0;history=[];best_epoch=-1
    resume=destination/'last_checkpoint.pt'
    if resume.exists():
        saved=load_checkpoint(resume,map_location=device,weights_only=False)
        assert saved['contract_sha256']==digest(contract_path)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        start_epoch=saved['epoch']+1;best=saved['best'];stale=saved['stale']
        history=saved['history'];best_epoch=saved['best_epoch']
    arrays={}
    for name in ('train','validation'):
        split=data.aligned[name]
        step=config['phaseC3']['train_sample_step' if name=='train' else 'validation_sample_step']
        arrays[name]=(torch.as_tensor(np.ascontiguousarray(split.spikes),device=device),
            torch.as_tensor(np.ascontiguousarray(split.velocity),device=device),
            torch.as_tensor(origins(config,split,step=step),device=device))
    x,y,centers=arrays['train'];vx,vy,vc=arrays['validation']
    batch_size=int(settings['batch_size']);horizons=torch.as_tensor(model.horizons,device=device)
    began=now();torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch,int(settings['epochs'])):
        if stale>=int(settings['patience']):
            break
        started=time.monotonic();model.train()
        order=permutation(len(centers),seed,epoch)
        order_sha=hashlib.sha256(order.numpy().tobytes()).hexdigest()
        shuffled=centers[order.to(device)];sums={};count=0
        for offset in range(0,len(shuffled),batch_size):
            selected=shuffled[offset:offset+batch_size]
            sequence=x[window_indices(selected,history_bins,96 if family=='F' else 0)]
            future=y[selected[:,None]+horizons] if family!='C' else None
            optimizer.zero_grad(set_to_none=True)
            loss,parts=objective(model,sequence,y[selected],future)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),settings['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite source training loss')
            for key,value in parts.items():
                sums[key]=sums.get(key,0.)+float(value.detach())*len(selected)
            count+=len(selected)
        validation=current_validation(model,vx,vy,vc,config['phaseC3']['extraction_batch_size'])
        improved=validation['mean_r2']>best
        if improved:
            best=validation['mean_r2'];stale=0;best_epoch=epoch
        else:
            stale+=1
        row=dict(epoch=epoch,at=now(),seconds=time.monotonic()-started,train_samples=count,
            train_losses={key:value/count for key,value in sums.items()},validation_current=validation,
            improved=improved,best_epoch=best_epoch,stale_epochs=stale,shuffle_sha256=order_sha,
            last_gradient_norm=float(norm),peak_allocated_bytes=torch.cuda.max_memory_allocated())
        history.append(row)
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,best=best,
            stale=stale,best_epoch=best_epoch,history=history,contract_sha256=digest(contract_path))
        if improved:
            checkpoint_save(destination/'best_checkpoint.pt',state)
        checkpoint_save(resume,state);write_json(destination/'epochs.json',history)
        print(data.session,encoder,family,seed,history_ms,row,flush=True)
    saved=load_checkpoint(destination/'best_checkpoint.pt',map_location=device,weights_only=False)
    model.load_state_dict(saved['model'])
    validation=current_validation(model,vx,vy,vc,config['phaseC3']['extraction_batch_size'])
    assert abs(validation['mean_r2']-best)<1e-10
    report=dict(status='completed',started_at=began,finished_at=now(),session_id=data.session,
        encoder=encoder,family=family,seed=seed,history_ms=history_ms,best_epoch=best_epoch,
        epochs_completed=len(history),validation_current=validation,
        contract_sha256=digest(contract_path),checkpoint_sha256=digest(destination/'best_checkpoint.pt'),
        device_name=torch.cuda.get_device_name(),cuda_visible_devices=__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),
        tf32=False,test_performance_read=False,peak_allocated_bytes=torch.cuda.max_memory_allocated())
    write_json(done,report)
    del model,optimizer,arrays,x,y,centers,vx,vy,vc,saved
    torch.cuda.empty_cache()
    return report
