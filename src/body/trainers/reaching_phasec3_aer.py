"""C.3 current-only common/native AER; future and fold-test are separate stages."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from src.body.data.reaching_phasec import NeuralContext,read_json,write_json,write_csv,digest,stable_seed
from src.body.data.reaching_phasec3_cross import CrossAccess,CrossSession,verify_lock
from src.body.models.reaching_phasec3 import initial_source
from src.body.models.reaching_phasec3_aer import MatchedEncoderAER
from src.body.trainers.reaching_phasec3 import fit_path,checkpoint_save,tensor_digest,now
from src.body.trainers.reaching import set_seed
from src.body.evaluation.reaching_metrics import regression_metrics


class CrossExperiment:
    def __init__(self,config: dict,root: Path,fold: str) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError('C.3 cross-session neural computation requires reserved GPU')
        verify_lock(root/'CROSS_EXECUTION_LOCK.json','locked')
        self.config,self.root,self.fold=config,root,fold
        self.spec=config['phaseC3_cross'];self.device=torch.device('cuda:0')
        self.access=CrossAccess(root,fold);self.data_cache={};self.latent_cache={};self.reference_verified=False
        self.source_contract=read_json(root/'SOURCE_NORMALIZATION_CONTRACT.json')
        with np.load(root/'source_reference_context.npz',allow_pickle=False) as stored:
            self.reference=NeuralContext(tuple(torch.as_tensor(stored[key],device=self.device)
                for key in sorted(stored.files) if key.startswith('chunk_')),stored['intervals'],32.)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

    def data(self,session: str,purpose: str,*,adapter_kind: str|None=None) -> CrossSession:
        self.access.check(session,purpose,adapter_kind=adapter_kind)
        if session not in self.data_cache:
            self.data_cache[session]=CrossSession(self.config,session,self.source_contract,self.root)
        if session==self.spec['source_session'] and not self.reference_verified:
            for raw,(begin,end) in zip(self.reference.chunks,self.reference.intervals):
                # NeuralContext stores interval [begin,end) after removing the
                # seven bins whose count lookback precedes begin.
                np.testing.assert_array_equal(
                    raw.cpu().numpy(),self.data_cache[session].raw['train'].spikes[int(begin)+7:int(end)])
            self.reference_verified=True
        return self.data_cache[session]

    def model(self,encoder: str,family: str,kind: str,seed: int) -> MatchedEncoderAER:
        path=fit_path(self.root.parent,self.spec['source_session'],encoder,family,seed,400)/'best_checkpoint.pt'
        complete=read_json(path.parent/'FIT_COMPLETE.json');assert digest(path)==complete['checkpoint_sha256']
        base=initial_source(encoder,family,seed)
        base.load_state_dict(load_checkpoint(path,map_location='cpu',weights_only=False)['model'])
        set_seed(stable_seed('phaseC3_AER_initialization',self.fold,seed),True)
        model=MatchedEncoderAER(base,self.source_contract['normalization'],kind,
            budget=self.spec['target_output_budget'],rank=self.spec['operator_basis_rank'],
            width=self.spec['context_width'],hidden=self.spec['context_head_width']).to(self.device)
        model.source_checkpoint_sha256=digest(path)
        return model

    def directory(self,encoder: str,family: str,kind: str,seed: int) -> Path:
        return self.root/self.fold/f'{encoder}_{family}_{kind}'/f'seed{seed}'/'current_adapter'

    @torch.no_grad()
    def frozen_timeline(self,data: CrossSession,model: MatchedEncoderAER) -> np.ndarray:
        key=(model.source_checkpoint_sha256,data.session)
        if key in self.latent_cache:
            return self.latent_cache[key]
        directory=self.root/'frozen_context_states'/key[0]/data.session;directory.mkdir(parents=True,exist_ok=True)
        path=directory/'train_z.npy';marker=directory/'train_z.json'
        contract=dict(source_checkpoint_sha256=key[0],session_id=data.session,
            normalization_sha256=digest(self.root/'SOURCE_NORMALIZATION_CONTRACT.json'),
            preprocessing_fingerprint=data.loaded.metadata['fingerprint'],
            source_model_code_sha256=digest(Path('src/body/models/reaching_phasec3.py')),
            first_origin=106,last_origin=len(data.aligned['train'].spikes)-1,
            history_bins=100,split='train',behavior_labels_used=False)
        if marker.exists():
            saved=read_json(marker);assert saved['contract']==contract and saved['sha256']==digest(path)
        else:
            model.base.eval()
            x=torch.as_tensor(data.raw['train'].spikes[:len(data.aligned['train'].spikes)],device=self.device)
            x=model.normalize_source(x);n=len(x)
            values=np.empty((n-106,16),dtype=np.float32)
            offsets=torch.arange(-99,1,device=self.device)
            for begin in range(106,n,512):
                centers=torch.arange(begin,min(n,begin+512),device=self.device)
                values[begin-106:begin-106+len(centers)]=model.base.state(x[centers[:,None]+offsets]).cpu().numpy()
            temporary=path.with_suffix('.npy.tmp')
            with temporary.open('wb') as handle:
                np.save(handle,values,allow_pickle=False)
            temporary.replace(path)
            write_json(marker,dict(status='completed',at=now(),contract=contract,sha256=digest(path),
                independent_queries=True,query_count=n-106,device=torch.cuda.get_device_name()))
            del x,values
        values=np.load(path,mmap_mode='r',allow_pickle=False);self.latent_cache[key]=values
        return values

    def context_latents(self,data: CrossSession,context: NeuralContext,model: MatchedEncoderAER) -> list[torch.Tensor]:
        timeline=self.frozen_timeline(data,model);result=[]
        assert len(context.chunks)==len(context.intervals)
        for raw,(begin,end) in zip(context.chunks,context.intervals):
            assert int(end)-int(begin)==len(raw)+7 and len(raw)>=100
            # raw[0] is global begin+7, so its first 100-bin window ends at
            # global begin+106; frozen cache row is global origin minus 106.
            values=np.array(timeline[int(begin):int(end)-106],copy=True)
            assert len(values)==len(raw)-99
            result.append(torch.as_tensor(values,device=self.device))
        return result

    def infer(self,data: CrossSession,context: NeuralContext,model: MatchedEncoderAER):
        reference_data=self.data(self.spec['source_session'],'reference')
        rz=self.context_latents(reference_data,self.reference,model)
        tz=self.context_latents(data,context,model)
        return model.infer(self.reference,context.to(self.device),reference_latents=rz,target_latents=tz)

    def physical_metrics(self,truth: np.ndarray,prediction: np.ndarray) -> dict:
        normalization=self.source_contract['normalization']
        mean=np.asarray(normalization['velocity_mean']);scale=np.asarray(normalization['velocity_std'])
        return regression_metrics(truth.astype(np.float64)*scale+mean,prediction.astype(np.float64)*scale+mean)

    @torch.no_grad()
    def validate(self,model: MatchedEncoderAER,seed: int,directory: Path) -> tuple[float,list[dict]]:
        model.eval();rows=[]
        for session in self.access.sessions('validation'):
            data=self.data(session,'checkpoint_selection')
            for seconds in self.spec['train_context_seconds']:
                context,origins=data.episode(seconds,stable_seed('phaseC3_validation',self.fold,session,seconds),
                    'first','validation',self.spec['validation_sample_step'],
                    directory/'validation_indices'/f'{session}_{seconds}.npz')
                p=self.infer(data,context,model);truth=[];predictions=[]
                for begin in range(0,len(origins),self.spec['evaluation_batch_size']):
                    x,y=data.query('validation',origins[begin:begin+self.spec['evaluation_batch_size']],
                        self.device,horizons=(0,))
                    z=model.state(x,p);predictions.append(model.base.velocity_decoder(z).cpu().numpy())
                    truth.append(y[:,0].cpu().numpy())
                rows.append(dict(fold_id=self.fold,session_id=session,seed=seed,context_seconds=seconds,
                    horizon_ms=0,split='validation',**self.physical_metrics(np.concatenate(truth),np.concatenate(predictions))))
        return float(np.mean([row['mean_r2'] for row in rows])),rows

    def fit(self,encoder: str,family: str,kind: str,seed: int) -> dict:
        model=self.model(encoder,family,kind,seed);directory=self.directory(encoder,family,kind,seed)
        directory.mkdir(parents=True,exist_ok=True)
        best_path=directory/'best_checkpoint.pt';last=directory/'last_checkpoint.pt';marker=directory/'FIT_COMPLETE.json'
        files=[Path(__file__),Path('src/body/models/reaching_phasec3_aer.py'),
            Path('src/body/data/reaching_phasec3_cross.py'),self.root/'CROSS_EXECUTION_LOCK.json']
        contract=dict(fold_id=self.fold,encoder=encoder,family=family,adapter=kind,seed=seed,spec=self.spec,
            source_checkpoint_sha256=model.source_checkpoint_sha256,
            dependencies={str(path.resolve()):digest(path) for path in files},objective='current_only',
            future_parameters_frozen=True,fold_test_used=False,tf32=False)
        if marker.exists():
            report=read_json(marker)
            assert report['contract']==contract and report['checkpoint_sha256']==digest(best_path)
            return report
        parameters=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(parameters,lr=self.spec['learning_rate'],weight_decay=self.spec['weight_decay'])
        frozen=tensor_digest(model.base.state_dict())
        initial=model.modulation_audit();assert initial['independent_operator_directions']==11
        best=-float('inf');stale=0;start_epoch=0;history=[];best_epoch=-1
        if last.exists():
            saved=load_checkpoint(last,map_location=self.device,weights_only=False);assert saved['contract']==contract
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
            best,stale,start_epoch,history,best_epoch=(saved[key] for key in ('best','stale','next_epoch','history','best_epoch'))
        for epoch in range(start_epoch,self.spec['epochs']):
            if stale>=self.spec['patience']:
                break
            began=time.monotonic();losses=[]
            order=np.random.default_rng(stable_seed('phaseC3_AER_order',self.fold,seed,epoch))
            for session in order.permutation(self.access.sessions('train')):
                session=str(session);data=self.data(session,'training')
                for repeat in range(self.spec['episodes_per_session']):
                    episode_seed=stable_seed('phaseC3_AER_episode',self.fold,seed,epoch,session,repeat)
                    seconds=int(np.random.default_rng(episode_seed).choice(self.spec['train_context_seconds']))
                    context,origins=data.episode(seconds,episode_seed,'random','train',self.spec['training_sample_step'],
                        directory/'indices'/f'e{epoch}_{session}_{repeat}.npz',self.spec['query_batch_size'])
                    # Prime frozen context states before changing GRU mode for autograd.
                    self.frozen_timeline(data,model)
                    reference_data=self.data(self.spec['source_session'],'reference')
                    self.frozen_timeline(reference_data,model)
                    model.train();model.base.eval()
                    if encoder=='GRU':
                        model.base.encoder.gru.train(True)
                    optimizer.zero_grad(set_to_none=True)
                    p=self.infer(data,context,model)
                    x,y=data.query('train',origins,self.device,horizons=(0,))
                    z=model.state(x,p);current=F.mse_loss(model.base.velocity_decoder(z),y[:,0])
                    reference_p=self.infer(reference_data,self.reference,model)
                    identity=model.penalty(reference_p)[0];trust,diagonal,mixing=model.penalty(p)
                    loss=(current+self.spec['source_identity_weight']*identity+self.spec['target_trust_weight']*trust+
                        self.spec['channel_diagonal_weight']*diagonal+self.spec['channel_mixing_weight']*mixing)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite C.3 AER training loss')
                    loss.backward()
                    assert all(p.grad is None for p in model.base.parameters())
                    norm=torch.nn.utils.clip_grad_norm_(parameters,self.spec['gradient_clip'],error_if_nonfinite=True)
                    optimizer.step();losses.append([float(v.detach()) for v in (loss,current,identity,trust,diagonal,mixing)])
            score,rows=self.validate(model,seed,directory)
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite C.3 AER validation')
            if score>best+1e-6:
                best=score;stale=0;best_epoch=epoch
                checkpoint_save(best_path,dict(model=model.state_dict(),contract=contract,epoch=epoch,validation_r2=score))
                write_csv(directory/'best_validation.csv',rows)
            else:
                stale+=1
            history.append(dict(epoch=epoch,at=now(),seconds=time.monotonic()-began,validation_current_r2=score,
                mean_losses=np.mean(losses,axis=0).tolist(),last_gradient_norm=float(norm),stale_epochs=stale))
            checkpoint_save(last,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),contract=contract,
                next_epoch=epoch+1,best=best,stale=stale,history=history,best_epoch=best_epoch))
            write_json(directory/'epochs.json',history)
            print('CROSS CURRENT',self.fold,encoder,family,kind,seed,epoch,score,flush=True)
        assert tensor_digest(model.base.state_dict())==frozen
        model.load_state_dict(load_checkpoint(best_path,map_location=self.device,weights_only=False)['model'])
        report=dict(status='completed',at=now(),contract=contract,checkpoint_sha256=digest(best_path),
            best_validation_r2=best,best_epoch=best_epoch,epochs=len(history),source_parameters_unchanged=True,
            initial_modulation_audit=initial,final_modulation_audit=model.modulation_audit(),
            device=torch.cuda.get_device_name(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
        write_json(marker,report);return report
