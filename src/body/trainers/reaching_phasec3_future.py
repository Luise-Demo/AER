"""Own-coordinate oracles and Shared/Context future corrections for frozen C.3 AER."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.body.data.reaching_phasec import read_json,write_json,write_csv,digest,stable_seed,query_origins,save_episode
from src.body.models.reaching_context_adaptation import freeze,FunctionBasis
from src.body.models.reaching_phasec3_future import (source_future,new_oracle,oracle_prediction,oracle_function,
    corrected_future,fit_callable_basis,project_oracle,SharedFutureCode,ContextFutureCode)
from src.body.trainers.reaching_phasec3 import checkpoint_save,now,tensor_digest
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec3_aer import CrossExperiment
from src.body.evaluation.reaching_phasec3_extract import atomic_npz


class CrossFutureExperiment:
    def __init__(self,parent: CrossExperiment,encoder: str,family: str,kind: str,seed: int) -> None:
        self.parent=parent;self.encoder_name=encoder;self.family=family;self.kind=kind;self.seed=seed
        self.spec=parent.spec;self.device=parent.device;self.model=parent.model(encoder,family,kind,seed)
        self.current_dir=parent.directory(encoder,family,kind,seed)
        current=read_json(self.current_dir/'FIT_COMPLETE.json');cp=self.current_dir/'best_checkpoint.pt'
        assert digest(cp)==current['checkpoint_sha256']
        self.model.load_state_dict(load_checkpoint(cp,map_location=self.device,weights_only=False)['model']);freeze(self.model)
        self.base=self.model.base;self.output=self.current_dir.parent/'future';self.output.mkdir(parents=True,exist_ok=True)
        self.arrays_cache={};self.oracles={}
        paths=[Path(__file__),Path('src/body/models/reaching_phasec3_future.py'),cp,
            parent.root/'CROSS_EXECUTION_LOCK.json',Path('configs/reaching/phaseC3_cross_session.yaml')]
        self.contract=dict(fold_id=parent.fold,encoder=encoder,family=family,adapter=kind,seed=seed,
            spec=self.spec,source_checkpoint_sha256=self.model.source_checkpoint_sha256,
            current_adapter_sha256=digest(cp),teacher_neural_state_loss=False,
            dependencies={str(path.resolve()):digest(path) for path in paths})
        path=self.output/'contract.json'
        if path.exists():
            assert read_json(path)==self.contract
        else:
            write_json(path,self.contract)

    @torch.no_grad()
    def arrays(self,session: str,purpose: str,seconds: int=60,style: str='random',repeat: int=0,
               splits: tuple[str,...]=('train','validation')) -> dict:
        if purpose not in ('basis','checkpoint_selection','validation_oracle'):
            raise PermissionError('Future fitting arrays cannot access outerfold-test sessions')
        data=self.parent.data(session,purpose)
        context_seed=stable_seed('phaseC3_future_context',self.parent.fold,session,seconds,style,repeat)
        result={};directory=self.output/'arrays'/session/f'{seconds}s_{style}_{repeat}'
        context=data.context(seconds,context_seed,style)
        p=None
        for split in splits:
            key=(session,seconds,style,repeat,split)
            if key in self.arrays_cache:
                result[split]=self.arrays_cache[key];continue
            path=directory/f'{split}.npz';marker=directory/f'{split}.json'
            contract=dict(construction=self.contract,session_id=session,seconds=seconds,style=style,
                repeat=repeat,split=split,context_seed=context_seed,outer_role=self.parent.access.roles[session])
            if marker.exists():
                saved=read_json(marker);assert saved['contract']==contract and saved['sha256']==digest(path)
            else:
                maximum=self.spec['oracle_max_train_queries' if split=='train' else 'oracle_max_validation_queries']
                context,origins=data.episode(seconds,context_seed,style,split,self.spec['oracle_sample_step'],
                    directory/f'{split}_indices.npz',maximum)
                if p is None:
                    p=self.parent.infer(data,context,self.model)
                states=[];truth=[];current_predictions=[]
                for begin in range(0,len(origins),self.spec['evaluation_batch_size']):
                    x,y=data.query(split,origins[begin:begin+self.spec['evaluation_batch_size']],self.device,
                        horizons=(16,32,64,96))
                    z=self.model.state(x,p);states.append(z.cpu().numpy());truth.append(y.cpu().numpy())
                    current_predictions.append(self.base.velocity_decoder(z).cpu().numpy())
                atomic_npz(path,z=np.concatenate(states),y=np.concatenate(truth),origins=origins,
                    current_prediction=np.concatenate(current_predictions),context_intervals=context.intervals)
                write_json(marker,dict(status='completed',at=now(),contract=contract,sha256=digest(path),
                    future_neural_values_read=False,raw_input_last_index_equals_origin=True))
            with np.load(path,allow_pickle=False) as stored:
                result[split]={key:torch.as_tensor(stored[key],device=self.device) for key in ('z','y')}
                result[split]['origins']=stored['origins']
                result[split]['sha256']=digest(path)
            self.arrays_cache[key]=result[split]
        return result

    def fit_oracle(self,session: str,*,validation_session: bool=False):
        purpose='validation_oracle' if validation_session else 'basis'
        arrays=self.arrays(session,purpose)
        oracle=new_oracle(self.base);directory=self.output/'oracles'/session;directory.mkdir(parents=True,exist_ok=True)
        cp=directory/'best_checkpoint.pt';last=directory/'last_checkpoint.pt';marker=directory/'FIT_COMPLETE.json'
        contract=dict(construction=self.contract,session_id=session,validation_only_oracle=validation_session,
            arrays={split:arrays[split]['sha256'] for split in ('train','validation')})
        if marker.exists():
            report=read_json(marker);assert report['contract']==contract and report['checkpoint_sha256']==digest(cp)
            oracle.load_state_dict(load_checkpoint(cp,map_location=self.device,weights_only=False)['model'])
            oracle=freeze(oracle);self.oracles[session]=oracle;return oracle
        optimizer=torch.optim.AdamW(oracle.parameters(),lr=self.spec['learning_rate'],weight_decay=self.spec['weight_decay'])
        def validation_loss() -> float:
            with torch.no_grad():
                return float((oracle_prediction(self.base,oracle,arrays['validation']['z'])-arrays['validation']['y']).square().mean())
        best=validation_loss();history=[];stale=0;start_epoch=0;best_epoch=-1
        if not np.isfinite(best):
            raise FloatingPointError('Nonfinite source prediction before oracle fitting')
        if last.exists():
            saved=load_checkpoint(last,map_location=self.device,weights_only=False);assert saved['contract']==contract
            oracle.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
            best,history,stale,start_epoch,best_epoch=(saved[key] for key in ('best','history','stale','next_epoch','best_epoch'))
        else:
            checkpoint_save(cp,dict(model=oracle.state_dict(),contract=contract,epoch=-1,validation_loss=best))
        for epoch in range(start_epoch,self.spec['oracle_epochs']):
            if stale>=self.spec['oracle_patience']:
                break
            began=time.monotonic();losses=[];oracle.train()
            order=np.random.default_rng(stable_seed('phaseC3_future_oracle',self.parent.fold,self.seed,session,epoch)).permutation(len(arrays['train']['z']))
            for begin in range(0,len(order),self.spec['query_batch_size']):
                ix=torch.as_tensor(order[begin:begin+self.spec['query_batch_size']],device=self.device)
                optimizer.zero_grad(set_to_none=True)
                prediction=oracle_prediction(self.base,oracle,arrays['train']['z'][ix])
                loss=(prediction-arrays['train']['y'][ix]).square().mean();loss.backward()
                torch.nn.utils.clip_grad_norm_(oracle.parameters(),self.spec['gradient_clip'],error_if_nonfinite=True)
                optimizer.step();losses.append(float(loss.detach()))
            oracle.eval();score=validation_loss()
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite future oracle validation')
            if score<best-1e-7:
                best=score;stale=0;best_epoch=epoch
                checkpoint_save(cp,dict(model=oracle.state_dict(),contract=contract,epoch=epoch,validation_loss=best))
            else:
                stale+=1
            history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_loss=score,
                seconds=time.monotonic()-began,at=now()))
            checkpoint_save(last,dict(model=oracle.state_dict(),optimizer=optimizer.state_dict(),contract=contract,
                best=best,stale=stale,next_epoch=epoch+1,history=history,best_epoch=best_epoch))
            write_json(directory/'epochs.json',history)
        oracle.load_state_dict(load_checkpoint(cp,map_location=self.device,weights_only=False)['model'])
        assert all(p.grad is None for p in self.model.parameters())
        write_json(marker,dict(status='completed',at=now(),contract=contract,checkpoint_sha256=digest(cp),
            best_validation_loss=best,best_epoch=best_epoch,epochs=len(history),
            oracle_parameters=sum(p.numel() for p in oracle.parameters()),outer_fold_test_used=False,
            encoder_and_current_decoder_frozen=True))
        oracle=freeze(oracle);self.oracles[session]=oracle
        print('CROSS ORACLE',self.parent.fold,self.encoder_name,self.family,self.kind,self.seed,session,best,flush=True)
        return oracle

    @torch.no_grad()
    def source_bank(self) -> tuple[torch.Tensor,np.ndarray]:
        data=self.parent.data(self.spec['source_session'],'basis')
        available=query_origins(len(data.aligned['train'].spikes),self.parent.reference.intervals,
            step=self.spec['oracle_sample_step'])
        count=self.spec['bank_states_per_session']
        origins=np.sort(np.random.default_rng(stable_seed('phaseC3_source_bank',self.parent.fold,self.seed)).choice(available,count,replace=False))
        save_episode(self.output/'source_bank_indices.npz',self.parent.reference,origins,'train',data.session)
        p=self.parent.infer(data,self.parent.reference,self.model)
        x,_=data.query('train',origins,self.device,horizons=(0,))
        return self.model.state(x,p),origins

    def build_basis(self) -> tuple[FunctionBasis,float]:
        cp=self.output/'basis_K4.pt';marker=self.output/'BASIS_COMPLETE.json'
        if marker.exists():
            report=read_json(marker);assert report['contract']==self.contract
            assert report['checkpoint_sha256']==digest(cp)
            stored=load_checkpoint(cp,map_location=self.device,weights_only=False)['model']
            basis=freeze(FunctionBasis(stored['mean'],stored['basis']))
            return basis,report['function_scale']
        states=[];sessions=[];origins=[];oracles={}
        for session in self.parent.access.sessions('train'):
            oracle=self.fit_oracle(session);oracles[session]=oracle
            arrays=self.arrays(session,'basis')['train']
            ix=np.random.default_rng(stable_seed('phaseC3_function_bank',self.parent.fold,self.seed,session)).choice(
                len(arrays['z']),self.spec['bank_states_per_session'],replace=False)
            states.append(arrays['z'][torch.as_tensor(ix,device=self.device)])
            sessions.extend([session]*len(ix));origins.extend(arrays['origins'][ix].tolist())
        source,source_origins=self.source_bank();states.append(source)
        sessions.extend([self.spec['source_session']]*len(source));origins.extend(source_origins.tolist())
        bank=torch.cat(states)
        with torch.no_grad():
            functions=torch.stack([oracle_function(self.base,oracle,bank) for oracle in oracles.values()])
            basis,info=fit_callable_basis(bank,functions,self.spec['future_basis_rank'])
            scale=float(functions.square().mean().sqrt().clamp_min(self.spec['function_scale_floor']))
            coefficients={session:project_oracle(basis,bank,functions[index]).cpu().tolist()
                for index,session in enumerate(oracles)}
        bank_path=self.output/'function_bank.npz'
        atomic_npz(bank_path,states=bank.cpu().numpy(),state_sessions=np.asarray(sessions),
            state_origins=np.asarray(origins),oracle_sessions=np.asarray(list(oracles)),functions=functions.cpu().numpy())
        write_json(self.output/'oracle_projection_coefficients.json',coefficients)
        checkpoint_save(cp,dict(model=basis.state_dict(),contract=self.contract,info=info,bank_sha256=digest(bank_path)))
        write_json(marker,dict(status='completed',at=now(),contract=self.contract,checkpoint_sha256=digest(cp),
            bank_sha256=digest(bank_path),basis_oracle_sessions=list(oracles),function_scale=scale,
            old_basis_used=False,validation_oracles_in_basis=False,**info))
        return basis,scale

    def coefficients(self,controller,session: str,seconds: int,style: str,repeat: int) -> torch.Tensor:
        if isinstance(controller,SharedFutureCode):
            return controller()
        return controller(self.context_features(session,seconds,style,repeat))

    @torch.no_grad()
    def validate_controller(self,controller,basis: FunctionBasis) -> tuple[float,list[dict]]:
        controller.eval();rows=[]
        for session in self.parent.access.sessions('validation'):
            for seconds in self.spec['train_context_seconds']:
                arrays=self.arrays(session,'checkpoint_selection',seconds,'first',0,splits=('validation',))['validation']
                coefficients=self.coefficients(controller,session,seconds,'first',0)
                prediction=corrected_future(self.base,basis,arrays['z'],coefficients)
                for index,h in enumerate((64,128,256,384)):
                    rows.append(dict(fold_id=self.parent.fold,session_id=session,encoder=self.encoder_name,
                        family=self.family,adapter=self.kind,seed=self.seed,context_seconds=seconds,
                        horizon_ms=h,split='outer_validation_internal_validation',
                        **self.parent.physical_metrics(arrays['y'][:,index].cpu().numpy(),prediction[:,index].cpu().numpy())))
        selected=[row['mean_r2'] for row in rows if row['horizon_ms'] in self.spec['future_selection_horizons_ms']]
        return float(np.mean(selected)),rows

    def fit_controller(self,*,contextual: bool=False) -> dict:
        basis,scale=self.build_basis();name='context' if contextual else 'shared'
        if contextual:
            self.require_context_gate()
        directory=self.output/name;directory.mkdir(parents=True,exist_ok=True)
        cp=directory/'best_checkpoint.pt';last=directory/'last_checkpoint.pt';marker=directory/'FIT_COMPLETE.json'
        contract=dict(construction=self.contract,controller=name,basis_sha256=digest(self.output/'basis_K4.pt'),
            function_scale=scale,source_encoder_frozen=True,current_decoder_frozen=True,
            initialization_seed=stable_seed('phaseC3_future_controller_initialization',self.parent.fold,self.seed),
            loss='mean4horizon_behavior + .1 normalized_oracle_function_matching + .0001 coefficient_energy',
            checkpoint_selection='outer_validation128/256ms current-neural-only prediction')
        if contextual:
            contract['gate_sha256']=digest(self.parent.root/f'{self.kind.upper()}_CONTEXT_GATE.json')
        if marker.exists():
            report=read_json(marker);assert report['contract']==contract and report['checkpoint_sha256']==digest(cp)
            return report
        set_seed(contract['initialization_seed'],True)
        controller=ContextFutureCode().to(self.device) if contextual else SharedFutureCode().to(self.device)
        if contextual:
            shared=load_checkpoint(self.output/'shared'/'best_checkpoint.pt',map_location=self.device,weights_only=False)['model']
            with torch.no_grad():
                controller.head[-1].bias.copy_(shared['coefficients'])
            self.prepare_context_features(controller)
        optimizer=torch.optim.AdamW(controller.parameters(),lr=self.spec['learning_rate'],weight_decay=self.spec['weight_decay'])
        frozen=tensor_digest(self.model.state_dict());history=[];stale=0;start_epoch=0;best_epoch=-1
        best,rows=self.validate_controller(controller,basis)
        if not np.isfinite(best):
            raise FloatingPointError('Nonfinite initial shared/context future validation')
        if last.exists():
            saved=load_checkpoint(last,map_location=self.device,weights_only=False);assert saved['contract']==contract
            controller.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
            best,history,stale,start_epoch,best_epoch=(saved[key] for key in ('best','history','stale','next_epoch','best_epoch'))
        else:
            checkpoint_save(cp,dict(model=controller.state_dict(),contract=contract,epoch=-1,validation_r2=best))
            write_csv(directory/'best_validation.csv',rows)
        for session in self.parent.access.sessions('train'):
            if session not in self.oracles:
                self.fit_oracle(session)
        for epoch in range(start_epoch,self.spec['epochs']):
            if stale>=self.spec['patience']:
                break
            began=time.monotonic();losses=[];controller.train()
            order=np.random.default_rng(stable_seed('phaseC3_future_shared_order',self.parent.fold,self.seed,epoch))
            for session in order.permutation(self.parent.access.sessions('train')):
                session=str(session)
                for repeat in range(self.spec['episodes_per_session']):
                    rng=np.random.default_rng(stable_seed('phaseC3_future_shared_episode',self.parent.fold,self.seed,epoch,session,repeat))
                    seconds=int(rng.choice(self.spec['train_context_seconds']))
                    context_repeat=int(rng.integers(self.spec['cached_context_repeats']))
                    arrays=self.arrays(session,'basis',seconds,'random',context_repeat,splits=('train',))['train']
                    ix=torch.as_tensor(rng.choice(len(arrays['z']),min(self.spec['query_batch_size'],len(arrays['z'])),
                        replace=False),device=self.device)
                    z=arrays['z'][ix];y=arrays['y'][ix]
                    optimizer.zero_grad(set_to_none=True)
                    coefficients=self.coefficients(controller,session,seconds,'random',context_repeat)
                    prediction=corrected_future(self.base,basis,z,coefficients)
                    behavior=(prediction-y).square().mean()
                    with torch.no_grad():
                        target_function=oracle_function(self.base,self.oracles[session],z)
                    matching=((basis(z,coefficients)-target_function)/scale).square().mean()
                    energy=coefficients.square().mean()
                    loss=behavior+self.spec['function_matching_weight']*matching+self.spec['coefficient_penalty']*energy
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite Shared/Context future objective')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(controller.parameters(),self.spec['gradient_clip'],error_if_nonfinite=True)
                    assert all(p.grad is None for p in self.model.parameters())
                    optimizer.step();losses.append([float(v.detach()) for v in (loss,behavior,matching,energy)])
            score,rows=self.validate_controller(controller,basis)
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite Shared/Context future validation')
            if score>best+1e-6:
                best=score;stale=0;best_epoch=epoch
                checkpoint_save(cp,dict(model=controller.state_dict(),contract=contract,epoch=epoch,validation_r2=best))
                write_csv(directory/'best_validation.csv',rows)
            else:
                stale+=1
            history.append(dict(epoch=epoch,at=now(),seconds=time.monotonic()-began,
                mean_losses=np.mean(losses,axis=0).tolist(),validation_r2=score,stale_epochs=stale))
            checkpoint_save(last,dict(model=controller.state_dict(),optimizer=optimizer.state_dict(),contract=contract,
                next_epoch=epoch+1,best=best,history=history,stale=stale,best_epoch=best_epoch))
            write_json(directory/'epochs.json',history)
            print('CROSS FUTURE',name,self.parent.fold,self.encoder_name,self.family,self.kind,self.seed,epoch,score,flush=True)
        assert tensor_digest(self.model.state_dict())==frozen
        controller.load_state_dict(load_checkpoint(cp,map_location=self.device,weights_only=False)['model'])
        report=dict(status='completed',at=now(),contract=contract,checkpoint_sha256=digest(cp),
            best_validation_r2=best,best_epoch=best_epoch,epochs=len(history),source_and_adapter_unchanged=True,
            learned_coefficients=4,additional_target_specific_future_outputs=4 if contextual else 0,
            shared_trainable_parameters=sum(p.numel() for p in controller.parameters()),
            outer_fold_test_used=False)
        write_json(marker,report);return report

    @torch.no_grad()
    def validation_gate_rows(self) -> list[dict]:
        if self.family!='F':
            raise ValueError('Context eligibility is based on F residual-session variation')
        table=self.output/'context_gate_validation.csv';marker=self.output/'context_gate_validation.json'
        if marker.exists():
            record=read_json(marker);assert record['contract']==self.contract
            for filename,expected in record['artifact_hashes'].items():
                assert digest(Path(filename))==expected
            return pd.read_csv(table).to_dict('records')
        basis,_=self.build_basis();shared=SharedFutureCode().to(self.device)
        cp=self.output/'shared'/'best_checkpoint.pt'
        assert read_json(cp.parent/'FIT_COMPLETE.json')['checkpoint_sha256']==digest(cp)
        shared.load_state_dict(load_checkpoint(cp,map_location=self.device,weights_only=False)['model']);freeze(shared)
        rows=[]
        for session in self.parent.access.sessions('validation'):
            # Oracle training needs autograd despite this routine's inference-only predictions.
            with torch.enable_grad():
                oracle=self.fit_oracle(session,validation_session=True)
            arrays=self.arrays(session,'validation_oracle',60,'random',0,splits=('test',))['test']
            predictions={'oracle':oracle_prediction(self.base,oracle,arrays['z']),
                         'shared':corrected_future(self.base,basis,arrays['z'],shared())}
            for index,h in enumerate((64,128,256,384)):
                for name,prediction in predictions.items():
                    rows.append(dict(fold_id=self.parent.fold,session_id=session,encoder=self.encoder_name,
                        adapter=self.kind,seed=self.seed,context_seconds=60,horizon_ms=h,path=name,
                        split='outer_validation_internal_test',
                        **self.parent.physical_metrics(arrays['y'][:,index].cpu().numpy(),prediction[:,index].cpu().numpy())))
        write_csv(table,rows)
        files=[table,self.output/'shared'/'best_checkpoint.pt',self.output/'basis_K4.pt']
        for session in self.parent.access.sessions('validation'):
            files += [self.output/'oracles'/session/'best_checkpoint.pt',
                      self.output/'arrays'/session/'60s_random_0'/'test.npz']
        write_json(marker,dict(status='completed',at=now(),contract=self.contract,
            artifact_hashes={str(path):digest(path) for path in files},outer_fold_test_used=False))
        return rows

    def require_context_gate(self) -> None:
        path=self.parent.root/f'{self.kind.upper()}_CONTEXT_GATE.json'
        gate=read_json(path)
        if gate['status']!='locked' or gate['outer_fold_test_used'] or not gate['eligible'][self.encoder_name]:
            raise PermissionError('This encoder/adapter did not meet the predeclared validation Context gate')
        for filename,expected in gate['artifact_hashes'].items():
            assert digest(Path(filename))==expected

    @torch.no_grad()
    def neural_context_diagnostics(self,context,p,basis: FunctionBasis,shared_code: torch.Tensor) -> torch.Tensor:
        current=[];teacher=[];predictions=[]
        for chunk in context.chunks:
            raw=chunk.to(self.device);origins=torch.arange(99,len(raw),device=self.device);values=[]
            for start in range(0,len(origins),384):
                positions=origins[start:start+384,None]+torch.arange(-99,1,device=self.device)[None,:]
                values.append(self.model.state(raw[positions],p))
            z=torch.cat(values);ix=torch.arange(0,len(z)-64,self.spec['diagnostic_stride'],device=self.device)
            if not len(ix):
                continue
            current.append(self.base.velocity_decoder(z[ix]))
            teacher.append(torch.stack([self.base.velocity_decoder(z[ix+h]) for h in (16,32,64)],1))
            predictions.append(corrected_future(self.base,basis,z[ix],shared_code)[:,:3])
        if not current:
            raise ValueError('Context has insufficient separate-window support for neural diagnostics')
        cur=torch.cat(current).double();teach=torch.cat(teacher).double();pred=torch.cat(predictions).double()
        output=[]
        for index in range(3):
            observed=teach[:,index]-cur;predicted=pred[:,index]-cur
            reference_rmse=observed.square().mean().sqrt().clamp_min(1e-8)
            model_rmse=(pred[:,index]-teach[:,index]).square().mean().sqrt()
            gain=1-model_rmse/reference_rmse
            ratio=predicted.norm(dim=1).mean()/observed.norm(dim=1).mean().clamp_min(1e-8)
            cosine=torch.nn.functional.cosine_similarity(predicted,observed,dim=1,eps=1e-8).mean()
            a=pred[:,index]-pred[:,index].mean(0);b=teach[:,index]-teach[:,index].mean(0)
            correlation=((a*b).sum(0)/(a.norm(dim=0)*b.norm(dim=0)).clamp_min(1e-8)).mean()
            output.extend((gain,ratio,cosine,correlation))
        values=torch.stack(output).float()
        if not bool(torch.isfinite(values).all()):
            raise FloatingPointError('Nonfinite neural-only context diagnostics')
        return values

    @torch.no_grad()
    def context_features(self,session: str,seconds: int,style: str,repeat: int) -> torch.Tensor:
        role=self.parent.access.roles[session]
        purpose={'train':'basis','validation':'checkpoint_selection','source':'reference','fold_test':'final_evaluation'}[role]
        data=self.parent.data(session,purpose,adapter_kind=self.kind if role=='fold_test' else None)
        shared_path=self.output/'shared'/'best_checkpoint.pt'
        assert read_json(shared_path.parent/'FIT_COMPLETE.json')['checkpoint_sha256']==digest(shared_path)
        path=self.output/'context_features'/session/f'{seconds}s_{style}_{repeat}.npz'
        marker=path.with_suffix('.json')
        contract=dict(construction=self.contract,session=session,seconds=seconds,style=style,repeat=repeat,
            shared_checkpoint_sha256=digest(shared_path),basis_sha256=digest(self.output/'basis_K4.pt'),
            diagnostic_metrics=['gain','displacement_ratio','cosine','teacher_readout_correlation'],
            actual_behavior_labels_used=False,diagnostic_baseline='frozen_shared_future')
        if marker.exists():
            saved=read_json(marker);assert saved['contract']==contract and saved['sha256']==digest(path)
            with np.load(path,allow_pickle=False) as stored:
                return torch.as_tensor(stored['features'],device=self.device)
        context_seed=stable_seed('phaseC3_future_context',self.parent.fold,session,seconds,style,repeat)
        context=data.context(seconds,context_seed,style)
        p=self.parent.infer(data,context,self.model)
        basis,_=self.build_basis()
        shared=SharedFutureCode().to(self.device)
        shared.load_state_dict(load_checkpoint(shared_path,map_location=self.device,weights_only=False)['model']);freeze(shared)
        if not hasattr(self,'reference_diagnostics'):
            reference_data=self.parent.data(self.spec['source_session'],'reference')
            rp=self.parent.infer(reference_data,self.parent.reference,self.model)
            self.reference_diagnostics=self.neural_context_diagnostics(self.parent.reference,rp,basis,shared())
        diagnostics=self.neural_context_diagnostics(context,p,basis,shared())
        delta=diagnostics-self.reference_diagnostics
        features=torch.cat((p.cx,p.cz,delta,delta.abs()))
        assert features.shape==(152,) and bool(torch.isfinite(features).all())
        atomic_npz(path,features=features.cpu().numpy(),target_diagnostics=diagnostics.cpu().numpy(),
            reference_diagnostics=self.reference_diagnostics.cpu().numpy(),context_intervals=context.intervals)
        write_json(marker,dict(status='completed',at=now(),contract=contract,sha256=digest(path),
            frozen_AER_context_features=128,diagnostic_features=24,behavior_labels_used=False))
        return features

    @torch.no_grad()
    def prepare_context_features(self,controller: ContextFutureCode) -> None:
        self.require_context_gate();features=[];sources=[]
        for session in self.parent.access.sessions('train'):
            for seconds in self.spec['train_context_seconds']:
                for repeat in range(self.spec['cached_context_repeats']):
                    features.append(self.context_features(session,seconds,'random',repeat)[128:140])
                    sources.append(dict(session_id=session,context_seconds=seconds,repeat=repeat))
        values=torch.stack(features)
        scale=values.std(0,unbiased=False).clamp_min(self.spec['function_scale_floor'])
        controller.diagnostic_scale.copy_(scale)
        path=self.output/'context'/'feature_scale.json'
        record=dict(fit_split='meta_train_contexts_only',scale=scale.cpu().tolist(),sources=sources,
            gate_sha256=digest(self.parent.root/f'{self.kind.upper()}_CONTEXT_GATE.json'),
            shared_checkpoint_sha256=digest(self.output/'shared'/'best_checkpoint.pt'))
        if path.exists():
            assert read_json(path)==record
        else:
            write_json(path,record)
