"""Locked common/native cross-session evaluation and validation-only Context gate."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.body.data.reaching_phasec import digest,read_json,write_json,write_csv,stable_seed,query_origins,save_episode
from src.body.data.reaching_phasec3_cross import verify_lock
from src.body.models.reaching_context_adaptation import freeze
from src.body.models.reaching_phasec3_future import source_future,corrected_future,SharedFutureCode,ContextFutureCode
from src.body.trainers.reaching_phasec3 import now
from src.body.evaluation.reaching_phasec3_extract import atomic_npz


def context_gate(rows: pd.DataFrame,config: dict) -> dict:
    if set(rows.split)!={'outer_validation_internal_test'} or set(rows.seed)!={0,1,2}:
        raise PermissionError('Context gate requires allseeds and outer-validation-only oracle evidence')
    if rows.adapter.nunique()!=1:
        raise ValueError('Lock common and native Context gates separately')
    spec=config['phaseC3_cross'];rows=rows[rows.context_seconds.eq(60)&rows.horizon_ms.isin([128,256])]
    keys=['adapter','encoder','fold_id','session_id','seed','horizon_ms','path']
    if rows.duplicated(keys).any() or not np.isfinite(rows.mean_r2).all():
        raise ValueError('Duplicate/nonfinite Context gate evidence')
    grouped=rows.groupby(['adapter','encoder','fold_id','session_id','path']).agg(
        mean_r2=('mean_r2','mean'),count=('mean_r2','size'))
    if not grouped['count'].eq(6).all():
        raise ValueError('Each gate cell requires3seeds×2horizons')
    pivot=grouped.mean_r2.unstack('path').reset_index()
    assert set(pivot.columns)>={'oracle','shared'} and not pivot[['oracle','shared']].isna().any().any()
    pivot['gain']=pivot.oracle-pivot.shared
    details=[];eligible={}
    for encoder in ('GRU','TCN'):
        count=0
        for fold in ('fold1','fold2','fold3'):
            values=pivot[pivot.encoder.eq(encoder)&pivot.fold_id.eq(fold)].gain.to_numpy()
            if len(values)<2:
                raise ValueError('Each gate fold needs at least2validation sessions')
            mean=float(values.mean());sd=float(values.std(ddof=1))
            passed=mean>spec['context_F_gate_mean_oracle_gain'] and sd>spec['context_F_gate_session_sd']
            count+=int(passed)
            details.append(dict(encoder=encoder,fold_id=fold,n_validation_sessions=len(values),mean_oracle_gain=mean,
                session_gain_sd=sd,ddof=1,passed=passed))
        eligible[encoder]=count>=spec['context_F_gate_required_folds']
    return dict(status='locked',at=now(),eligible=eligible,fold_details=details,
        outer_fold_test_used=False,source='F models only; matched Context-Head follows the same gate',
        seed_horizon_average_before_session_variation=True,
        thresholds=dict(mean_gain=spec['context_F_gate_mean_oracle_gain'],session_sd=spec['context_F_gate_session_sd'],
                        required_folds=spec['context_F_gate_required_folds']))


@torch.no_grad()
def evaluate_case(experiment) -> list[dict]:
    exp=experiment;parent=exp.parent;kind=exp.kind
    lock_path=parent.root/f'{kind.upper()}_CROSS_MODELS_LOCK.json';verify_lock(lock_path,'locked')
    destination=exp.current_dir.parent/'evaluation';destination.mkdir(parents=True,exist_ok=True)
    done=destination/'EVALUATION_COMPLETE.json';table_path=destination/'performance.csv'
    if done.exists():
        report=read_json(done);assert report['lock_sha256']==digest(lock_path)
        for path,expected in report['artifact_hashes'].items():
            assert digest(Path(path))==expected
        return pd.read_csv(table_path).to_dict('records')
    basis,_=exp.build_basis();shared=SharedFutureCode().to(exp.device)
    shared.load_state_dict(load_checkpoint(exp.output/'shared'/'best_checkpoint.pt',map_location=exp.device,weights_only=False)['model']);freeze(shared)
    gate=read_json(parent.root/f'{kind.upper()}_CONTEXT_GATE.json');contextual=None
    if gate['eligible'][exp.encoder_name]:
        contextual=ContextFutureCode().to(exp.device)
        cp=exp.output/'context'/'best_checkpoint.pt'
        assert read_json(cp.parent/'FIT_COMPLETE.json')['checkpoint_sha256']==digest(cp)
        contextual.load_state_dict(load_checkpoint(cp,map_location=exp.device,weights_only=False)['model']);freeze(contextual)
    rows=[];artifacts={}
    for session in parent.access.sessions('fold_test'):
        data=parent.data(session,'final_evaluation',adapter_kind=kind)
        for seconds in (60,30):
            scenarios=[('first',0)]+[('random',repeat) for repeat in range(3)]
            for style,repeat in scenarios:
                context_seed=stable_seed('phaseC3_future_context',parent.fold,session,seconds,style,repeat)
                context=data.context(seconds,context_seed,style)
                origins=query_origins(len(data.aligned['test'].spikes),step=parent.spec['evaluation_sample_step'])
                path=destination/'predictions'/f'{session}_{seconds}s_{style}_{repeat}.npz'
                index_path=path.with_name(path.stem+'_indices.npz')
                save_episode(index_path,context,origins,'test',session)
                artifacts[str(index_path)]=digest(index_path)
                p=parent.infer(data,context,exp.model)
                future_codes={'shared':shared()}
                if contextual is not None:
                    future_codes['context']=exp.coefficients(contextual,session,seconds,style,repeat)
                predictions={name:[] for name in ('identity','source','shared')}
                if contextual is not None:
                    predictions['context']=[]
                truth=[]
                for begin in range(0,len(origins),parent.spec['evaluation_batch_size']):
                    x,y=data.query('test',origins[begin:begin+parent.spec['evaluation_batch_size']],exp.device)
                    z=exp.model.state(x,p);current=exp.base.velocity_decoder(z)
                    prediction={'identity':current[:,None].expand(-1,4,-1),'source':source_future(exp.base,z)}
                    prediction.update({name:corrected_future(exp.base,basis,z,code) for name,code in future_codes.items()})
                    for name,value in prediction.items():
                        predictions[name].append(torch.cat((current[:,None],value),1).cpu().numpy())
                    truth.append(y.cpu().numpy())
                truth=np.concatenate(truth);predictions={name:np.concatenate(value) for name,value in predictions.items()}
                for name,prediction in predictions.items():
                    np.testing.assert_array_equal(prediction[:,0],predictions['identity'][:,0])
                    for index,h in enumerate((0,64,128,256,384)):
                        row=dict(fold_id=parent.fold,session_id=session,encoder=exp.encoder_name,family=exp.family,
                            adapter=kind,seed=exp.seed,context_seconds=seconds,context_style=style,context_repeat=repeat,
                            path=name,horizon_ms=h,split='outer_fold_test_internal_test',
                            current_target_outputs=12,future_target_outputs=4 if name=='context' else 0,
                            **parent.physical_metrics(truth[:,index],prediction[:,index]))
                        rows.append(row)
                arrays=dict(truth=truth,origins=origins,horizons_ms=np.asarray([0,64,128,256,384]),
                    context_intervals=context.intervals,current_code=p.a_e.cpu().numpy(),alpha_o=p.alpha_o.cpu().numpy(),
                    shared_future_code=future_codes['shared'].cpu().numpy(),
                    **{f'prediction_{name}':value for name,value in predictions.items()})
                if 'context' in future_codes:
                    arrays['context_future_code']=future_codes['context'].cpu().numpy()
                atomic_npz(path,**arrays);artifacts[str(path)]=digest(path)
                print('CROSS TEST',parent.fold,exp.encoder_name,exp.family,kind,exp.seed,session,seconds,style,repeat,flush=True)
    write_csv(table_path,rows);artifacts[str(table_path)]=digest(table_path)
    write_json(done,dict(status='completed',at=now(),lock_sha256=digest(lock_path),artifact_hashes=artifacts,
        h0_bitwise_identical_across_future_paths=True,all_current_encoders_and_decoders_frozen=True,
        offline_frozen_context_cache_not_deployment_latency=True,
        only_selected_context_windows_fed_to_context_encoder=True))
    return rows
