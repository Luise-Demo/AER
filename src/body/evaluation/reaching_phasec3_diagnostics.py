"""Train-fitted latent probes on genuine independent-window query states."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.signal import welch
from src.body.data.reaching_phasec import digest,read_json,write_json,write_csv
from src.body.evaluation.reaching_phasec3_extract import timeline_lookup,atomic_npz
from src.body.evaluation.reaching_phasec1_probes import fit_ridge,predict_ridge,mean_r2,SourceProjection
from src.body.evaluation.reaching_metrics import regression_metrics
from src.body.trainers.reaching_phasec3 import fit_path,now


def load_timeline(path: Path) -> dict[str,np.ndarray]:
    with np.load(path,allow_pickle=False) as stored:
        result={key:stored[key] for key in stored.files}
    ix=result['timeline_origins']
    assert ix[0]==106 and np.array_equal(np.diff(ix),np.ones(len(ix)-1,dtype=np.int64))
    assert len(result['z'])==len(ix) and result['z'].shape[1]==16
    for key in ('z','current_prediction','truth_normalized','truth_mm_s'):
        assert np.isfinite(result[key]).all()
    return result


def training_sample(origins: np.ndarray,maximum: int) -> np.ndarray:
    if len(origins)<=maximum:
        return origins.copy()
    indices=np.linspace(0,len(origins)-1,maximum).round().astype(np.int64)
    return origins[indices]


def fit_state_transforms(train: np.ndarray,*,role: str) -> dict[str,np.ndarray]:
    if role!='train':
        raise PermissionError('State transforms must use training data only')
    train=np.asarray(train,dtype=np.float64)
    mean=train.mean(0);scale=np.maximum(train.std(0),1e-8)
    covariance=np.cov(train,rowvar=False)
    values,vectors=np.linalg.eigh(covariance)
    floor=max(float(values.max())*1e-6,1e-12)
    whitening=(vectors/np.sqrt(np.maximum(values,floor)))@vectors.T
    return dict(mean=mean,scale=scale,whitening=whitening,eigenvalues=values,
                whitening_floor=np.asarray(floor))


def transform_state(z: np.ndarray,fit: dict[str,np.ndarray],mode: str) -> np.ndarray:
    z=np.asarray(z,dtype=np.float64)
    if mode=='raw':
        return z
    if mode=='train_standardized':
        return (z-fit['mean'])/fit['scale']
    if mode=='train_whitened':
        return (z-fit['mean'])@fit['whitening']
    raise ValueError(mode)


def paired_state_metrics(left: np.ndarray,right: np.ndarray,train_center: np.ndarray) -> dict:
    left=np.asarray(left,dtype=np.float64);right=np.asarray(right,dtype=np.float64)
    a=left-left.mean(0);b=right-right.mean(0)
    denominator=np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0)
    valid=denominator>1e-12
    if not valid.any():
        raise ValueError('No variable dimensions for latent autocorrelation')
    acf=np.sum(a[:,valid]*b[:,valid],axis=0)/denominator[valid]
    la=left-train_center;rb=right-train_center
    norm=np.linalg.norm(la,axis=1)*np.linalg.norm(rb,axis=1)
    cosine=np.sum(la*rb,axis=1)/np.maximum(norm,1e-12)
    return dict(autocorrelation_mean=float(acf.mean()),autocorrelation_mean_abs=float(np.abs(acf).mean()),
        autocorrelation_median=float(np.median(acf)),variable_dimensions=int(valid.sum()),
        displacement_mean=float(np.linalg.norm(right-left,axis=1).mean()),
        displacement_rmse=float(np.sqrt(np.mean((right-left)**2))),
        teacher_state_similarity_train_centered_cosine=float(cosine.mean()),n_origins=len(left))


def history_design(timeline: np.ndarray,origins: np.ndarray,length: int) -> np.ndarray:
    if length not in (1,2,4):
        raise ValueError('Predeclared history sizes are1,2,4 independent queries')
    return np.concatenate([timeline_lookup(timeline,origins-k) for k in range(length)],axis=1)


def shuffle_past(features: np.ndarray,seed: int) -> np.ndarray:
    features=features.copy()
    if features.shape[1]<=16:
        raise ValueError('No past history to shuffle')
    order=np.random.default_rng(seed).permutation(len(features))
    features[:,16:]=features[order,16:]
    return features


def latent_prediction_metrics(truth: np.ndarray,prediction: np.ndarray) -> dict:
    # Targets are in train-standard-deviation units, so RMSE is train-normalized.
    return dict(latent_mean_r2=mean_r2(truth,prediction),
        latent_nrmse_train_std=float(np.sqrt(np.mean((truth-prediction)**2))))


def ridge_select(train_x: np.ndarray,train_y: np.ndarray,val_x: np.ndarray,val_y: np.ndarray,
                 alphas: list[float]) -> tuple[np.ndarray,float,list[dict]]:
    records=[];best=-float('inf');chosen=None;chosen_alpha=None
    for alpha in alphas:
        weights=fit_ridge(train_x,train_y,float(alpha),role='source_train')
        score=mean_r2(val_y,predict_ridge(val_x,weights))
        if not np.isfinite(score):
            raise FloatingPointError('Nonfinite validation latent probe score')
        records.append(dict(alpha=float(alpha),validation_latent_mean_r2=score))
        if score>best:
            best=score;chosen=weights;chosen_alpha=float(alpha)
    return chosen,chosen_alpha,records


def behavior_rows(directory: Path,description: dict) -> list[dict]:
    timeline=load_timeline(directory/'test_timeline.npz');query=timeline['primary_origins']
    def at(key: str,h: int=0) -> np.ndarray:
        return timeline_lookup(timeline[key],query+h)
    def metric(pred: np.ndarray,h: int,path: str) -> dict:
        physical=pred.astype(np.float64)*timeline['velocity_std']+timeline['velocity_mean']
        return dict(description,split='test',path=path,horizon_ms=h*4,
            **regression_metrics(at('truth_mm_s',h),physical))
    family=description['family'];current=at('current_prediction')
    rows=[metric(current,0,{'C':'current','D':'direct','F':'learned'}[family])]
    if family=='C':
        return rows
    with np.load(directory/'test_rollouts.npz',allow_pickle=False) as stored:
        assert np.array_equal(stored['primary_origins'],query)
        for index,h in enumerate(stored['behavior_horizon_steps']):
            rows.append(metric(stored['future_prediction'][:,index],int(h),'direct' if family=='D' else 'learned'))
            if family=='F':
                rows += [metric(current,int(h),'identity'),metric(at('current_prediction',h),int(h),'teacher')]
    return rows


def diagnose_current(config: dict,session: str,encoder: str,seed: int,history_ms: int=400) -> dict:
    root=Path(config['outputs']['phaseC3_root']).resolve()
    source=fit_path(root,session,encoder,'C',seed,history_ms);directory=source/'extracted'
    extraction=read_json(directory/'EXTRACTION_COMPLETE.json')
    assert extraction['status']=='completed'
    destination=source/'diagnostics';destination.mkdir(exist_ok=True)
    done=destination/'DIAGNOSTICS_COMPLETE.json'
    if done.exists():
        report=read_json(done)
        assert report['code_sha256']==digest(Path(__file__))
        for path,expected in report['artifact_hashes'].items():
            assert digest(Path(path))==expected
        return report
    timelines={name:load_timeline(directory/f'{name}_timeline.npz') for name in ('train','validation','test')}
    query={name:data['primary_origins'] for name,data in timelines.items()}
    query['train']=training_sample(query['train'],config['phaseC3']['diagnostic_train_max_samples'])
    train=timeline_lookup(timelines['train']['z'],query['train'])
    transforms=fit_state_transforms(train,role='train')
    atomic_npz(destination/'train_state_transforms.npz',**transforms,fit_origins=query['train'])
    base=dict(session_id=session,encoder=encoder,family='C',seed=seed,history_ms=history_ms,split='test')
    acf_rows=[];psd_rows=[];spectra={};horizons=config['phaseC3']['latent_diagnostic_horizons_ms']
    for mode in ('raw','train_standardized','train_whitened'):
        z=transform_state(timelines['test']['z'],transforms,mode)
        center=transforms['mean'] if mode=='raw' else np.zeros(16)
        current=timeline_lookup(z,query['test'])
        for h in horizons:
            future=timeline_lookup(z,query['test']+h//4)
            support_ms=(history_ms//4-1)*4+28
            acf_rows.append(dict(base,normalization=mode,horizon_ms=h,
                shared_input_bins=max(0,history_ms//4-h//4),strict_raw_nonoverlap=h>support_ms,
                **paired_state_metrics(current,future,center)))
        increments=timeline_lookup(z,query['test']+1)-current
        frequency,power=welch(increments,fs=250.,axis=0,nperseg=min(2048,len(increments)))
        average=power.mean(1);total=float(np.trapz(average,frequency))
        if total<=0:
            raise ValueError('Degenerate increment spectrum')
        spectra[f'{mode}_frequency_hz']=frequency;spectra[f'{mode}_power']=average
        for index,(low,high) in enumerate(((0,2),(2,8),(8,30),(30,125))):
            mask=(frequency>=low)&((frequency<=high) if index==3 else (frequency<high))
            absolute=float(np.trapz(average[mask],frequency[mask]))
            psd_rows.append(dict(base,normalization=mode,series='observed_independent_query_increment',
                low_hz=low,high_hz=high,absolute_power=absolute,fraction_total_power=absolute/total,
                sampling_rate_hz=250,nperseg=min(2048,len(increments))))
    write_csv(destination/'latent_autocorrelation.csv',acf_rows)
    write_csv(destination/'latent_increment_psd.csv',psd_rows)
    atomic_npz(destination/'increment_spectra.npz',**spectra)
    standardized={name:transform_state(data['z'],transforms,'train_standardized') for name,data in timelines.items()}
    baseline={};linear=[];history_rows=[];selection=[];weights_archive={}
    for length in config['phaseC3']['history_probe_lengths']:
        raw={name:history_design(z,query[name],length) for name,z in standardized.items()}
        variants=['concatenated'] if length==1 else ['concatenated','train_PCA16','past_shuffled']
        for variant in variants:
            features=raw
            pca_parameters=0
            if variant=='train_PCA16':
                pca=SourceProjection.fit(raw['train'],16,role='source_train')
                features={name:pca.transform(value) for name,value in raw.items()}
                for key,value in pca.arrays().items():
                    weights_archive[f'past{length}_{key}']=value
                pca_parameters=sum(value.size for value in pca.arrays().values())
            elif variant=='past_shuffled':
                features={name:shuffle_past(value,20260914+seed*100+index) for index,(name,value) in enumerate(raw.items())}
            for h in horizons:
                targets={name:timeline_lookup(z,query[name]+h//4) for name,z in standardized.items()}
                weights,alpha,candidates=ridge_select(features['train'],targets['train'],features['validation'],
                    targets['validation'],config['phaseC3']['ridge_alphas'])
                prediction=predict_ridge(features['test'],weights)
                metrics=latent_prediction_metrics(targets['test'],prediction)
                row=dict(base,horizon_ms=h,history_queries=length,probe=variant,
                    feature_dimension=features['train'].shape[1],regression_parameters=weights.size,
                    extra_PCA_parameters=pca_parameters,selected_alpha=alpha,fit_split='train',
                    alpha_selection_split='validation',train_samples=len(query['train']),
                    validation_samples=len(query['validation']),test_samples=len(query['test']),
                    extra_past_raw_support_ms=(length-1)*4,**metrics)
                if length==1:
                    baseline[h]=metrics['latent_mean_r2'];linear.append(row.copy())
                    persistence=timeline_lookup(standardized['test'],query['test'])
                    linear.append(dict(row,probe='identity_persistence',selected_alpha=None,
                        regression_parameters=0,**latent_prediction_metrics(targets['test'],persistence)))
                row['history_gain_r2']=metrics['latent_mean_r2']-baseline[h]
                history_rows.append(row)
                selection.append(dict(history_queries=length,probe=variant,horizon_ms=h,candidates=candidates,
                    selected_alpha=alpha,selection_split='validation'))
                weights_archive[f'past{length}_{variant}_h{h}_weights']=weights
    write_csv(destination/'latent_linear_predictability.csv',linear)
    write_csv(destination/'latent_history_sufficiency.csv',history_rows)
    write_json(destination/'probe_validation_selection.json',selection)
    atomic_npz(destination/'probe_weights.npz',**weights_archive)
    # Disjoint raw support of each block includes past3queries and the512ms teacher.
    test=timelines['test'];block_steps=config['phaseC3']['canonical_block_steps']
    starts=np.arange(109,int(query['test'][-1])-block_steps+2,block_steps+238,dtype=np.int64)
    blocks=np.stack([timeline_lookup(test['z'],np.arange(s,s+block_steps)) for s in starts])
    atomic_npz(destination/'canonical_latent_blocks.npz',Z=blocks,
        block_start_origins=starts,raw_support_first=starts-109,raw_support_last=starts+block_steps-1+128,
        time_ms=np.arange(block_steps)*4)
    write_csv(destination/'canonical_metadata.csv',[dict(trial_id=f'{session}:test:origin{start}',
        entity_id='Indy',group_id=session,condition='continuous_reaching',fold_id='within_session',split='test',
        source_index=int(start),task_id='continuous_reaching',latent_time_start=0.,latent_time_step=.004,
        original_time_start=float(timeline_lookup(test['neural_times_s'],np.asarray([start]))[0]),
        original_time_step=.004,layer='independent_fixed_window_final_latent',seed=seed,
        checkpoint=extraction['checkpoint_sha256'],true_behavioral_trial=False,
        raw_support_first=int(start-109),raw_support_last=int(start+block_steps-1+128)) for start in starts])
    write_json(destination/'canonical_metadata.json',dict(entity='Indy',group=session,
        condition='continuous_reaching',axes=['block','time','latent_feature'],shape=list(blocks.shape),
        true_behavioral_trials=False,coordinates_shared_across_sessions=False,history_queries=4,
        raw_support_closed=True,raw_support_disjoint=True,normalization_fit_split='train',
        source_checkpoint_sha256=extraction['checkpoint_sha256']))
    files=[path for path in destination.iterdir() if path.is_file() and path.name!='DIAGNOSTICS_COMPLETE.json']
    report=dict(status='completed',at=now(),code_sha256=digest(Path(__file__)),
        extraction_sha256=digest(directory/'EXTRACTION_COMPLETE.json'),
        artifact_hashes={str(path):digest(path) for path in files},
        fit_split='train',selection_split='validation',evaluation_split='test',biological_causality_claimed=False)
    write_json(done,report)
    print('CURRENT DIAGNOSTICS COMPLETE',session,encoder,seed,history_ms,flush=True)
    return report
