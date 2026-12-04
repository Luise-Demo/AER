"""Frozen C.3 F/identity/independent-teacher diagnostics in each model's coordinates."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from src.body.data.reaching_phasec import digest,read_json,write_json,write_csv
from src.body.evaluation.reaching_phasec3_extract import timeline_lookup,atomic_npz
from src.body.evaluation.reaching_phasec3_diagnostics import load_timeline,training_sample,fit_state_transforms,transform_state
from src.body.evaluation.f_timescale_metrics import transition_metric_rows,increment_psd
from src.body.evaluation.f_structural_pipeline import residual_statistics
from src.body.trainers.reaching_phasec3 import fit_path,now


def diagnose_flow(config: dict,session: str,encoder: str,seed: int,history_ms: int=400) -> dict:
    root=Path(config['outputs']['phaseC3_root']).resolve()
    source=fit_path(root,session,encoder,'F',seed,history_ms);directory=source/'extracted'
    extraction=read_json(directory/'EXTRACTION_COMPLETE.json');assert extraction['status']=='completed'
    destination=source/'diagnostics';destination.mkdir(exist_ok=True)
    done=destination/'FLOW_DIAGNOSTICS_COMPLETE.json'
    if done.exists():
        report=read_json(done)
        assert report['code_sha256']==digest(Path(__file__))
        for path,expected in report['artifact_hashes'].items():
            assert digest(Path(path))==expected
        return report
    train=load_timeline(directory/'train_timeline.npz');test=load_timeline(directory/'test_timeline.npz')
    train_origins=training_sample(train['primary_origins'],config['phaseC3']['diagnostic_train_max_samples'])
    train_z=timeline_lookup(train['z'],train_origins);transforms=fit_state_transforms(train_z,role='train')
    atomic_npz(destination/'train_state_transforms.npz',**transforms,fit_origins=train_origins)
    query=test['primary_origins'];current=timeline_lookup(test['z'],query)
    with np.load(directory/'test_rollouts.npz',allow_pickle=False) as stored:
        assert np.array_equal(stored['primary_origins'],query)
        learned=stored['learned_z'];horizons=stored['transition_horizon_steps']
    teacher=np.stack([timeline_lookup(test['z'],query+h) for h in horizons],axis=1)
    rows=[];residual_rows=[];psd_rows=[];spectra={};residual_arrays={}
    base=dict(session_id=session,encoder=encoder,family='F',seed=seed,history_ms=history_ms,split='test')
    speed=np.linalg.norm(timeline_lookup(test['truth_mm_s'],query),axis=1)
    acf_lags=[1,4,8,16,32,64,96,100,107,128]
    for mode in ('raw','train_standardized','train_whitened'):
        cur=transform_state(current,transforms,mode);tr=transform_state(train_z,transforms,mode)
        teach=transform_state(teacher,transforms,mode);pred=transform_state(learned,transforms,mode)
        weight=test['decoder_weight'].astype(np.float64)
        if mode=='train_standardized':
            weight=weight*transforms['scale'][None,:]
        elif mode=='train_whitened':
            weight=weight@np.linalg.inv(transforms['whitening']).T
        for result in transition_metric_rows(cur,teach,pred,weight,horizons):
            rows.append(dict(base,normalization=mode,horizon_ms=int(result['horizon_steps'])*4,**result))
        result,details=residual_statistics(cur,pred[:,0],teach[:,0],tr,speed,acf_lags)
        residual_rows.append(dict(base,normalization=mode,residual_horizon_ms=4,**result))
        for key,value in details.items():
            residual_arrays[f'{mode}_{key}']=value
        spectrum,bands=increment_psd(teach[:,0]-cur,pred[:,0]-cur,sampling_rate_hz=250.,
            bands_hz=((0,2),(2,8),(8,30),(30,125)))
        for key,value in spectrum.items():
            spectra[f'{mode}_{key}']=value
        for band in bands:
            psd_rows.append(dict(base,normalization=mode,**band))
    write_csv(destination/'explicitF_transition_diagnostics.csv',rows)
    write_csv(destination/'transition_residual_structure.csv',residual_rows)
    write_csv(destination/'explicitF_increment_psd.csv',psd_rows)
    atomic_npz(destination/'residual_details.npz',**residual_arrays)
    atomic_npz(destination/'increment_spectra.npz',**spectra)
    files=[path for path in destination.iterdir() if path.is_file() and path.name!='FLOW_DIAGNOSTICS_COMPLETE.json']
    report=dict(status='completed',at=now(),code_sha256=digest(Path(__file__)),
        extraction_sha256=digest(directory/'EXTRACTION_COMPLETE.json'),
        artifact_hashes={str(path):digest(path) for path in files},teacher_is_future_neural_reference=True,
        teacher_guaranteed_upper_bound=False,residuals_are_model_state_errors=True,biological_causality_claimed=False)
    write_json(done,report)
    print('FLOW DIAGNOSTICS COMPLETE',session,encoder,seed,history_ms,flush=True)
    return report
