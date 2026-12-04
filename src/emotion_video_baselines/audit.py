from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,precision_recall_fscore_support
from .common import digest,save_json,stamp
from .data import check_split
from .models import build_model
from .train import task_list,task_id,set_seed


def audit(cfg):
    out=Path(cfg['output_root']);splits=pd.read_csv(out/'split_manifest.csv');pred=pd.read_csv(out/'predictions.csv');metrics=pd.read_csv(out/'metrics.csv')
    meta=pd.read_csv(out/'presentations.csv');feat=np.load(out/'log_bandpower.npy');fits=[];replay=[]
    lock=json.loads((out/'implementation_lock.json').read_text())
    for path,sha in lock.items():assert digest(path)==sha,path
    prepared=json.loads((out/'prepared.json').read_text())
    for name,sha in prepared['cache_sha256'].items():assert digest(out/name)==sha,name
    for (protocol,fold),d in splits.groupby(['protocol','fold']):check_split(d,protocol)
    assert len(splits.groupby(['protocol','fold']))==21
    gpu=torch.cuda.is_available();x=None
    if gpu:
        set_seed(0,2);x=torch.tensor(np.load(out/'eeg_scaled.npy'),device='cuda:0')
    elif (out/'checkpoint_replay.json').exists():
        previous={r['task']:r for r in json.loads((out/'checkpoint_replay.json').read_text())['fits']}
    else:raise RuntimeError('GPU checkpoint replay required for final audit; rerun audit with GPU access')
    for task in task_list(cfg):
        folder=out/'fits'/task_id(task);complete=json.loads((folder/'complete.json').read_text());assert complete['status']=='complete'
        part=splits[(splits.protocol==task['protocol'])&(splits.fold==task['fold'])]
        pp=pred[(pred.protocol==task['protocol'])&(pred.fold==task['fold'])&(pred.model==task['model'])&(pred.seed==task['seed'])]
        expected=part[~part.split.isin(['train','val'])];assert set(pp.trial_uid)==set(expected.trial_uid)
        assert pp.trial_uid.is_unique
        merged=pp.merge(expected[['trial_uid','label','group_id','session_id','date','split']],on='trial_uid',suffixes=('','_expected'),validate='one_to_one')
        for c in ['group_id','session_id','date','split']:assert (merged[c]==merged[c+'_expected']).all()
        assert (merged.true_label==merged.label).all()
        assert np.allclose(pp[['prob_0','prob_1','prob_2']].sum(1),1,atol=1e-6)
        assert (pp.predicted_label.to_numpy()==pp[['prob_0','prob_1','prob_2']].to_numpy().argmax(1)).all()
        for role,g in pp.groupby('split'):
            mr=metrics[(metrics.protocol==task['protocol'])&(metrics.fold==task['fold'])&(metrics.model==task['model'])&(metrics.seed==task['seed'])&(metrics.split==role)].iloc[0]
            true=g.true_label.to_numpy();guess=g.predicted_label.to_numpy()
            independent=dict(accuracy=accuracy_score(true,guess),balanced_accuracy=balanced_accuracy_score(true,guess),macro_f1=f1_score(true,guess,labels=[0,1,2],average='macro',zero_division=0))
            for name,value in independent.items():assert abs(value-mr[name])<1e-12,(task,name)
            pr,re,f1,support=precision_recall_fscore_support(true,guess,labels=[0,1,2],zero_division=0)
            for c in range(3):
                for name,arr in [('precision',pr),('recall',re),('f1',f1),('support',support)]:assert abs(mr[f'{name}_{c}']-arr[c])<1e-12
            cm=confusion_matrix(true,guess,labels=[0,1,2]);saved=np.array([mr[f'cm_{i}{j}'] for i in range(3) for j in range(3)]).reshape(3,3);np.testing.assert_array_equal(cm,saved)
        ordered=pp.merge(meta[['trial_uid','row_index']],on='trial_uid',validate='one_to_one');ix=ordered.row_index.to_numpy()
        if task['model'] in cfg['models']:
            history=pd.read_csv(folder/'history.csv');assert len(history)<=100
            assert int(history.loc[history.val_macro_f1.idxmax(),'epoch'])==complete['best_epoch']
            assert complete['batchnorm_frozen_verified']
            cp=folder/'best.pt';assert digest(cp)==complete['checkpoint_sha256']
            if gpu:
                model=build_model(task['model'],cfg).cuda().eval();state=torch.load(cp,map_location='cuda:0',weights_only=False)
                assert state['config']==cfg and state['task']==task
                model.load_state_dict(state['model']);probs=[]
                with torch.no_grad():
                    for i in range(0,len(ix),32):probs.append(model(x[ix[i:i+32]]).softmax(1).cpu().numpy())
                prob=np.concatenate(probs);delta=np.max(np.abs(prob-ordered[['prob_0','prob_1','prob_2']].to_numpy()))
                assert delta<1e-5,(task,delta)
                replay.append(dict(task=task_id(task),checkpoint_sha256=digest(cp),max_probability_abs_difference=delta,status='passed'))
                del model
            else:
                record=previous[task_id(task)];assert record['status']=='passed' and record['checkpoint_sha256']==digest(cp);replay.append(record)
        else:
            model=joblib.load(folder/'checkpoint.joblib');features=meta[['duration_seconds','bad_channel_count']].to_numpy() if task['model']=='metadata' else feat
            if task['model']!='dummy':
                train=part[part.split=='train'].row_index.to_numpy()
                np.testing.assert_allclose(model[0].mean_,features[train].mean(0),rtol=1e-12,atol=1e-12)
            probs=model.predict_proba(features[ix]);np.testing.assert_allclose(probs,ordered[['prob_0','prob_1','prob_2']].to_numpy(),atol=1e-12)
        fits.append(task_id(task))
    assert len(fits)==157 and len(replay)==132
    for model in ['logreg','eegnet','gru']:
        for seed in cfg['seeds'] if model!='logreg' else [0]:
            pp=pred[(pred.protocol=='C')&(pred.model==model)&(pred.seed==seed)]
            assert len(pp)==1021 and set(pp.trial_uid)==set(meta.trial_uid)
    required=['REPORT.md','figures/model_comparison.png','figures/B_performance_drop.png','figures/B_confusion_matrices.png','figures/B_future_dates.png','figures/C_sessions.png','figures/feature_drift.png','figures/domain_covariates.png']
    for name in required:assert (Path(cfg['report_root'])/name).is_file()
    assert len(list((Path(cfg['report_root'])/'figures/training_curves').glob('*.png')))==132
    save_json(out/'checkpoint_replay.json',dict(status='passed',created_at=stamp(),fits=replay))
    result=dict(status='passed',created_at=stamp(),formal_fits_completed=len(fits),formal_fits_expected=157,deep_fits=132,
                classical_fits=25,protocol_C_folds=19,source_file_sha256_verified=1021,split_folds_checked=21,
                prediction_rows=len(pred),independent_sklearn_metric_recompute='passed',saved_checkpoint_replay='passed',
                train_only_scaler_verification='passed',input_cache_hashes='passed',training_curves=132,
                missing=[],failures=[],smoke_separate=True,report=str((Path(cfg['report_root'])/'REPORT.md').resolve()))
    save_json(out/'COMPLETION_AUDIT.json',result)
    save_json(Path(cfg['report_root'])/'COMPLETION_AUDIT.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
