"""Audit completed historical predictions and summarize target-only path dependence."""
from __future__ import annotations

from src.body.utils import artifact_json as json
from pathlib import Path

import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec1_probes import paired_stats, add_bh, json_finite
from src.body.trainers.reaching_phasec import physical_metrics
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root=Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    completed=read_json(root/'KNOCKOUT_COMPLETED.json')
    table=root/'context_gru_knockout.csv'
    if completed['status']!='completed' or digest(table)!=completed['table_sha256']:
        raise RuntimeError('Historical knockout is incomplete or changed')
    output=root/'HISTORICAL_KNOCKOUT_TARGET_ONLY_SUMMARY.json'
    if output.exists():
        raise FileExistsError('Preserve the existing knockout summary')
    audit=read_json(Path('outputs/reaching/phaseC/provenance_audit.json'))
    frame=pd.read_csv(table)
    keys=['session_id','seed','backbone','condition','context_seconds','horizon_ms']
    if len(frame)!=2760 or frame.duplicated(keys).any():
        raise ValueError('Expected all 2,760 unique knockout cells')
    if set(frame.seed)!={0,1,2} or set(frame.context_seconds)!={30,60}:
        raise ValueError('Incomplete knockout seeds or budgets')
    folds=pd.read_csv(root/'phaseC1_development_folds.csv')
    pool=set(folds.loc[folds.old_phaseC_role.isin(['source','meta_train','meta_val']),'session_id'])
    if set(frame.session_id)!=pool or len(pool)!=23:
        raise ValueError('Historical knockout session scope changed')
    expected=frame.set_index(keys).mean_r2.to_dict()
    checked,files,maximum_difference=0,{},0.
    for marker in sorted((root/'historical_knockout').glob('*.json')):
        record=read_json(marker)
        indices=marker.parent/'indices'/f'{marker.stem}.npz'
        if digest(indices)!=record['indices_sha256']:
            raise RuntimeError(f'Historical episode indices changed: {indices}')
        files[str(indices)]=digest(indices)
        by_condition={}
        for row in record['rows']:
            by_condition.setdefault(row['condition'],[]).append(row)
        reference_truth,reference_origins=None,None
        for condition,rows in by_condition.items():
            path=marker.parent/f'{marker.stem}_{condition}.npz'
            if digest(path)!=record['prediction_hashes'][str(path)]:
                raise RuntimeError(f'Historical prediction changed: {path}')
            files[str(path)]=digest(path)
            with np.load(path,allow_pickle=False) as saved:
                truth,prediction,origins=saved['truth'],saved['predictions'],saved['query_origins']
                horizons=saved['horizons_ms'].tolist()
            if reference_truth is None:
                reference_truth,reference_origins=truth,origins
            else:
                np.testing.assert_array_equal(truth,reference_truth)
                np.testing.assert_array_equal(origins,reference_origins)
            for row in rows:
                position=horizons.index(row['horizon_ms'])
                measured=physical_metrics(truth[:,position],prediction[:,position],audit)['mean_r2']
                key=tuple(row[k] for k in keys)
                difference=abs(float(measured)-float(expected[key]))
                if difference>1e-10 or abs(float(measured)-float(row['mean_r2']))>1e-10:
                    raise RuntimeError(f'Prediction/table mismatch: {key}')
                maximum_difference=max(maximum_difference,difference)
                checked+=1
    if checked!=len(frame):
        raise RuntimeError('Some knockout cells were not independently recomputed')
    source='indy_20160411_02'
    source_table=frame[frame.session_id==source].groupby(
        ['backbone','condition','context_seconds','horizon_ms'],as_index=False).mean_r2.mean()
    targets=frame[frame.session_id!=source].groupby(
        ['session_id','backbone','condition','context_seconds','horizon_ms'],as_index=False).agg(
        mean_r2=('mean_r2','mean'),seeds=('seed','nunique'))
    if not (targets.seeds==3).all():
        raise ValueError('Three seeds must precede session-level inference')
    targets['fold_id']='historical_development_pool'
    comparisons=[]
    for (kind,seconds,horizon),group in targets.groupby(['backbone','context_seconds','horizon_ms']):
        for a,b in [('full','minus_observation'),('full','minus_projection'),
                    ('minus_observation','both_off'),('minus_projection','both_off'),('full','both_off')]:
            result=paired_stats(group[group.condition==a],group[group.condition==b],
                                samples=5000,seed=20260909)
            comparisons.append(dict(backbone=kind,context_seconds=int(seconds),horizon_ms=int(horizon),
                condition_a=a,condition_b=b,**result))
    add_bh(comparisons)
    means=targets.groupby(['backbone','context_seconds','horizon_ms','condition'],as_index=False).mean_r2.mean()
    write_csv(root/'historical_knockout_target_session_summary.csv',targets.to_dict('records'))
    result=dict(status='completed',at=timestamp(),target_sessions=22,target_dates=20,
        source_session_reported_separately=source,three_seed_session_average=True,
        evidence_scope='historical_pretrained_adapter_dependence_on_previously_used_development_sessions',
        not_a_retrained_path_capacity_estimate=True,old_meta_test_used=False,
        table_sha256=digest(table),prediction_files=len([p for p in files if '/indices/' not in p]),
        recomputed_metric_cells=checked,max_prediction_table_difference=maximum_difference,
        verified_artifact_hashes=files,target_means=means.to_dict('records'),
        source_means=source_table.to_dict('records'),paired_comparisons=comparisons,
        summary_script_sha256=digest(Path(__file__)))
    write_json(output,json_finite(result))
    primary=means[(means.context_seconds==60)&(((means.backbone=='gru_current')&(means.horizon_ms==0))|
        ((means.backbone=='gru_future')&means.horizon_ms.isin([128,256])))]
    print(json.dumps(dict(status='passed',metric_cells=checked,prediction_files=result['prediction_files'],
        max_prediction_table_difference=maximum_difference,target_only_60s_means=primary.to_dict('records')),indent=2),flush=True)


if __name__=='__main__':
    main()
