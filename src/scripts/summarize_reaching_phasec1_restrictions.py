"""Summarize a completed Part A stage without selecting an E-v2 architecture."""
from __future__ import annotations

from src.body.utils import artifact_json as json
from pathlib import Path

import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats, add_bh, json_finite
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root=Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    completed=read_json(root/'PART_A_RESTRICTED_COMPLETED.json')
    table=root/'context_gru_restricted_variants.csv'
    output=root/'RESTRICTED_RETRAINING_INTERIM_SUMMARY.json'
    if output.exists():
        raise FileExistsError('Preserve the existing summary')
    if completed['status']!='completed' or digest(table)!=completed['table_sha256']:
        raise RuntimeError('Restricted retraining must be complete and unchanged')
    for path,expected in completed['checkpoint_hashes'].items():
        if digest(Path(path))!=expected:
            raise RuntimeError(f'Completed model changed: {path}')
    if len(completed['checkpoint_hashes'])!=63:
        raise ValueError('Expected 7 retrained adapters x 3 folds x 3 seeds')
    raw=pd.read_csv(table)
    keys=['fold_id','session_id','seed','method','context_seconds','context_style','repeat','horizon_ms']
    if len(raw)!=10296 or raw.duplicated(keys).any():
        raise ValueError('Expected all 10,296 unique restricted/baseline metric cells')
    folds=pd.read_csv(root/'phaseC1_development_folds.csv')
    expected=set(map(tuple,folds.loc[folds.role=='fold_test',['fold_id','session_id']].to_numpy()))
    observed=set(map(tuple,raw[['fold_id','session_id']].to_numpy()))
    if observed!=expected or len(expected)!=11:
        raise ValueError('Restricted comparison scope must equal the eleven frozen development fold-test sessions')
    sessions=session_means(raw)
    if not (sessions.seed_count==3).all():
        raise ValueError('Three seeds must be averaged within every session')
    comparisons=[]
    for kind,horizons in [('current',[0]),('future',[128,256])]:
        for horizon in horizons:
            for seconds in [30,60]:
                local=sessions[(sessions.horizon_ms==horizon)&(sessions.context_seconds==seconds)&
                               (sessions.context_style=='first')]
                methods=[(f'gru_{kind}_full_11','old_oe'),
                    (f'gru_{kind}_projection_only_11',f'gru_{kind}_full_11'),
                    (f'gru_{kind}_observation_only_1',f'gru_{kind}_full_11'),
                    (f'gru_{kind}_projection_only_11','old_oe'),
                    (f'gru_{kind}_projection_only_11',f'gru_{kind}_observation_only_1')]
                for a,b in methods:
                    result=paired_stats(local[local.method==a],local[local.method==b],
                                        samples=5000,seed=20260909)
                    comparisons.append(dict(backbone=kind,horizon_ms=horizon,context_seconds=seconds,
                                            method_a=a,method_b=b,**result))
    add_bh(comparisons)
    means=sessions[sessions.context_style=='first'].groupby(
        ['method','context_seconds','horizon_ms'],as_index=False).mean_r2.mean()
    write_csv(root/'restricted_retraining_interim_session_summary.csv',sessions.to_dict('records'))
    result=dict(status='completed_stage_summary',at=timestamp(),folds=3,seeds=3,unique_sessions=11,
        dates=9,metric_cells=len(raw),verified_adapter_checkpoints=63,
        source_table_sha256=digest(table),old_meta_test_used=False,
        scope='rolling_development_fold_test_architecture_comparisons_exploratory',
        seed_aggregation='repeat mean, then seed mean within session, then equal session weight',
        mean_scores=means.to_dict('records'),paired_comparisons=comparisons,
        Part_A_still_requires='DOF, matched backbone, objective audit, representation diagnostics and full report',
        summary_script_sha256=digest(Path(__file__)))
    write_json(output,json_finite(result))
    main_methods=['frozen_m6','target_stat','old_oe','gru_current_full_11',
        'gru_current_projection_only_11','gru_current_observation_only_1']
    current=means[(means.context_seconds==60)&(means.horizon_ms==0)&means.method.isin(main_methods)]
    main_pairs=[r for r in comparisons if r['backbone']=='current' and r['context_seconds']==60]
    compact=[{k:r[k] for k in ['method_a','method_b','mean_delta','ci_low','ci_high','bh_q','fraction_improved']}
             for r in main_pairs]
    print(json.dumps(dict(status='passed',verified_adapter_checkpoints=63,current_60s=current.to_dict('records'),
                         current_60s_paired=compact),indent=2),flush=True)


if __name__=='__main__':
    main()
