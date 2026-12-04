"""Reviewable factual summaries; never creates a scientific review lock automatically."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.body.data.reaching_phasec import digest,read_json,write_json,write_csv
from src.body.data.reaching_phasec3 import configuration,panel
from src.body.data.reaching_phasec3_cross import verify_lock
from src.body.evaluation.reaching_phasec1_probes import paired_stats,add_bh,json_finite
from src.body.trainers.reaching_phasec3 import now


def summarize(raw: pd.DataFrame,dimensions: list[str],metrics: list[str],sessions: list[str],
              *,seeds: tuple[int,...]=(0,1,2)) -> tuple[list[dict],list[dict]]:
    keys=['session_id','encoder',*dimensions]
    if raw.duplicated(keys+['seed']).any() or set(raw.seed)!=set(seeds):
        raise ValueError('Unexpected duplicate or seed in evidence input')
    if not raw.groupby(keys,dropna=False).size().eq(len(seeds)).all():
        raise ValueError('Incomplete seed cells')
    if not np.isfinite(raw[metrics].to_numpy()).all():
        raise ValueError('Nonfinite evidence is not silently excluded')
    cells=raw.groupby(keys,dropna=False,as_index=False)[metrics].mean()
    grouped=cells.groupby(dimensions,dropna=False) if dimensions else [((),cells)]
    summaries=[];contrasts=[]
    for location,group in grouped:
        location=location if isinstance(location,tuple) else (location,)
        # pandas group keys retain NumPy scalar types.  Normalize them at the
        # summary boundary so the review artifact is strict JSON (no implicit
        # NumPy encoder and no non-finite JSON extensions).
        description=json_finite(dict(zip(dimensions,location)))
        for metric in metrics:
            paired={}
            for encoder in ('GRU','TCN'):
                selected=group[group.encoder.eq(encoder)]
                if len(selected)!=len(sessions) or set(selected.session_id)!=set(sessions):
                    raise ValueError(f'Incomplete panel for{description}/{encoder}')
                values=selected[metric].to_numpy()
                bootstrap=values[np.random.default_rng(20260914).integers(len(values),size=(5000,len(values)))].mean(1)
                summaries.append(dict(description,metric=metric,encoder=encoder,n_sessions=len(values),
                    seeds_per_session=len(seeds),mean=float(values.mean()),median=float(np.median(values)),
                    ci_low=float(np.quantile(bootstrap,.025)),ci_high=float(np.quantile(bootstrap,.975))))
                paired[encoder]=selected[['session_id',metric]].rename(columns={metric:'mean_r2'}).assign(fold_id='within_session')
            result=paired_stats(paired['TCN'],paired['GRU'],samples=5000,seed=20260914)
            contrasts.append(dict(description,metric=metric,contrast='TCN-GRU',**result))
    # These are descriptive/supplementary families, separate from primary F hypotheses.
    for metric in metrics:
        family=[row for row in contrasts if row['metric']==metric];add_bh(family)
        for row in family:
            row.update(BH_family=f'supplementary_{metric}_all_reported_conditions',planned_family_size=len(family))
    return summaries,contrasts


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('current','main','history'),required=True)
    args=parser.parse_args();config,root=configuration();sessions=panel(config)
    inputs=[];outputs=[];combined={}
    definitions=[('source_C_test_performance',[],['mean_r2']),
        ('latent_autocorrelation',['normalization','horizon_ms'],['autocorrelation_mean','displacement_mean',
            'teacher_state_similarity_train_centered_cosine']),
        ('latent_linear_predictability',['probe','horizon_ms'],['latent_mean_r2','latent_nrmse_train_std']),
        ('latent_history_sufficiency',['probe','horizon_ms','history_queries'],['history_gain_r2'])]
    if args.stage=='current':
        verify_lock(root/'SOURCE_C_ANALYSIS_COMPLETE.json','completed')
        assert read_json(root/'CANONICAL_BUNDLE_VERIFICATION.json')['status']=='passed'
    elif args.stage=='main':
        definitions=[('encoder_source_performance',['family','path','horizon_ms'],['mean_r2']),
            ('explicitF_pure_gain',['horizon_ms'],['pure_F_gain_r2','teacher_minus_F_r2','teacher']),
            ('explicitF_vs_direct_future',['horizon_ms'],['explicit_F_advantage_r2']),
            ('explicitF_transition_diagnostics',['normalization','horizon_ms'],['step_ratio','cosine_mean',
                'behavior_step_ratio','behavior_cosine_mean']),
            ('transition_residual_structure',['normalization'],['covariance_effective_rank',
                'mean_abs_cross_dimension_correlation','mean_abs_temporal_acf_nonzero_lags',
                'lag1_temporal_acf_mean_abs','residual_norm_vs_state_norm_spearman','residual_norm_vs_speed_spearman'])]
        for family in ('C','D','F'):
            verify_lock(root/f'SOURCE_{family}_ANALYSIS_COMPLETE.json','completed')
    else:
        verify_lock(root/'HISTORY_ANALYSIS_COMPLETE.json','completed')
        # Preserve distinct probe widths and model families; never average them together.
        definitions=[('history_length_sensitivity',['family','history_metric','normalization','probe',
            'horizon_ms','history_ms','history_queries'],['value'])]
    for filename,dimensions,metrics in definitions:
        path=root/f'{filename}.csv';table=pd.read_csv(path);inputs.append(path)
        if args.stage=='history':
            table=table.rename(columns={'metric':'history_metric'})
        if args.stage=='current' and 'horizon_ms' in dimensions:
            table=table[table.horizon_ms.isin([128,256,400,428,512])]
        if 'history_queries' in dimensions:
            table['history_queries']=table['history_queries'].fillna(1).astype(int)
        summary,contrasts=summarize(table,dimensions,metrics,sessions,seeds=(0,) if args.stage=='history' else (0,1,2))
        destination=root/'evidence'/args.stage/f'{filename}_session_summary.csv'
        write_csv(destination,summary);outputs.append(destination);combined[filename]=contrasts
    path=root/'evidence'/args.stage/'supplementary_paired_contrasts.json';write_json(path,combined);outputs.append(path)
    write_json(root/'evidence'/args.stage/'EVIDENCE_COMPLETE.json',dict(status='completed',at=now(),
        stage=args.stage,session_count=12,bootstrap_samples=5000,independent_animals=1,
        automatically_reviews_or_locks_scientific_conclusions=False,
        input_hashes={str(path):digest(path) for path in inputs},
        artifact_hashes={str(path):digest(path) for path in outputs}))


if __name__=='__main__':
    main()
