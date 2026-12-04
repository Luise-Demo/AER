"""Prespecified C.3 session-level interaction contrasts and validation-only subset."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.body.evaluation.reaching_phasec1_probes import paired_stats, add_bh


def session_cells(raw: pd.DataFrame, *, split: str) -> pd.DataFrame:
    columns = ['session_id','seed','encoder','family','path','history_ms','horizon_ms','split','mean_r2']
    if not set(columns)<=set(raw.columns):
        raise ValueError('Missing C.3 performance columns')
    selected = raw[raw.split.eq(split)&raw.history_ms.eq(400)].copy()
    keys = [key for key in columns if key!='mean_r2']
    if selected.duplicated(keys).any() or not np.isfinite(selected.mean_r2).all():
        raise ValueError('Reject duplicates or nonfinite observations; do not drop failed sessions')
    dimensions = ['session_id','encoder','family','path','history_ms','horizon_ms','split']
    cells = selected.groupby(dimensions,as_index=False).agg(mean_r2=('mean_r2','mean'),seed_count=('seed','nunique'))
    if not cells.seed_count.eq(3).all() or set(selected.seed)!={0,1,2}:
        raise ValueError('All primary cells require all3 seeds, averaged within session')
    cells['fold_id'] = 'within_session'
    return cells


def performance_subset(validation: pd.DataFrame, panel: list[str]) -> dict:
    if set(validation.split)!={'validation'}:
        raise PermissionError('Subset membership must not use test performance')
    cells = session_cells(validation,split='validation')
    current = cells[cells.family.eq('F')&cells.path.eq('learned')&cells.horizon_ms.eq(0)]
    pivot = current.pivot(index='session_id',columns='encoder',values='mean_r2')
    if set(pivot.index)!=set(panel) or set(pivot.columns)!={'GRU','TCN'} or pivot.isna().any().any():
        raise ValueError('Require matched validation-current F models for all panel sessions')
    delta = pivot.TCN-pivot.GRU
    return dict(status='locked',selection_split='validation',threshold_absolute_r2=.03,
        selection_based_on_F_models=True,all_seeds_averaged=True,
        sessions=sorted(delta[delta.abs()<.03].index.tolist()),
        validation_TCN_minus_GRU={key:float(value) for key,value in delta.items()},
        primary_includes_all12=True,selection_conditional_sensitivity=True)


def primary_interactions(raw: pd.DataFrame, panel: list[str], subset: dict,
                         *, bootstrap_samples: int = 5000) -> dict:
    assert subset['status']=='locked' and subset['selection_split']=='validation'
    cells = session_cells(raw,split='test')
    if len(panel)!=12 or len(set(panel))!=12:
        raise ValueError('Use the fixed12-session date panel')

    def score(encoder: str, family: str, path: str, h: int) -> pd.DataFrame:
        rows = cells[cells.encoder.eq(encoder)&cells.family.eq(family)&cells.path.eq(path)&cells.horizon_ms.eq(h)]
        if len(rows)!=12 or set(rows.session_id)!=set(panel):
            raise ValueError(f'Incomplete panel: {encoder}/{family}/{path}/{h}')
        return rows[['fold_id','session_id','mean_r2']].copy()

    def difference(a: pd.DataFrame,b: pd.DataFrame) -> pd.DataFrame:
        keys = ['fold_id','session_id']
        joined = a.merge(b,on=keys,suffixes=('_a','_b'),validate='one_to_one')
        assert len(joined)==len(a)==len(b)
        joined['mean_r2'] = joined.mean_r2_a-joined.mean_r2_b
        return joined[keys+['mean_r2']]

    def compare(a: pd.DataFrame,b: pd.DataFrame,**description: object) -> dict:
        if len(a)<3:
            return dict(description,status='insufficient_evidence',n_sessions=len(a),
                        mean_delta=float((a.mean_r2.to_numpy()-b.mean_r2.to_numpy()).mean()) if len(a) else None,
                        wilcoxon_p=1.,planned_missing_inference_placeholder=True)
        result = paired_stats(a,b,samples=bootstrap_samples,seed=20260914)
        result.update(description,inference_scope='within_Indy_within_session_temporal_test_exploratory',
            practical_equivalence_95ci_inside_001=result['ci_low']>-.01 and result['ci_high']<.01)
        return result

    families = {name:[] for name in ('PureF','recurrence_interaction','F_vs_direct_interaction','F_vs_direct')}
    subset_families = {name:[] for name in ('recurrence_interaction','F_vs_direct_interaction')}
    for h in (128,256):
        gains,advantages = {},{}
        for enc in ('GRU','TCN'):
            learned = score(enc,'F','learned',h)
            identity = score(enc,'F','identity',h)
            direct = score(enc,'D','direct',h)
            gains[enc] = difference(learned,identity)
            advantages[enc] = difference(learned,direct)
            families['PureF'].append(compare(learned,identity,encoder=enc,horizon_ms=h,contrast='F-identity'))
            families['F_vs_direct'].append(compare(learned,direct,encoder=enc,horizon_ms=h,contrast='F-Direct'))
        for name,values in [('recurrence_interaction',gains),('F_vs_direct_interaction',advantages)]:
            families[name].append(compare(values['TCN'],values['GRU'],horizon_ms=h,contrast='TCN-GRU'))
            selected = {enc:value[value.session_id.isin(subset['sessions'])] for enc,value in values.items()}
            subset_families[name].append(compare(selected['TCN'],selected['GRU'],horizon_ms=h,
                contrast='TCN-GRU',selection_conditional_sensitivity=True))
    for mapping in (families,subset_families):
        for name,records in mapping.items():
            add_bh(records)
            for row in records:
                row.update(BH_family=name,planned_family_size=len(records))
                if row.get('planned_missing_inference_placeholder'):
                    row.update(wilcoxon_p=None,bh_q=None)
    return dict(primary=families,performance_matched_subset=subset_families,
        subset_definition=subset,unit='session',seed_aggregation='within_session_mean',
        primary_sessions=12,bootstrap_samples=bootstrap_samples,
        biological_causality_claimed=False,strict_independent_new_dataset=False)
