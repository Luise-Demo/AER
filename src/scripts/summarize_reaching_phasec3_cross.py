"""Session-level cross-session sensitivity, after all locked common/native evaluations."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from src.body.data.reaching_phasec import read_json,write_json,digest
from src.body.data.reaching_phasec3_cross import cross_configuration
from src.body.evaluation.reaching_phasec1_probes import paired_stats,add_bh
from src.body.trainers.reaching_phasec3 import now


def aggregate_sessions(raw: pd.DataFrame) -> pd.DataFrame:
    keys=['fold_id','session_id','encoder','family','adapter','context_seconds','path','horizon_ms']
    if raw.duplicated(keys+['seed','context_style','context_repeat']).any() or not np.isfinite(raw.mean_r2).all():
        raise ValueError('Reject duplicate/nonfinite cross-session observations')
    if set(zip(raw.context_style,raw.context_repeat))!={('first',0),('random',0),('random',1),('random',2)}:
        raise ValueError('Use the fixed first+3random context set')
    if set(raw.seed)!={0,1,2} or not raw.groupby(keys+['seed']).size().eq(4).all() or not raw.groupby(keys).seed.nunique().eq(3).all():
        raise ValueError('Every reported cell needs all3seeds×4contexts')
    return raw.groupby(keys,as_index=False).agg(mean_r2=('mean_r2','mean'),rmse_mm_s=('rmse_mm_s','mean'))


def statistics(cells: pd.DataFrame,kind: str,seconds: int,expected_sessions: set[str]) -> dict:
    local=cells[cells.adapter.eq(kind)&cells.context_seconds.eq(seconds)]
    def score(encoder: str,family: str,path: str,horizon: int) -> pd.DataFrame:
        selected=local[local.encoder.eq(encoder)&local.family.eq(family)&local.path.eq(path)&local.horizon_ms.eq(horizon)]
        assert len(selected)==len(expected_sessions) and set(selected.session_id)==expected_sessions
        return selected[['fold_id','session_id','mean_r2']].copy()
    def delta(a: pd.DataFrame,b: pd.DataFrame) -> pd.DataFrame:
        joined=a.merge(b,on=['fold_id','session_id'],suffixes=('_a','_b'),validate='one_to_one')
        joined['mean_r2']=joined.mean_r2_a-joined.mean_r2_b
        return joined[['fold_id','session_id','mean_r2']]
    families={name:[] for name in ('F0_vs_identity','Shared_vs_F0','Shared_vs_identity','F_vs_Direct',
        'PureShared_encoder_interaction','F_Direct_encoder_interaction','conditional_ContextF_vs_SharedF',
        'conditional_ContextF_vs_ContextDirect','conditional_Context_increment_F_vs_Direct')}
    eligible=sorted(local[local.family.eq('F')&local.path.eq('context')].encoder.unique())
    for horizon in (128,256):
        pure={};advantage={}
        for encoder in ('GRU','TCN'):
            identity=score(encoder,'F','identity',horizon);source=score(encoder,'F','source',horizon)
            shared=score(encoder,'F','shared',horizon);direct=score(encoder,'D','shared',horizon)
            for family,a,b in [('F0_vs_identity',source,identity),('Shared_vs_F0',shared,source),
                ('Shared_vs_identity',shared,identity),('F_vs_Direct',shared,direct)]:
                result=paired_stats(a,b,samples=5000,seed=20260914)
                result.update(encoder=encoder,horizon_ms=horizon,practical_equivalence_95ci_inside_001=
                    result['ci_low']>-.01 and result['ci_high']<.01)
                families[family].append(result)
            pure[encoder]=delta(shared,identity);advantage[encoder]=delta(shared,direct)
            if encoder in eligible:
                context=score(encoder,'F','context',horizon);context_direct=score(encoder,'D','context',horizon)
                for family,a,b in [('conditional_ContextF_vs_SharedF',context,shared),
                    ('conditional_ContextF_vs_ContextDirect',context,context_direct),
                    ('conditional_Context_increment_F_vs_Direct',delta(context,shared),delta(context_direct,direct))]:
                    result=paired_stats(a,b,samples=5000,seed=20260914)
                    result.update(encoder=encoder,horizon_ms=horizon,validation_gate_conditional=True)
                    families[family].append(result)
        for family,values in [('PureShared_encoder_interaction',pure),('F_Direct_encoder_interaction',advantage)]:
            result=paired_stats(values['TCN'],values['GRU'],samples=5000,seed=20260914)
            result.update(horizon_ms=horizon,contrast='TCN-GRU',practical_equivalence_95ci_inside_001=
                result['ci_low']>-.01 and result['ci_high']<.01)
            families[family].append(result)
    for family,rows in families.items():
        add_bh(rows)
        for row in rows:
            row.update(BH_family=family,planned_family_size=len(rows))
    return dict(adapter=kind,context_seconds=seconds,unit='session',session_count=len(expected_sessions),
        context_aggregation='equal first+3random weights, then mean3seeds',contrasts=families,
        conditional_context_eligible_encoders=eligible,
        inference_scope='previously_exposed_Indy_rolling_sensitivity',rolling_dependencies_remain=True)


def main() -> None:
    _,root=cross_configuration();main_root=root.parent
    for kind in ('common','native'):
        record=read_json(root/f'{kind.upper()}_CROSS_EVALUATION_COMPLETE.json');assert record['status']=='completed'
        for path,expected in record['artifact_hashes'].items():
            assert digest(Path(path))==expected
    raw=pd.concat([pd.read_csv(main_root/f'{kind}_AER_cross_session.csv') for kind in ('common','native')],ignore_index=True)
    cells=aggregate_sessions(raw);cells.to_csv(root/'cross_session_session_means.csv',index=False)
    fold=pd.read_csv(root/'rolling_folds.csv');expected=set(fold[fold.role.eq('fold_test')].session_id)
    results={f'{kind}_{seconds}s':statistics(cells,kind,seconds,expected)
        for kind in ('common','native') for seconds in (60,30)}
    write_json(root/'CROSS_SESSION_STATISTICS.json',results)
    keys=['fold_id','session_id','encoder','adapter','context_seconds','horizon_ms']
    f=cells[cells.family.eq('F')&cells.horizon_ms.gt(0)].pivot(index=keys,columns='path',values='mean_r2').reset_index()
    d=cells[cells.family.eq('D')&cells.horizon_ms.gt(0)&cells.path.eq('shared')][keys+['mean_r2']].rename(columns={'mean_r2':'direct_shared'})
    result=f.merge(d,on=keys,validate='one_to_one')
    result['F0_minus_identity']=result.source-result.identity
    result['SharedF_minus_F0']=result.shared-result.source
    result['SharedF_minus_identity']=result.shared-result.identity
    result['SharedF_minus_DirectShared']=result.shared-result.direct_shared
    result.to_csv(main_root/'cross_session_F_results.csv',index=False)
    artifacts=[root/'cross_session_session_means.csv',root/'CROSS_SESSION_STATISTICS.json',main_root/'cross_session_F_results.csv']
    write_json(root/'CROSS_ANALYSIS_COMPLETE.json',dict(status='completed',at=now(),unique_sessions=len(expected),
        artifact_hashes={str(path):digest(path) for path in artifacts},current_models=72,shared_future_models=72,
        inference_unit='session_with_date_cluster_sensitivity',independent_animals=1))


if __name__=='__main__':
    main()
