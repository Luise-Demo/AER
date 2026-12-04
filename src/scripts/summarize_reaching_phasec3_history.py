"""Consolidate all prespecified retrained history lengths; reuse mainseed0 at400ms."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from src.body.data.reaching_phasec import read_json,write_json,digest,write_csv
from src.body.data.reaching_phasec3 import configuration
from src.scripts.diagnose_reaching_phasec3_sources import aggregate
from src.body.trainers.reaching_phasec3 import now


def main() -> None:
    config,root=configuration()
    assert read_json(root/'HISTORY_EXTRACTION_COMPLETE.json')['status']=='completed'
    for history_ms in (64,128,256):
        for family in ('C','D','F'):
            aggregate(config,root,family,history_ms)
    rows=[];keys=['session_id','seed','encoder','history_ms','horizon_ms','split']
    for history_ms in (64,128,256,400):
        directory=root if history_ms==400 else root/'history_sensitivity'/f'history{history_ms}'
        behavior=pd.concat([pd.read_csv(directory/f'source_{family}_test_performance.csv') for family in ('C','D','F')])
        behavior=behavior[behavior.seed.eq(0)]
        for _,row in behavior[behavior.horizon_ms.eq(0)].iterrows():
            rows.append({**{key:row[key] for key in keys},'metric':'current_behavior_r2','family':row.family,
                'normalization':'behavior_R2','probe':'source_decoder','value':row.mean_r2})
        f=behavior[behavior.family.eq('F')&behavior.horizon_ms.gt(0)].pivot(index=keys,columns='path',values='mean_r2').reset_index()
        d=behavior[behavior.family.eq('D')&behavior.horizon_ms.gt(0)][keys+['mean_r2']]
        comparison=f.merge(d,on=keys,validate='one_to_one')
        for _,row in comparison.iterrows():
            values={'pure_F_gain_r2':row.learned-row.identity,'explicit_F_advantage_r2':row.learned-row.mean_r2,
                    'teacher_minus_F_r2':row.teacher-row.learned}
            for name,value in values.items():
                rows.append({**{key:row[key] for key in keys},'metric':name,'family':'F',
                    'normalization':'behavior_R2','probe':'source_decoder','value':value})
        definitions=[('latent_autocorrelation','autocorrelation_mean','latent_autocorrelation','C'),
            ('latent_autocorrelation','displacement_mean','latent_displacement','C'),
            ('latent_linear_predictability','latent_mean_r2','linear_latent_predictability_r2','C'),
            ('latent_history_sufficiency','history_gain_r2','history_gain_r2','C'),
            ('explicitF_transition_diagnostics','step_ratio','step_ratio','F'),
            ('explicitF_transition_diagnostics','cosine_mean','transition_cosine','F')]
        for filename,column,metric,family in definitions:
            table=pd.read_csv(directory/f'{filename}.csv');table=table[table.seed.eq(0)]
            for _,row in table.iterrows():
                record={**{key:row[key] for key in keys},'metric':metric,'family':family,'value':row[column],
                    'normalization':row.get('normalization','train_standardized'),
                    'probe':row.get('probe','observed_state' if family=='C' else 'learned_F')}
                if 'history_queries' in row:
                    record['history_queries']=int(row.history_queries)
                rows.append(record)
    path=root/'history_length_sensitivity.csv';write_csv(path,rows)
    write_json(root/'HISTORY_ANALYSIS_COMPLETE.json',dict(status='completed',at=now(),
        new_fits=216,reused_main_fits=72,seed=0,history_lengths_ms=[64,128,256,400],
        rows=len(rows),artifact_hashes={str(path):digest(path)},history_truncation_without_retraining=False,
        model_variants_chosen_by_test=False))


if __name__=='__main__':
    main()
