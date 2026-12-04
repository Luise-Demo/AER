"""Predesignated two-member joint ensemble: predictions, never latent-code averaging."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.body.data.reaching_aer_benchmark.contracts import digest,identity,verify_seal,write_json
from .metrics import save_predictions,validate_prediction,clustered_pair,noninferiority
from .scoring import score_group


def run(root:Path):
    lock=root/'locks/CORE_FINAL_MODEL_LOCK.json'
    verify_seal(lock,'final_model')
    source=json.loads((root/'scores/core_scores.json').read_text())
    joint=[r for r in source if r['scope'].startswith('C/') and r['scope'].endswith('/shared_joint') and r['context_seconds']==60]
    lookup={(r['scope'],r['session'],r['method'],r['seed']):r for r in joint}
    files=[]
    for row in joint:
        seed=row['seed'];other=lookup[(row['scope'],row['session'],row['method'],(seed+1)%3)]
        left,right=Path(row['prediction_path']),Path(other['prediction_path'])
        for path in (left,right):
            validate_prediction(path,json.loads(path.with_suffix('.json').read_text())['contract'])
        with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
            np.testing.assert_array_equal(a['endpoints_s'],b['endpoints_s'])
            np.testing.assert_array_equal(a['neural_support_s'],b['neural_support_s'])
            pred=(a['prediction'].astype('float64')+b['prediction'])/2
            meta={k:row[k] for k in ('scope','session','date','animal','method','context_seconds','seed','query_identity')}
            meta.update(category='two_member_joint_ensemble',member_seeds=[seed,(seed+1)%3],
                source_predictions={str(p):digest(p) for p in (left,right)},model_lock_sha256=digest(lock),units='mm/s')
            path=root/'predictions/capacity'/f'{identity(meta)[:24]}.npz'
            if path.exists():
                validate_prediction(path,meta)
            else:
                save_predictions(path,pred,a['endpoints_s'],a['neural_support_s'],contract=meta)
            files.append(str(path))
    scores=score_group(root,'capacity',files,lock)
    ensembles=pd.DataFrame(scores)
    keys=['scope','session','date','animal','method']
    if ensembles.groupby(keys).seed.nunique().ne(3).any():
        raise RuntimeError('Incomplete registered ensemble pairs')
    averages=ensembles.groupby(keys).r2_mean.agg(lambda x:x.mean(skipna=False)).reset_index()
    base=pd.DataFrame(source)
    specialist=base[base.scope.str.contains('/specialist_')&(base.context_seconds==60)]
    if specialist.groupby(keys).seed.nunique().ne(3).any():
        raise RuntimeError('Incomplete specialist seeds')
    specialist=specialist.groupby(keys).r2_mean.agg(lambda x:x.mean(skipna=False)).reset_index()
    rows=[]
    for animal in ('indy','loco'):
        for budget in ('fixed_total','fixed_per_animal'):
            for method in ('frozen','aer'):
                a=averages[(averages.animal==animal)&averages.scope.str.contains('/'+budget+'/')&(averages.method==method)]
                b=specialist[(specialist.animal==animal)&(specialist.method==method)]
                p=a.merge(b,on=['session','date','animal','method'],suffixes=('_ensemble','_specialist'),validate='one_to_one')
                keep=np.isfinite(p.r2_mean_ensemble)&np.isfinite(p.r2_mean_specialist)
                p=p[keep]
                if len(p)<2 or p.date.nunique()<2:
                    rows.append(dict(animal=animal,budget=budget,method=method,status='insufficient evidence'))
                    continue
                result=clustered_pair((p.r2_mean_ensemble-p.r2_mean_specialist).to_numpy(),p.date.to_numpy(),family_size=8)
                rows.append(dict(animal=animal,budget=budget,method=method,**result,
                    absolute_ensemble_mean=float(p.r2_mean_ensemble.mean()),
                    status=noninferiority(result['simultaneous_lower']),
                    ni_sensitivity={str(m):noninferiority(result['simultaneous_lower'],m) for m in (.005,.01,.02)},
                    paired_sessions=len(p),excluded_unscorable=int((~keep).sum())))
    write_json(root/'tables/capacity_sensitivity.json',dict(contrasts=rows,predictions=len(files),
        family_size=8,member_pairs=[[0,1],[1,2],[2,0]],additional_training_fits=0,
        member_storage_and_training_cost_multiplier=2,target_context_union_seconds=60,
        caveat='Function composition and compute both change; not an isolated hidden-width intervention'))
    pd.json_normalize(rows).to_csv(root/'tables/capacity_sensitivity.csv',index=False)
