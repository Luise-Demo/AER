"""External, few-shot, and same-session results retain separate estimands."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.body.data.reaching_aer_benchmark.contracts import write_json
from .metrics import clustered_pair,holm
from .statistics import descriptive


def session_average(raw,keys):
    if raw.groupby(keys).seed.nunique().ne(3).any():
        raise RuntimeError('Every reported session requires all three registered seeds')
    return raw.groupby(keys,dropna=False).agg(r2_mean=('r2_mean',lambda x:x.mean(skipna=False)),
        rmse_mm_s=('rmse_mm_s','mean'),query_count=('query_count','first')).reset_index()


def paired(a,b,*,family_size=1):
    p=a.merge(b,on=['session','date'],suffixes=('_a','_b'),validate='one_to_one')
    keep=np.isfinite(p.r2_mean_a)&np.isfinite(p.r2_mean_b)
    valid=p[keep]
    if len(valid)<2 or valid.date.nunique()<2:
        return dict(status='insufficient evidence',paired_sessions=len(valid),excluded=int((~keep).sum()))
    values=(valid.r2_mean_a-valid.r2_mean_b).to_numpy()
    return dict(**clustered_pair(values,valid.date.to_numpy(),family_size=family_size),
        absolute_a=float(valid.r2_mean_a.mean()),absolute_b=float(valid.r2_mean_b.mean()),
        excluded=int((~keep).sum()),date_equal=descriptive(values,valid.date)['date_equal_mean'])


def external_statistics(root:Path):
    raw=pd.DataFrame(json.loads((root/'scores/external_scores.json').read_text()))
    keys=['scope','budget','version','session','date','method','context_seconds']
    sessions=session_average(raw,keys)
    sessions.to_csv(root/'tables/external_session_scores.csv',index=False)
    estimates=[];contrasts=[]
    for (budget,version,method,seconds),part in sessions.groupby(['budget','version','method','context_seconds']):
        estimates.append(dict(budget=budget,version=version,method=method,context_seconds=int(seconds),
                              **descriptive(part.r2_mean,part.date)))
    for budget in ('single_source','multisource'):
        for seconds in (30,60):
            for version in ('unified','native_time'):
                p=sessions[(sessions.budget==budget)&(sessions.context_seconds==seconds)&(sessions.version==version)]
                for left,right in [('aer','mpa'),('aer','nomad'),('aer','gru'),('mpa','snn'),('nomad','lfads')]:
                    family='D_primary' if version=='unified' and left=='aer' and right in ('mpa','nomad') else 'descriptive_secondary'
                    value=paired(p[p.method==left],p[p.method==right],family_size=8 if family=='D_primary' else 1)
                    contrasts.append(dict(budget=budget,version=version,context_seconds=seconds,
                        comparison=f'{left} - {right}',family=family,**value))
    indices=[i for i,r in enumerate(contrasts) if r['family']=='D_primary' and 'p_date_signflip' in r]
    for i,p in zip(indices,holm([contrasts[i]['p_date_signflip'] for i in indices],family_size=8)):
        r=contrasts[i];r['holm_p']=p
        r['status']='supported' if r['ci95'][0]>0 and p<.05 else 'not supported' if r['ci95'][1]<0 and p<.05 else 'insufficient evidence'
    sensitivity=[]
    for (budget,method,seconds),p in sessions.groupby(['budget','method','context_seconds']):
        sensitivity.append(dict(budget=budget,method=method,context_seconds=int(seconds),
            comparison='native_time - unified',**paired(p[p.version=='native_time'],p[p.version=='unified'])))
    result=dict(descriptive=estimates,contrasts=contrasts,time_sensitivity=sensitivity,
                cohort='Indy outer dates from registered external jobs; see external training contract for fold coverage',family_size=8)
    write_json(root/'tables/external_statistics.json',result)
    pd.json_normalize(contrasts).to_csv(root/'tables/external_contrasts.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    methods=['gru','aer','snn','mpa','lfads','nomad']
    for ax,budget in zip(axes,('single_source','multisource')):
        for j,method in enumerate(methods):
            x=sessions[(sessions.budget==budget)&(sessions.version=='unified')&
                       (sessions.context_seconds==60)&(sessions.method==method)].r2_mean
            ax.scatter(j+np.linspace(-.12,.12,len(x)),x,s=20)
        ax.axhline(0,c='gray',ls='--');ax.set_xticks(range(len(methods)),methods,rotation=30)
        ax.set_title(budget);ax.set_ylabel('Session R²; three seeds averaged')
    fig.tight_layout();fig.savefig(root/'figures/external_comparison.png',dpi=180);plt.close(fig)
    return result


def diagnostic_statistics(root:Path):
    raw=pd.DataFrame(json.loads((root/'scores/diagnostics_scores.json').read_text()))
    keys=['scope','session','date','animal','method','label_seconds']
    sessions=session_average(raw,keys)
    sessions.to_csv(root/'tables/diagnostic_session_scores.csv',index=False)
    base=pd.DataFrame(json.loads((root/'scores/core_scores.json').read_text()))
    base=base[base.scope.str.startswith('B/')&base.scope.str.endswith('/natural')&
              (base.method=='aer')&(base.context_seconds==60)]
    base=session_average(base,['scope','session','date','animal','method'])
    contrasts=[];estimates=[]
    for (scope,animal,path,budget),part in sessions.groupby(['scope','animal','method','label_seconds']):
        estimates.append(dict(scope=scope,animal=animal,repair=path,label_seconds=int(budget),
                              **descriptive(part.r2_mean,part.date)))
        contrasts.append(dict(scope=scope,animal=animal,repair=path,label_seconds=int(budget),
            comparison='supervised repair - frozen unlabeled AER',
            **paired(part,base[base.scope==scope]),interpretation='descriptive; does not identify a unique physiological cause'))
    same=pd.DataFrame(json.loads((root/'scores/same_session_scores.json').read_text()))
    same=session_average(same,['session','date','animal','method'])
    same.to_csv(root/'tables/same_session_supervised_scores.csv',index=False)
    same_summary=[dict(method=method,**descriptive(part.r2_mean,part.date)) for method,part in same.groupby('method')]
    result=dict(descriptive=estimates,contrasts=contrasts,same_session_supervised_reference=same_summary,
        label_budget_includes_validation=True,unlabeled_neural_context_seconds=60,
        same_session_query='final20% with complete support isolation; different estimand from first60 few-shot diagnostic',
        interpretation='Supervised repair and same-session results excluded from unlabeled ranking; no mathematical upper-bound claim')
    write_json(root/'tables/diagnostic_statistics.json',result)
    pd.json_normalize(contrasts).to_csv(root/'tables/diagnostic_contrasts.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,animal in zip(axes,('indy','loco')):
        for path in ('readout','input','both'):
            rows=sorted([r for r in estimates if r['animal']==animal and r['repair']==path],key=lambda r:r['label_seconds'])
            ax.plot([r['label_seconds'] for r in rows],[r['mean'] for r in rows],marker='o',label=path)
        reference=base[base.animal==animal].r2_mean.mean()
        ax.axhline(reference,ls=':',c='black',label='unlabeled AER')
        ax.axhline(0,ls='--',c='gray');ax.set_title('Transfer target: '+animal)
        ax.set_xlabel('Target labeled seconds (validation included)');ax.set_ylabel('Session mean R²')
        ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(root/'figures/supervised_diagnostics.png',dpi=180);plt.close(fig)
    return result
