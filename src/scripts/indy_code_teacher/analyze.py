"""Paired session inference and registered source/target diagnostics."""
import numpy as np
import pandas as pd
from src.body.evaluation.reaching_aer_benchmark.metrics import clustered_pair,holm
from .spec import *

def analyze(a):
    out=a.out;report=a.report;report.mkdir(exist_ok=True)
    t=pd.read_csv(out/'test_scores.csv');l=pd.read_csv(out/'source_scores.csv')
    chosen=read(out/'selection.json')['selected'];pairs=[];effects=[];seed_effects=[]
    def measure(df,b,c,k='day'):
        sub=df[(df.branch==b)&(df.model==c)&(df.condition==k)]
        return sub.set_index(['session','seed'])[['r2_mean','rmse_mm_s']].sort_index()
    def contrast(b,name,left,right,scope='test',primary=False,measure_name='R2'):
        if not left.index.equals(right.index):raise ValueError(f'Missing paired sessions for {name}')
        a0=left.iloc[:,0];a1=right.iloc[:,0];d=left-right
        if d.isna().any().any(): raise ValueError(f'Undefined paired metric in {name}')
        session=d.groupby(level='session').mean(); date=np.array(list(map(day,session.index)))
        cfg=dict(seed=20261013,repeats=10000);raw=clustered_pair(session.iloc[:,0].values,date,**cfg)
        dateeq=clustered_pair(session.iloc[:,0].values,date,weighting='date_equal',**cfg)
        item=dict(branch=b,comparison=name,scope=scope,primary=primary,metric=measure_name,estimate=raw['mean'],lo=raw['ci95'][0],hi=raw['ci95'][1],
            p=raw['p_date_signflip'],holm=None,positive=raw['positive_sessions'],sessions=raw['sessions'],dates=raw['dates'],
            left_mean=float(a0.groupby(level='session').mean().mean()),right_mean=float(a1.groupby(level='session').mean().mean()),
            left_negative=int((a0.groupby(level='session').mean()<0).sum()),right_negative=int((a1.groupby(level='session').mean()<0).sum()),
            rmse_delta=float(session.iloc[:,1].mean()),date_equal=dateeq['mean'],date_equal_lo=dateeq['ci95'][0],date_equal_hi=dateeq['ci95'][1],
            missing_pairs=0)
        effects.append(item)
        for (s,z),vals in d.iterrows():
            pairs.append(dict(branch=b,scope=scope,comparison=name,session=s,date=day(s),seed=z,left=a0.loc[s,z],right=a1.loc[s,z],delta=vals.iloc[0],delta_rmse=vals.iloc[1]))
        for z,vals in d.groupby(level='seed'):
            seed_effects.append(dict(branch=b,scope=scope,comparison=name,seed=z,estimate=vals.iloc[:,0].mean(),rmse_delta=vals.iloc[:,1].mean()))
    for b in BRANCHES:
        v=chosen[b];get=lambda c,k='day':measure(t,b,c,k)
        kd=get(v['kd'])
        for arm in ('mse','static','direct'):contrast(b,'selected_KD_minus_'+arm,kd,get(v[arm]),primary=True)
        for c in (*CONDITIONS[:2],'F0'):contrast(b,'selected_KD_minus_'+c,kd,get(c))
        for lam,shared in zip(CONDITIONS[2:],SHARED[1:]):
            cd=get(lam)-get(CONDITIONS[0]);sd=get(shared)-get(SHARED[0])
            contrast(b,lam+'_minus_equal_MSE',get(lam),get(CONDITIONS[0]))
            contrast(b,lam+'_minus_exposure_MSE',get(lam),get(CONDITIONS[1]))
            contrast(b,shared+'_minus_static_MSE',get(shared),get(SHARED[0]))
            contrast(b,lam+'_conditional_minus_static_KD_gain',cd,sd)
        for c in CONDITIONS:
            for k in SWAPS[1:]:contrast(b,c+'_day_minus_'+k,get(c),get(c,k))
        for role in ('train','validation'):
            sub=l[l.role==role]
            getl=lambda c,k='day':measure(sub,b,c,k)
            cross=sub[(sub.branch==b)&(sub.condition=='cross')].copy();cross['donor_date']=cross.donor.map(day)
            paired=cross.groupby(['session','seed','donor_date'])[['r2_mean','rmse_mm_s']].mean().groupby(['session','seed']).mean()
            teacher=getl('F0','teacher')
            for n,arm in [('F0',getl('F0')),('MOM',getl('MOM')),('teacher_mean',getl('F0','teacher_mean')),('cross_date_average',paired)]:
                contrast(b,'own_teacher_minus_'+n,teacher,arm,scope=role)
            if role=='validation':
                for c in ('F0',*CONDITIONS):
                    sub0=sub[(sub.branch==b)&(sub.condition=='day')&(sub.model==c)]
                    # Keep both physical and standardized MSE and true R² for every date.
                    assert len(sub0)==12
    for c in CONDITIONS[2:]:
        d={b:measure(t,b,c)-measure(t,b,CONDITIONS[0]) for b in BRANCHES}
        contrast('B19-B1',c+'_between_base_gain',d['B19'],d['B1'])
    primary=[e for e in effects if e['primary']];assert len(primary)==6
    for e,p in zip(primary,holm([e['p'] for e in primary])):
        e['holm']=p;e['direction']='正向' if p<.05 and e['lo']>0 else '反向' if p<.05 and e['hi']<0 else '证据不足'
        e['estimate_vs_001']='高于' if e['estimate']>.01 else '低于' if e['estimate']<.01 else '等于'
        e['ci_vs_001']='全高于' if e['lo']>.01 else '全低于' if e['hi']<.01 else '跨越'
    columns=sorted(set().union(*(x.keys() for x in effects)))
    table(report/'all_contrasts.csv',[{k:e.get(k) for k in columns} for e in effects])
    table(report/'primary.csv',primary);table(report/'paired_seeds.csv',pairs);table(report/'effect_by_seed.csv',seed_effects)
    t.groupby(['branch','model','condition','session'])[['r2_mean','rmse_mm_s']].mean().reset_index().to_csv(report/'test_by_session.csv',index=False)
    t.groupby(['branch','model','condition'])[['r2_mean','rmse_mm_s']].mean().reset_index().to_csv(report/'test_summary.csv',index=False)
    imitation=l[(l.role=='validation')&(((l.condition=='day')&l.model.isin(['F0',*CONDITIONS]))|((l.model=='F0')&(l.condition=='teacher')))]
    imitation.groupby(['branch','date','model','condition'])[['r2_mean','rmse_mm_s','teacher_mse_mm2_s2','teacher_mse_standardized']].mean().reset_index().to_csv(report/'validation_imitation.csv',index=False)
    src=pd.DataFrame(pairs);src=src[src.scope.isin(['train','validation'])]
    src.groupby(['branch','scope','session','date','comparison'])[['left','right','delta']].mean().reset_index().to_csv(report/'teacher_by_session.csv',index=False)
    teachers=[]
    for b in BRANCHES:
        for z in SEEDS:
            for s in members(out,'train')+members(out,'validation'):
                fs=modelroot(out,b,z)/'teachers'/s;rec=read(fs/'selected.json')
                teachers.append(dict(branch=b,seed=z,session=s,role=roles(out)[s],init=rec['init'],step=rec['step'],r2_local=rec['r2'],code=rec['code'],
                    f0_step0_r2=read(fs/'T-F0/candidates/000.json')['r2'],zero_step0_r2=read(fs/'T-Z/candidates/000.json')['r2']))
    table(report/'teachers.csv',teachers)
    print('six primary and',len(effects)-6,'additional comparisons',flush=True)
if __name__=='__main__':analyze(args(__doc__))
