"""Within-seed/session contrasts, independent date-cluster inference and common Holm family."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.body.evaluation.reaching_aer_benchmark.metrics import clustered_pair,holm
from .common import *
from .seal import verify_files


@dataclass
class Contrast:
    name: str
    part: str
    columns: list
    weights: list
    primary: bool=False


def b(n,g,code='day',gate=None):
    gate=gate or ('native' if g in (2,6) else 'one');code='static' if g==1 else code
    return f'n{n}.{GROUPS[g]}.{gate}.{code}'


def contrasts():
    cs=[]
    def add(name,part,cols,weights=None,primary=False):
        cs.append(Contrast(name,part,cols,weights or [1,-1],primary))
    full,res=ARCH
    def ac(g,gate,code): return f'{g}.{gate}.{code}'
    def C(n,g): return [b(n,g,'day','one'),b(n,g,'mean','one')]
    def G(n): return [b(n,5),b(n,1)]
    did=[1,-1,-1,1]
    add('A_Cres-Cfull','A',[ac(g,'one',code) for g in (res,full) for code in ('day','mean')],did,True)
    add('B6_G5-G4','B',[b(6,5),b(6,4)],primary=True);add('B_G6sources','B',G(6),primary=True)
    add('B_G6sources-G1source','B',G(6)+G(1),did,True);add('B6_C5-C6','B',C(6,5)+C(6,6),did,True)
    add('A_Cres-Cfull_native','A',[ac(g,gate,code) for g,gate in [(res,'one'),(full,'native')] for code in ('day','mean')],did)
    for gate in ('one','native'):
        add('A_Zres-Zfull_'+gate,'A',[ac(g,sg,code) for g,sg in [(res,'one'),(full,gate)] for code in ('day','zero')],did)
    for g in ARCH:
        for gate in (('native','one') if g==full else ('one',)):
            for kind,high,low in [('Z','day','zero'),('C' if gate=='one' else 'day-mean','day','mean'),('shared','mean','zero')]:
                add(f'A_{g}_{gate}_{kind}','A',[ac(g,gate,high),ac(g,gate,low)])
        add('A_'+g+'_vs_Moments','A',[ac(g,'native' if g==full else 'one','day'),'Moments_ref'])
    add('B_G1source','B',G(1));add('B6_C5-C4','B',C(6,5)+C(6,4),did)
    for n in (1,6):
        for g in GROUPS:
            add(f'B{n}_G{g}_vs_Moments','B',[b(n,g),'Moments'])
            if g==1:continue
            for gate in (('native','one') if g in (2,6) else ('one',)):
                for kind,high,low in [('Z','day','zero'),('C' if gate=='one' else 'day-mean','day','mean'),('shared','mean','zero')]:
                    add(f'B{n}_G{g}_{gate}_{kind}','B',[b(n,g,high,gate),b(n,g,low,gate)])
        add(f'B{n}_correct-wrong','B',[b(n,5),b(n,5,'wrong')])
        for g,h in [(4,3),(3,2),(5,6),(5,2),(5,3)]:
            add(f'B{n}_G{g}-G{h}_native','B',[b(n,g),b(n,h)])
            if h in (2,6):add(f'B{n}_G{g}-G{h}_one','B',[b(n,g,gate='one'),b(n,h,gate='one')])
    for g in (1,5):add(f'B_G{g}_n6-n1','B',[b(6,g),b(1,g)])
    assert len({c.name for c in cs})==len(cs);return cs


def summarize(out,report):
    complete=read(out/'scores_complete.json');verify_files(complete)
    raw=pd.read_csv(out/'scores_all_seeds.csv',dtype={'date':str});assert not raw.duplicated(['part','session','seed','condition']).any()
    counts=raw.groupby(['part','session','condition']).seed.nunique();missing=counts[counts!=3].index.tolist()
    write_json(out/'pairing_check.json',dict(missing=missing,undefined=complete['undefined'],raw_rows=len(raw),seed_counts=sorted(set(map(int,counts)))))
    if missing or complete['undefined']: raise ValueError('Unscorable pairs documented in pairing_check.json')
    sessions=raw.groupby(['part','session','date','condition'],as_index=False).agg(r2_mean=('r2_mean','mean'),rmse_mm_s=('rmse_mm_s','mean'),query_count=('query_count','first'))
    sessions.to_csv(report/'session_scores.csv',index=False);raw.groupby(['part','seed','condition'],as_index=False)[['r2_mean','rmse_mm_s']].mean().to_csv(report/'seed_scores.csv',index=False)
    overall=sessions.groupby(['part','condition'],as_index=False).agg(mean_r2=('r2_mean','mean'),mean_rmse=('rmse_mm_s','mean'),negative_sessions=('r2_mean',lambda s:int((s<0).sum())),sessions=('session','size'));overall.to_csv(report/'summary.csv',index=False)
    replay=pd.read_csv(out/'replay_scores.csv');mom=replay[(replay.part=='A') & (replay.kind=='moments')].merge(raw[['part','job','session','condition','date','seed']],validate='one_to_one');mom=mom[['part','job','session','date','seed','reference_r2']].drop_duplicates();assert len(mom)==111
    mom=mom.rename(columns={'reference_r2':'r2_mean'});mom['condition']='Moments_ref';arr=pd.concat([raw,mom],ignore_index=True)
    pivot={p:group.pivot(index=['session','date','seed'],columns='condition',values='r2_mean').sort_index() for p,group in arr.groupby('part')}
    effects=[];paired=[];by_seed=[];detail=[]
    for con in contrasts():
        x=pivot[con.part][con.columns];assert not x.isna().any().any();delta=pd.Series(np.asarray(x)@np.array(con.weights),index=x.index)
        avg=delta.groupby(['session','date']).mean();dates=avg.index.get_level_values('date').to_numpy();assert (len(avg),len(set(dates)))==((37,34) if con.part=='A' else (30,28))
        s=clustered_pair(avg.to_numpy(),dates);de=clustered_pair(avg.to_numpy(),dates,weighting='date_equal');lo,hi=s['ci95'];mu=s['mean']
        neg=(x.groupby(['session','date']).mean()<0).sum();neg={col:int(v) for col,v in neg.items()}
        effects.append(dict(comparison=con.name,part=con.part,family='primary' if con.primary else 'secondary',columns=con.columns,weights=con.weights,mean=mu,ci_low=lo,ci_high=hi,p_raw=s['p_date_signflip'],p_holm=None,decision='descriptive',positive_sessions=s['positive_sessions'],negative_effect_sessions=int((avg<0).sum()),arm_negative_sessions=neg,sessions=len(avg),dates=len(set(dates)),date_equal_mean=de['mean'],date_equal_low=de['ci95'][0],date_equal_high=de['ci95'][1],date_equal_p=de['p_date_signflip'],point_vs_001='above' if mu>.01 else ('below' if mu<.01 else 'equal'),ci_vs_001='above' if lo>.01 else ('below' if hi<.01 else 'includes')))
        paired.extend(dict(comparison=con.name,part=con.part,session=sid,date=d,delta_r2=float(v)) for (sid,d),v in avg.items())
        if con.primary:detail.extend(dict(comparison=con.name,part=con.part,session=sid,date=date,seed=int(seed),delta_r2=float(v),arms={c:float(x.loc[(sid,date,seed),c]) for c in con.columns}) for (sid,date,seed),v in delta.items())
        by_seed.extend(dict(comparison=con.name,part=con.part,seed=int(i),mean_r2_delta=float(v)) for i,v in delta.groupby('seed').mean().items())
    primary=[e for e in effects if e['family']=='primary'];assert [e['comparison'] for e in primary]==inputs(out)['primary']
    for e,p in zip(primary,holm([e['p_raw'] for e in primary])):
        e['p_holm']=p;e['decision']='支持' if p<.05 and e['ci_low']>0 else ('反向' if p<.05 and e['ci_high']<0 else '证据不足')
    table(report/'primary_comparisons.csv',primary);table(report/'intervention_contrasts.csv',effects);table(report/'paired_sessions.csv',paired);table(report/'paired_seed_arms.csv',detail);table(report/'effect_by_seed.csv',by_seed)
    return effects
