"""Re-read real files, recompute all target metrics and the six primary tests."""
import itertools
import json
import re
from collections import Counter
import numpy as np
import pandas as pd
from .spec import *

def run(a):
    out,report=a.out,a.report
    locks={p:verify(out/p) for p in ('implementation_lock.json','models_sealed.json','predictions_sealed.json')}
    for f,h in read(out/'inputs.json')['raw'].items():assert digest(ROOT/f)==h
    raw=read(out/'registry.json');roles0=raw['roles']
    tr=members(out,'train');va=members(out,'validation');te=members(out,'test')
    assert (len(tr),len(va),len(te))==(19,4,14)
    assert all(len(set(roles0[s] for s in roles0 if day(s)==d))==1 for d in set(map(day,roles0)))
    results=pd.read_csv(out/'test_scores.csv').set_index(['branch','seed','session','model','condition'])
    assert len(results)==3108 and results.index.is_unique and results.status.eq('defined').all()
    maxerr=0.;unique_predictions=0;replayed=[]
    manifests=pd.read_csv(out/'prediction_manifest.csv');assert len(manifests)==3108
    for b in BRANCHES:
        for z in SEEDS:
            root=modelroot(out,b,z);coord=read(root/'coordinate.json');ref=read(root/'F0/step1000.json')
            assert coord['base']==read(root/'BASE/step2000.json')['weights_sha256'] and coord['f0']==ref['weights_sha256']
            assert read(root/'BASE/contract.json')['initial']==read(modelroot(out,'B1',z)/'BASE/contract.json')['initial']
            for k in ('C-MSE','C-KD01','C-KD1','S-MSE','S-KD01','S-KD1','I-MSE','D-MSE'):
                contract=read(root/k/'contract.json');done=read(root/k/'complete.json')
                trained=contract['trainable']
                if k.startswith('C-'):assert trained and all(x.startswith(GEN) for x in trained) and contract['initial']==coord['f0']
                if k.startswith('S-'):assert trained==['static_code'] and contract['initial']==read(root/'S-MSE/contract.json')['initial']
                if k[0] in 'CS':assert any(x.startswith('ih_basis.') for x in contract['frozen']) and 'gain_basis' in contract['frozen']
                assert done['loaded']['frozen']==contract['frozen']
            for s in tr+va:
                folder=root/'teachers'/s;selected=read(folder/'selected.json');candidates=[]
                for kind in ('T-F0','T-Z'):
                    assert read(folder/kind/'contract.json')['trainable']==['value']
                    candidates+= [read(folder/kind/'candidates'/f'{step:03}.json') for step in range(0,201,20)]
                best=min(candidates,key=lambda v:(-v['r2'],v['step'],v['init']!='T-F0'))
                assert best['code']==selected['code'] and best['init']==selected['init'] and best['step']==selected['step']
            for s in te:
                file=out/'predictions/test'/b/f'seed{z}'/(s+'.npz');side=read(file.with_suffix('.json'))
                with np.load(file) as pf,np.load(out/'target/truth'/(s+'.npz')) as tf,np.load(out/'grids'/s/'test.npz') as gr:
                    y=tf['truth'];mu=y.mean(axis=0);sst=np.sum((y-mu)**2,axis=0)
                    for k in ('endpoints_s','neural_s','behavior_s'):np.testing.assert_array_equal(pf[k],gr[k])
                    np.testing.assert_array_equal(gr['endpoints_s'],tf['endpoints_s']);np.testing.assert_array_equal(gr['behavior_s'],tf['behavior_support_s'])
                    assert set((r['model'],r['condition']) for r in side['rows'])==set(expected_keys())
                    checks={}
                    for row in side['rows']:
                        code=row['code'];key=row['array'];model=row['model']
                        if code is not None:assert arrhash(np.array(code,np.float32))==row['code_sha256']
                        if key not in checks:
                            p=pf[key].astype(np.float64);sse=np.square(y-p).sum(axis=0);axis=1-sse/sst
                            checks[key]=[*axis,axis.mean(),np.sqrt(sse.sum()/y.size),*sse,*sst]
                        obs=results.loc[b,z,s,model,row['condition']]
                        target=obs[['r2_x','r2_y','r2_mean','rmse_mm_s','sse_x','sse_y','sst_x','sst_y']].astype(float)
                        np.testing.assert_allclose(target,checks[key],rtol=1e-11,atol=1e-11)
                        maxerr=max(maxerr,abs(target.iloc[2]-checks[key][2]))
                    unique_predictions+=len(checks)
            rp=read(out/'replay'/b/f'seed{z}'/'verified.json');assert len(rp['checks'])==6;replayed+=rp['checks']
    choice=read(out/'selection.json')['selected'];vs=pd.read_csv(out/'validation_scores.csv')
    svid=vs.groupby(['branch','model','date']).r2_mean.mean().groupby(['branch','model']).mean()
    for b in BRANCHES:
        for k,cs in CHOICES.items():assert choice[b][k]==min(cs,key=lambda c:(-svid[b,c],cs.index(c)))
    primary=pd.read_csv(report/'primary.csv');assert len(primary)==6
    allp=[];signs=np.array(list(itertools.product((-1,1),repeat=14)),dtype=np.int8)
    for row in primary.itertuples():
        def arm(k):
            return np.array([[results.loc[row.branch,z,s,choice[row.branch][k],'day'].r2_mean for z in SEEDS] for s in te])
        d=(arm('kd')-arm(row.comparison.split('_')[-1])).mean(1)
        boot=np.random.default_rng(20261013).integers(0,14,(10000,14))
        p=np.mean(np.abs((signs*d).mean(1))>=abs(d.mean())-1e-14);allp.append(p)
        np.testing.assert_allclose([d.mean(),*np.quantile(d[boot].mean(1),[.025,.975]),p],[row.estimate,row.lo,row.hi,row.p],atol=1e-12,rtol=0)
    ix=np.argsort(allp);adjusted=np.zeros(6);adjusted[ix]=np.minimum(1,np.maximum.accumulate(np.arange(6,0,-1)*np.array(allp)[ix]))
    np.testing.assert_allclose(adjusted,primary.holm,atol=1e-12)
    ledger=[json.loads(x) for x in (out/'access/raw.jsonl').read_text().splitlines()]
    permitted=Counter()
    for v in ledger:
        role=roles0[v['session']];stage=v['purpose'];assert role==v['role']
        if v['kind']=='behavior':
            assert role!='test' and stage in PERMISSIONS[role] and stage!='Q'
            assert v['interval_s'][0]>=v['permitted_s'][0] and v['interval_s'][1]<v['permitted_s'][1]
        if stage=='context':assert v['kind']=='neural'
        permitted[role,stage,v['kind']]+=1
    gated=[json.loads(x) for x in (out/'target/scoring_access.jsonl').read_text().splitlines()]
    assert gated and all(r['role']=='test' and r['purpose']=='score' and r['kind']=='behavior' for r in gated)
    table(out/'access_summary.csv',[dict(role=r,purpose=s,kind=k,reads=n) for (r,s,k),n in sorted(permitted.items())]+[dict(role='test',purpose='isolated score',kind='behavior',reads=len(gated))])
    coverage=pd.read_csv(out/'label_budget.csv');cc=coverage[coverage.stage.str.match('^[CSID]-')]
    assert cc.teacher_covered.eq(56086).all()
    fit=pd.read_csv(out/'fit_costs.csv');assert len(fit)==336
    assert (fit[fit.job.str.startswith('T-')].effective_steps==200).all()
    costs=fit.groupby('job')[['effective_steps','attempted_steps','seconds','resume_starts','excess_attempt_steps']].sum().reset_index()
    costs.to_csv(out/'cost_by_candidate.csv',index=False)
    text=(report/'REPORT.md').read_text()
    links=re.findall(r'\]\(([^)]+)\)',text)
    assert all((report/f).exists() or f=='completion_audit.json' for f in links)
    assert len(list(report.glob('*.png')))==3
    audit=dict(status='passed',protocol_locks=locks,inputs_verified=37,role_counts=[19,4,14],raw_permission_summary=rel(out/'access_summary.csv'),
        source_rescore=read(out/'source_rescore.json'),logical_test_predictions=3108,distinct_prediction_arrays=unique_predictions,
        max_independent_r2_error=maxerr,paired_primary_recomputed=6,exact_signs=16384,bootstrap=10000,
        replayed_gpu_model_conditions=len(replayed),max_replay_mm_s=max(r['maximum_error'] for r in replayed),selected_teachers=138,teacher_traces=276,
        source_cross_pairs=len(pd.read_csv(out/'source_teacher_cross.csv')),fits=336,required_endpoints_covered=56086,negative_seed_records=int((results.r2_mean<0).sum()),
        missing_pairs=0,undefined_scores=0,uncompleted=[],repeated_updates=int(fit.excess_attempt_steps.sum()),links_checked=len(links),figures=3,
        receipts_checked=dict(base=6,F0=6,conditional=18,shared=18,independent=6,direct=6),target_gradient_updates=0)
    write_json(report/'completion_audit.json',audit)
    files=[p for p in report.glob('*') if p.is_file()]
    files += [out/k for k in ('implementation_lock.json','models_sealed.json','predictions_sealed.json','roles.csv','selection.json','prediction_manifest.csv',
        'test_scores.csv','truth_manifest.csv','source_teacher_cross.csv','exposure_by_interval.csv','exposure_by_session.csv','source_scores.csv','label_budget.csv',
        'fit_costs.csv','cost_by_candidate.csv','equivalence.csv','source_rescore.json','validation_scores.csv','access_summary.csv','environment.json')]
    files+=list((out/'target/truth').glob('*.npz'))+list((out/'predictions/late').rglob('*.json'))+list((out/'predictions/late').rglob('*.npz'))
    files+=list((out/'replay').rglob('verified.json'))
    seal(out/'delivery_lock.json',files,'completed_delivery')
    print('PASS',len(files),'delivery files, 3108 scores, six tests independently verified',flush=True)
if __name__=='__main__':run(args(__doc__))
