"""Isolated target behavior scoring after both global seals."""
import csv
import numpy as np
from src.body.data.reaching_aer_benchmark.contracts import seal as capability
from src.scripts.indy_context_calibration.score import independent,truth_for
from .access import permit
from .seals import all_rows
from .spec import *

def run(a):
    out=a.out;mp=out/'models_sealed.json';pp=out/'predictions_sealed.json'
    if not mp.exists() or not pp.exists():raise PermissionError('Global model and prediction seals required')
    verify(out/'implementation_lock.json');mh=verify(mp);ph=verify(pp)
    confirmed(out/'scoring_authorization.json',dict(models=mh,predictions=ph))
    gate=out/'scoring_capability.json'
    if not gate.exists():capability(gate,'final_model',[out/'scoring_authorization.json'])
    source=read(out/'inputs.json')['raw']
    (out/'target').mkdir(exist_ok=True);scores=[];checks=[];evidence=[]
    for s in members(out,'test'):
        permit(roles(out)[s],'test','score')
        assert digest(dataset(s))==source[rel(dataset(s))]
        with np.load(out/'grids'/s/'test.npz') as f:
            ends=f['endpoints_s'];ns=f['neural_s'];bs=f['behavior_s']
        y,ev=truth_for(out,'target',s,ends,gate,source);evidence.append(ev)
        for branch in BRANCHES:
            for seed in SEEDS:
                path=out/'predictions/test'/branch/f'seed{seed}'/(s+'.npz')
                rec=read(path.with_suffix('.json'))
                assert rec['file_sha256']==digest(path)
                with np.load(path) as blob:
                    for key,val in [('endpoints_s',ends),('neural_s',ns),('behavior_s',bs)]:np.testing.assert_array_equal(blob[key],val)
                    unique={};local={}
                    for row in rec['rows']:
                        key=row['array']
                        if key not in unique:unique[key]=independent(y,blob[key])
                        assert row['physical_endpoints']==arrhash(ends) and row['target_updates']==0
                        idx=(row['model'],row['condition']);local[idx]=key
                        scores.append(dict(branch=branch,seed=seed,session=s,date=day(s),model=idx[0],condition=idx[1],n=len(y),**unique[key]))
                    assert set(local)==set(expected_keys())
                    mom=local['MOM','day'];teacher=local[CONDITIONS[0],'teacher_mean']
                    for c in CONDITIONS:
                        zero=local[c,'zero'];a0=blob[zero];am=blob[mom]
                        np.testing.assert_allclose(a0,am,atol=.001,rtol=1e-5)
                        diff=abs(unique[zero]['r2_mean']-unique[mom]['r2_mean'])
                        assert diff<=1e-5
                        np.testing.assert_array_equal(blob[local[c,'teacher_mean']],blob[teacher])
                        checks.append(dict(branch=branch,seed=seed,session=s,model=c,zero_max_mm_s=float(abs(a0-am).max()),zero_delta_R2=diff,teacher_mean_max_mm_s=0.))
    table(out/'test_scores.csv',scores);table(out/'truth_manifest.csv',evidence);table(out/'equivalence.csv',checks)
    late=list(all_rows(out,'late'))
    validation=list(all_rows(out,'select'))
    import itertools
    max_src_error=0.
    for (s,stage,file),group in itertools.groupby(sorted(late+validation,key=lambda r:(r['session'],r['stage'],r['file'])),key=lambda r:(r['session'],r['stage'],r['file'])):
        with np.load(out/'cache'/s/(stage+'.npz')) as cache, np.load(ROOT/file) as preds:
            y=cache['y']; seen={}
            for row in group:
                key=row['array']
                if key not in seen:seen[key]=independent(y,preds[key])
                check=seen[key]
                for k in ('r2_x','r2_y','r2_mean','rmse_mm_s','sse_x','sse_y','sst_x','sst_y'):
                    np.testing.assert_allclose(row[k],check[k],rtol=1e-11,atol=1e-11)
                max_src_error=max(max_src_error,abs(row['r2_mean']-check['r2_mean']))
    write_json(out/'source_rescore.json',dict(validation=len(validation),late=len(late),max_r2_difference=max_src_error))
    table(out/'source_scores.csv',late)
    cross=[r for r in late if r['condition']=='cross']
    assert len(cross)==6*(336+76)
    for b in BRANCHES:
        for z in SEEDS:
            for role,n in [('train',336),('validation',76)]:
                assert sum(r['branch']==b and r['seed']==z and r['role']==role for r in cross)==n
    table(out/'source_teacher_cross.csv',cross)
    print('independently scored',len(scores),'target rows and',len(cross),'source swaps',flush=True)
if __name__=='__main__':run(args(__doc__))
