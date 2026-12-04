"""Isolated behavior access and re-scoring of frozen physical-unit predictions."""
from src.body.data.reaching_aer_benchmark.contracts import AccessLedger,seal as capability
from src.scripts.indy_context_calibration.data import times,positions
from src.scripts.indy_context_calibration.score import independent
from src.scripts.indy_code_teacher.access import source_values
from .core import *

@lru_cache(None)
def manifest(test):
    name='prediction_manifest.csv' if test else 'source_scores.csv'
    return pd.read_csv(H/name,dtype={'date':str})

def truth(out,s,ends,purpose):
    role=roster()[s]
    if role=='test':
        if purpose!='score' or not (out/'forecasts_sealed.json').exists():raise PermissionError('Target scoring gate')
        gate=out/'scoring_capability.json'
        if not gate.exists():capability(gate,'final_model',[out/'forecasts_sealed.json'])
    else:
        gate=None
        if role=='validation' and not (out/'days'/day(s)/'after_A.json').exists():raise PermissionError('Validation A must be committed')
    t=times(s);lo,hi,bs,ok=positions(t,ends);a,b=bounds(s,'B')
    if not(ok.all() and np.all(bs[:,0]>=a) and np.all(bs[:,1]<b)):raise PermissionError('Behavior outside B')
    ids=np.unique(np.r_[lo.ravel(),hi.ravel()])
    ledger=AccessLedger(out/'access/behavior.jsonl',{s:role},'independent_'+purpose,gate)
    y=source_values(s,t,ends,(a,b),ids,ledger,purpose)
    save_np(out/'behavior_support'/purpose/(s+'.npz'),endpoints=ends,indices=ids,behavior_s=bs,truth_hash=arrhash(y))
    return y

def grid_for(s):
    test=roster()[s]=='test';stage='test' if test else 'late'
    path=H/'grids'/s/(stage+'.npz');g=load_np(path)
    a,b=bounds(s,'B');use=mask_B(g['neural_s'],g['behavior_s'],a,b)
    ends=g['endpoints_s'];assert np.all(np.diff(ends)>0)
    np.testing.assert_array_equal(g['neural_s'],TC.neural_support(ends))
    return path,g,use

def score_session(out,s):
    test=roster()[s]=='test';stage='test' if test else 'late';gp,g,ix=grid_for(s)
    ends=g['endpoints_s'][ix];y=truth(out,s,ends,'score' if test else 'source_score')
    if test:
        tr=load_np(H/'target/truth'/(s+'.npz'));np.testing.assert_array_equal(tr['endpoints_s'],g['endpoints_s'])
        np.testing.assert_array_equal(tr['behavior_support_s'][ix],g['behavior_s'][ix]);arch_y=tr['truth'][ix]
    else:arch_y=load_np(H/'cache'/s/'late.npz')['y'][ix]
    np.testing.assert_array_equal(y,arch_y)
    df=manifest(test);sel=read(H/'selection.json')['selected'];rows=[]
    for b in ['B19','B1']:
        specs=[('MOM','day')]
        if test:specs += [(sel[b]['kd'],k) for k in ['day','student_mean']]
        for z in range(3):
            subset=df[(df.session==s)&(df.branch==b)&(df.seed==z)&(df.stage==stage)]
            path=ROOT/subset.file.iloc[0];meta0=read(path.with_suffix('.json'))
            assert digest(path)==meta0['file_sha256'] and meta0['grid_sha256']==digest(gp)
            with np.load(path) as ar:
                for key in ['endpoints_s','neural_s','behavior_s']:np.testing.assert_array_equal(ar[key],g[key])
                for model,k in specs:
                    pick=subset[(subset.model==model)&(subset.condition==k)]
                    assert len(pick)==1;r=pick.iloc[0];pred=ar[r['array']][ix]
                    assert r.physical_endpoints==arrhash(g['endpoints_s']) and r.target_updates==0
                    metric=independent(y,pred);sv=np.var(y,axis=0)
                    rows.append(dict(session=s,date=day(s),role=roster()[s],branch=b,seed=z,model=model,condition=k,n=len(ends),
                        truth_hash=arrhash(y),endpoints_hash=arrhash(ends),prediction_hash=arrhash(pred),file=r.file,array=r['array'],
                        file_sha=digest(path),weight_sha=r.weights_sha256,velocity_var_x=sv[0],velocity_var_y=sv[1],**metric))
    frame(out/'scores'/(s+'.csv'),rows)
    return rows

def actual_teacher_scores(source,cross,mapping,receiver,b,z):
    filt=lambda d:d[(d.session==receiver)&(d.role=='validation')&(d.stage=='late')&(d.model=='F0')&(d.branch==b)&(d.seed==z)]
    candidates=filt(cross);candidates=candidates[(candidates.condition=='cross')&(candidates.donor.map(day)<day(receiver))]
    assert len(candidates)==19 and set(candidates.donor)==set(sessions('train'))
    a=filt(source);mean=a[a.condition=='teacher_mean'];assert len(mean)==1
    mean=mean.iloc[0]
    return dict(neural=float(candidates.set_index('donor').loc[mapping['neural'],'r2_mean']),recent=float(candidates.set_index('donor').loc[mapping['recent'],'r2_mean']),
             actual_mean=float(mean.r2_mean),mean_array=mean['array'],mean_file=mean.file,n_donors=len(candidates))
