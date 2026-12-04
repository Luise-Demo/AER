"""CPU scoring only after all 39 fits and 5,319 predictions are sealed."""
import csv
from pathlib import Path
import time
import h5py
import numpy as np
from src.body.data.reaching_aer_benchmark.contracts import seal
from src.body.data.reaching_aer_benchmark.io import behavior_at
from src.body.evaluation.reaching_aer_benchmark.metrics import metrics
from .common import *
from .data import times,positions
from .seal import verify_files


def independent(y,p):
    y=np.asarray(y,np.float64);p=np.asarray(p,np.float64)
    if p.shape!=y.shape or p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or not np.isfinite(y).all(): raise ValueError('Malformed predictions or truth')
    values=[];ss=[];tt=[]
    for target,prediction in zip(y.T,p.T):
        diff=target-prediction; centered=target-target.mean()
        sse=float(np.dot(diff,diff));sst=float(np.dot(centered,centered));ss.append(sse);tt.append(sst);values.append(1-sse/sst if sst>0 else None)
    rmse=float(np.sqrt(sum(ss)/y.size));avg=float(np.mean(values)) if all(v is not None for v in values) else None
    cross=metrics(y,p)
    if avg is not None: np.testing.assert_allclose([avg,*values,rmse],[cross['r2_mean'],*cross['r2_xy'],cross['rmse_mm_s']],rtol=1e-11,atol=1e-11)
    return dict(r2_x=values[0],r2_y=values[1],r2_mean=avg,rmse_mm_s=rmse,sse_x=ss[0],sse_y=ss[1],sst_x=tt[0],sst_y=tt[1],status=cross['r2_status'])


def truth_for(out,part,sid,ends,gate,archive):
    t=times(sid);lo,hi,support,ok=positions(t,ends); assert ok.all() and np.all(support[:,0]>=t[0]+60) and np.all(support[:,1]<t[-1])
    bounds=(t[0]+60,t[-1]);ledger=AccessLedger(out/part/'scoring_access.jsonl',{sid:'test'},part+'_isolated_score',gate)
    # Post-seal scoring may read the envelope of legal scoring positions in one bounded HDF slice.
    first,last=int(lo.min()),int(hi.max());ledger.record(sid,'behavior',(float(t[first]),float(t[last])),allowed=bounds,purpose='score')
    with h5py.File(dataset(sid),'r') as f: raw=-10*np.asarray(f['finger_pos'][1:3,first:last+1],np.float64).T
    g=.004;target=ends+.050;k=np.floor((target-t[0])/g+1e-10).astype(int);grid=t[0]+k*g
    sample=grid[:,None]+np.array([-1,0,1,2])[None]*g;w=(sample-t[lo])/(t[hi]-t[lo]);lp=raw[lo-first];up=raw[hi-first];pos=lp+w[...,None]*(up-lp)
    v0=(pos[:,2]-pos[:,0])/(2*g);v1=(pos[:,3]-pos[:,1])/(2*g); y=v0+((target-grid)/g)[:,None]*(v1-v0)
    # Independent legacy reader on distributed points, including both edges.
    select=np.unique(np.linspace(0,len(ends)-1,33,dtype=int));check,sup=behavior_at(dataset(sid),ends[select],TC,ledger,allowed=bounds,purpose='score')
    np.testing.assert_array_equal(support[select],sup);np.testing.assert_array_equal(y[select],check)
    evidence=dict(part=part,session=sid,source=rel(dataset(sid)),source_sha256=archive[rel(dataset(sid))],units='mm/s',endpoints=identity(ends.tolist()),query_count=len(y),archive_truth='',archive_sha256='',max_archive_error=None,position_envelope=[first,last])
    if part=='A':
        archived=O/'scores/truth'/f'{sid}_{evidence["endpoints"][:12]}.npz'
        with np.load(archived) as f:
            np.testing.assert_array_equal(f['endpoints_s'],ends);np.testing.assert_array_equal(f['behavior_support_s'],support);np.testing.assert_array_equal(f['truth'],y)
        evidence.update(archive_truth=rel(archived),archive_sha256=digest(archived),max_archive_error=0.)
    save=out/part/'truth'/f'{sid}.npz';save.parent.mkdir(exist_ok=True)
    if not save.exists(): np.savez_compressed(save,truth=y,endpoints_s=ends,behavior_support_s=support)
    else:
        with np.load(save) as f: np.testing.assert_array_equal(f['truth'],y);np.testing.assert_array_equal(f['endpoints_s'],ends);np.testing.assert_array_equal(f['behavior_support_s'],support)
    return y,evidence


def score(out):
    start=time.perf_counter();lock=protocol(out);mp=out/'models_sealed.json';pp=out/'predictions_sealed.json'
    if not (mp.is_file() and pp.is_file()): raise PermissionError('Global model and prediction seals required before target scoring')
    mr,pr=read(mp),read(pp); assert mr['protocol']==pr['protocol']==lock and mr['base_fits']==3 and mr['adapter_fits']==36 and pr['model_seal']==digest(mp) and (pr['A'],pr['B'])==(999,4320)
    verify_files(mr);verify_files(pr)
    archive=read(out/'input_fingerprints.json')['sha256'];verify_files({'files':archive})
    arm=out/'scoring_authorization.json'; confirmed(arm,dict(protocol=lock,models=digest(mp),predictions=digest(pp),source='all_models_and_predictions_verified'))
    gate=out/'scoring_capability.json'
    if not gate.exists():seal(gate,'final_model',[arm])
    event(out/'scoring_events.jsonl',stage='opened',model_seal=digest(mp),prediction_seal=digest(pp));
    with (out/'prediction_manifest.csv').open() as f: manifest=list(csv.DictReader(f))
    replay={}
    with (out/'replay_points.csv').open() as f:
        for r in csv.DictReader(f): replay[r['part'],r['job'],r['session'],r['condition']]=r
    cache={};evidence=[];scores=[];checks=[]
    for row in sorted(manifest,key=lambda r:(r['part'],r['session'],r['job'],r['condition'])):
        part,sid,job,key=[row[k] for k in ('part','session','job','condition')];cachekey=(part,sid)
        if cachekey not in cache:
            cache.clear();ends=np.load(out/part/'endpoints'/f'{sid}.npy');truth,ev=truth_for(out,part,sid,ends,gate,archive);cache[cachekey]=(ends,truth);evidence.append(ev)
        ends,truth=cache[cachekey]
        with np.load(ROOT/row['path']) as f: np.testing.assert_array_equal(f['endpoints_s'],ends); values=independent(truth,f['prediction'])
        scores.append(dict(part=part,job=job,seed=int(row['seed']),session=sid,date=sid.split('_')[1],condition=key,query_count=len(ends),**values))
        if (part,job,sid,key) in replay:
            r=replay[part,job,sid,key];ref=ROOT/r['reference']
            with np.load(ref) as f: np.testing.assert_array_equal(f['endpoints_s'],ends);old=independent(truth,f['prediction'])
            err=abs(values['r2_mean']-old['r2_mean']);assert err<=1e-5
            checks.append(dict(**r,new_r2=values['r2_mean'],reference_r2=old['r2_mean'],r2_abs_error=err))
    assert len(scores)==5319 and len(evidence)==67 and len(checks)==len(replay)
    table(out/'scores_all_seeds.csv',scores);table(out/'truth_manifest.csv',evidence);table(out/'replay_scores.csv',checks)
    write_json(out/'scores_complete.json',dict(status='complete',utc=timestamp(),seconds=time.perf_counter()-start,records=len(scores),undefined=[r for r in scores if r['status']!='defined'],
              files={rel(out/p):digest(out/p) for p in ['scores_all_seeds.csv','replay_scores.csv','truth_manifest.csv']},prediction_seal=digest(pp)))


if __name__=='__main__': score(arguments('Independently score sealed physical predictions').out)
