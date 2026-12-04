"""Read metadata and compare the prior experiment's immutable inputs and manifests."""
from importlib.metadata import version
import platform
import sys
from .core import *

def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    rr=roster();train=sessions('train');val=sessions('validation');target=sessions('test')
    assert list(map(len,[train,val,target]))==[19,4,14] and len(dates(rr))==34
    assert dates(val)==['20161006','20161007','20161011','20161013'] and dates(target)[0]=='20161014'
    assert all(len({rr[s] for s in rr if day(s)==d})==1 for d in dates(rr))
    thirds=[min(s for s in train if day(s)==dates(train)[i]) for i in (0,7,15)]
    arch={}
    for n in ['roles.csv','inputs.json','models_sealed.json','predictions_sealed.json','prediction_manifest.csv','source_scores.csv','source_teacher_cross.csv','test_scores.csv','selection.json','implementation_lock.json','delivery_lock.json','truth_manifest.csv']:
        arch[rel(H/n)]=digest(H/n)
    # Opaque archive fingerprints verify bytes without feeding outcome values into a forecast.
    for n in ('models_sealed.json','predictions_sealed.json','delivery_lock.json'):verify(H/n)
    code_changes=[k for k,v in read(H/'implementation_lock.json')['files'].items() if digest(ROOT/k)!=v]
    inputs=read(H/'inputs.json')
    for p,h in inputs['qc'].items():assert digest(ROOT/p)==h
    for s in train:assert digest(dataset(s))==inputs['raw'][rel(dataset(s))]
    meta_rows=[]
    for s,r in rr.items():
        t0,t1,ix=meta(s)
        for w in WINDOWS:
            lo,hi=bounds(s,w)
            meta_rows.append(dict(session=s,date=day(s),role=r,window=w,start_s=lo,stop_s=hi,t0=t0,end=t1,seconds=hi-lo,
                full_bins=N,tail_ms=24,mat_columns=json.dumps(ix.tolist()),electrodes='M1 001..096',registry_hash=identity(M1)))
    frame(a.out/'window_registry.csv',meta_rows)
    confirmed(a.out/'config.json',dict(archive=rel(H),roles=rr,perturb_sessions=thirds,archive_sha256=arch,previous_code_changes=code_changes,
        epsilon=EPS,half_rate=.5,minimum_reference_count=20,shrinkage=ALPHA,thin_repeats=16,permutations=2000,seed=SEED,bootstrap_seed=SEED+2,
        block_bins=36,block_repeats=64,primary=['prefix_current','history_3_vs_fixed','history_3_vs_last','electrode_identity','B19_corr_increment'],
        required_B={'train':56543,'validation':11903,'test':41661},session_roles=[19,4,14],contract=TC.sha256))
    confirmed(a.out/'environment.json',dict(python=sys.version,host=platform.node(),packages={k:version(k) for k in ['numpy','torch','pandas','scipy','h5py','matplotlib']},command=sys.orig_argv))
    print('registered',len(meta_rows),'windows',thirds,'old code fingerprint differences:',code_changes,flush=True)
if __name__=='__main__':run(args(__doc__))
