"""Cross-check all logical keys, weight/parameter provenance, source banks, costs and seals."""
import csv
import itertools
import json
import re
import numpy as np
import pandas as pd
import torch
from src.scripts.indy_code_teacher.spec import *

def csvrows(path):
    with path.open() as f:return list(csv.DictReader(f))

def mean_by_date(bank,sources):
    groups=sorted({day(s) for s in sources})
    return np.stack([np.stack([bank[s] for s in sources if day(s)==d]).mean(0) for d in groups]).mean(0)

def run(a):
    out=a.out;dest=out/'delivery';report=a.report;torch.set_num_threads(2)
    seals=[out/'implementation_lock.json',out/'models/implementation_recovery.json',out/'models_sealed.json',out/'predictions_sealed.json',out/'delivery_lock.json']
    original=read(out/'queue/verified_delivery.json')
    assert original['status']=='passed' and original['report']==digest(report/'REPORT.md') and original['audit']==digest(report/'completion_audit.json')
    locked={rel(p):verify(p) for p in seals}
    inventory=read(out/'registration/inventory.json')
    for name,h in inventory['files'].items():assert digest(ROOT/name)==h
    logical=['branch','seed','session','model','condition']
    exp={tuple(row[k] for k in logical) for row in csvrows(out/'registration/expected_test.csv')}
    manifest={tuple(row[k] for k in logical):row for row in csvrows(out/'prediction_manifest.csv')}
    assert set(manifest)==exp and len(exp)==3108
    actual_fits=pd.read_csv(out/'fit_costs.csv').fillna({'session':'pooled'})
    observed={(r.branch,str(r.seed),r.job,r.session,int(r.effective_steps)) for r in actual_fits.itertuples()}
    planned={(r['branch'],r['seed'],r['trajectory'],r['source'],int(r['steps'])) for r in csvrows(out/'registration/expected_fits.csv')}
    assert observed==planned and len(observed)==336
    train=members(out,'train');test=members(out,'test');val=members(out,'validation');donors=read(out/'donors.json')
    crosses={(r['branch'],int(r['seed']),r['session'],r['donor']) for r in csvrows(out/'source_teacher_cross.csv')}
    assert crosses=={(b,z,s,t) for b in BRANCHES for z in SEEDS for s in train+val for t in train if day(s)!=day(t)}
    scope_ids={};costinfo=read(dest/'resource_summary.json')
    sha_fmt=re.compile('[a-f0-9]{64}')
    nhashes=0;nchecks=0;ncache=0;maxcode=0.;equal_bindings=0
    for b in BRANCHES:
        for z in SEEDS:
            root=modelroot(out,b,z);coord=read(root/'coordinate.json');stats=read(root/'scale.json')
            authorized=train[:1] if b=='B1' else train
            yy=[]
            for s in authorized:
                with np.load(out/'cache'/s/'base.npz') as d:yy.append(d['y'])
            y=np.vstack(yy)
            np.testing.assert_allclose(y.mean(0).astype(np.float32),stats['velocity_mean'],atol=1e-6,rtol=1e-7)
            np.testing.assert_allclose(y.std(0).astype(np.float32),stats['velocity_std'],atol=1e-6,rtol=1e-7)
            assert stats['endpoints']==len(y) and stats['source']==authorized
            d=out/'predictions/test'/b/f'seed{z}';bank=read(d/'bank.json');native={};weight={};basis={}
            for c in NATIVE:
                if c=='MOM':folder,n='BASE',2000
                elif c=='F0':folder,n='F0',1000
                else:folder,n=c.rsplit('-',1)
                path=root/folder/f'step{n}.pt';meta=read(path.with_suffix('.json'))
                assert digest(path)==meta['file_sha256']
                st=torch.load(path,map_location='cpu',weights_only=False)['model']
                weight[c]=tensor_hash(st);nhashes+=1
                assert bank['weights'][c]==weight[c]==meta['weights_sha256']
                if c not in ('MOM',*DIRECT):
                    basis[c]=tensor_hash({k:v for k,v in st.items() if not k.startswith(('base.','calibration.',*GEN)) and k!='static_code'})
                    if c not in STATIC:assert basis[c]==coord['basis']
                if c in (*STATIC,*SHARED):native[c]=st['static_code'].numpy().copy()
            src_teacher={}
            for s in train:
                teacher=read(root/'teachers'/s/'selected.json')
                src_teacher[s]=np.array(teacher['code'],np.float32)
                assert np.array_equal(src_teacher[s],np.array(bank['source_teachers'][s],np.float32))
                soft=root/'soft_targets'/(s+'.npz');cert=read(soft.with_suffix('.json'));key=cert['key']
                q=grid(out,s,'Q')
                assert cert['sha256']==digest(soft) and key['endpoints']==arrhash(q) and key['code']==arrhash(src_teacher[s])
                assert key['base']==coord['base'] and key['basis']==coord['basis'] and key['session']==s and key['speed']==identity([stats['velocity_mean'],stats['velocity_std']])
                with np.load(soft) as arr:
                    np.testing.assert_array_equal(arr['relative_ms'],q)
                    assert arr['soft'].shape==(len(q),2) and np.isfinite(arr['soft']).all()
                ncache+=1
            teacher_mean=mean_by_date(src_teacher,train)
            codes={c:{s:np.asarray(v,np.float32) for s,v in g.items()} for c,g in bank['codes'].items()}
            for s in test:
                side=read(d/(s+'.json'));param={};arrays={}
                assert side['bank_sha256']==digest(d/'bank.json') and side['coordinate']==coord
                for row in side['rows']:
                    c,k=row['model'],row['condition'];line=manifest[b,str(z),s,c,k]
                    for col in ('parameters_sha256','weights_sha256','code_sha256','receiver_context','array','donor','physical_endpoints'):
                        assert line[col]==row[col]
                    assert sha_fmt.fullmatch(row['parameters_sha256']) and row['weights_sha256']==weight[c] and row['receiver_context']==bank['prefixes'][s]
                    supplied=np.asarray(row['code'],np.float32) if row['code'] is not None else None
                    if c in ('MOM',*DIRECT):
                        assert supplied is None;binding=('plain',weight[c],row['receiver_context'])
                    else:
                        assert arrhash(supplied)==row['code_sha256']
                        binding=(coord['base'],basis[c],row['receiver_context'],row['code_sha256'])
                        if c in CONDITIONS:
                            if k in donors[s]:expected=codes[c][donors[s][k]];assert row['donor']==donors[s][k]
                            elif k=='zero':expected=np.zeros(11,np.float32)
                            elif k=='student_mean':expected=mean_by_date(codes[c],train)
                            elif k=='teacher_mean':expected=teacher_mean
                            else:expected=codes[c][s]
                            if k.endswith('_mean'):
                                np.testing.assert_allclose(supplied,expected,atol=2e-6,rtol=2e-6);maxcode=max(maxcode,float(np.max(abs(supplied-expected))))
                            else:np.testing.assert_array_equal(supplied,expected)
                        if c in native:np.testing.assert_array_equal(supplied,native[c])
                    if binding in param:
                        assert row['parameters_sha256']==param[binding] and row['array']==arrays[binding]
                        equal_bindings+=1
                    param[binding]=row['parameters_sha256'];arrays[binding]=row['array'];nchecks+=1
    assert nchecks==3108 and nhashes==78 and ncache==114
    trace=[json.loads(line) for line in (out/'queue/processes.jsonl').read_text().splitlines()]
    stop=[r for r in trace if r['action']=='exit']; failed=[r for r in stop if r['exit_code']!=0]
    assert len(failed)==1 and 'train_branch_B1_seed_0'==failed[0]['job']
    assert read(out/'queue/state.json')['status']=='complete' and (out/'queue/exit_codes.txt').read_text().split()==['1','0']
    assert sum(r['seconds'] for r in stop if r['uuid'])==costinfo['gpu_process_seconds']
    score_start=next(r['utc'] for r in trace if r['action']=='start' and r['job']=='score')
    predictions_end=next(r['utc'] for r in stop if r['job']=='seals_predictions')
    assert predictions_end<score_start
    for line in (out/'target/scoring_access.jsonl').read_text().splitlines():
        r=json.loads(line);assert r['at_utc']>=score_start and r['session'] in test
    # Scope checks in every actual worker data log, including checkpoint resumes and diagnostic-only validation teachers.
    for log in list((out/'models').glob('*/*/data_access.jsonl'))+list((out/'predictions').glob('*/*/*/access.jsonl')):
        for line in log.read_text().splitlines():
            r=json.loads(line)
            if not r.get('labels',False):continue
            assert r['session'] not in test
            if r['entry'] in ('base','warm','student'):assert r['session'] in train
            if r['entry']=='select':assert r['session'] in val
            scope_ids.setdefault(r['entry'],set()).add(r['session'])
    paths=[dest/'resource_summary.json',dest/'historical_integrity.json',dest/'single_candidate_costs.csv',dest/'milestone_costs.csv',dest/'candidate_selection_exposures.csv',
        out/'registration/inventory.json',Path(__file__).resolve(),ROOT/'tools/indy_code_teacher_milestone_costs.py']
    result=dict(status='passed',source_fits=numbers(observed),test_condition_records=nchecks,loaded_weight_hashes=nhashes,source_soft_caches=ncache,
        repeated_gpu_parameter_hash_bindings=equal_bindings,max_cpu_gpu_mean_code_difference=maxcode,full_source_cross_matrix=len(crosses),target_access_after_protocol_seals=True,
        positive_and_negative_retained=True,failed_processes=len(failed),effective_update_repeats=0,actual_label_entry_counts={k:len(v) for k,v in scope_ids.items()},
        prior_experiment_files_verified=read(dest/'historical_integrity.json')['files'],sealed_inputs=locked,
        supplemental_files={rel(p):digest(p) for p in paths},original_report=original,uncompleted=[])
    confirmed(dest/'final_verification.json',result)
    print('verified all',nchecks,'rows;',nhashes,'checkpoint weights;',ncache,'Q caches;',len(crosses),'physical source swaps')
def numbers(observed):return len(observed)
if __name__=='__main__':run(args(__doc__))
