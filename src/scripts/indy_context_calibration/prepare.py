"""Register physical endpoint/role/sampling manifests before any fit or prediction."""
from collections import defaultdict
from dataclasses import asdict
import xml.etree.ElementTree as ET
import numpy as np
from .common import *
from .data import times, positions, legal_grid, slot_ms, slot_session, checked_support, union


def register_budget(out, cfg):
    rows=[]; slot_rows=[]; prefix_rows=[]; source_t={s:times(s) for s in SOURCES}
    base_plan=None
    for n in (0,1,6):
        items=defaultdict(list); index=set()
        for j in (range(24) if n else [-1]):
            sid=slot_session(n,j) if n else SOURCES[0]; t=source_t[sid]
            if n:
                ms=slot_ms(j); lo=180000+5000*j; hi=lo+5000
            else:
                lo,hi=60000,180000; ms,_=legal_grid(t,lo,t[0]+hi/1000);base_plan=ms
            ends=t[0]+ms/1000; permitted=(t[0]+lo/1000,t[0]+hi/1000)
            supports,ids=checked_support(t,ends,permitted)
            index.update((sid,int(k)) for k in ms)
            filename=f'B/plans/{"base" if not n else f"n{n}_slot{j:02d}"}.npz'
            np.savez_compressed(out/filename,relative_ms=ms,endpoints_s=ends,neural_support_s=TC.neural_support(ends),behavior_support_s=supports,position_indices=ids,allowed_s=np.array(permitted))
            items[sid].append((ms,supports,ids));slot_rows.append(dict(source_days=n,slot=j,session=sid,endpoints=len(ms),file=filename))
        if n: assert len(index)==4608
        for sid,values in items.items():
            raw_union=union(np.concatenate([s for _,s,_ in values])); ids=np.unique(np.concatenate([i for _,_,i in values])); count=sum(len(ms) for ms,_,_ in values)
            filename=f'B/plans/support_{n}_{sid}.npz'; np.savez_compressed(out/filename,intervals_s=raw_union,position_indices=ids)
            rows.append(dict(stage='base' if n==0 else 'adapter',source_days=n or 1,session=sid,unique_query=count,raw_positions=len(ids),raw_support_intervals=len(raw_union),raw_support_union_s=float(np.diff(raw_union,axis=1).sum()),file=filename))
            if n: assert count==(4608 if n==1 else 768)
        if n:
            for sid in items: prefix_rows.append(dict(source_days=n,session=sid,prefix_s=60,reference_overlap_s=32 if sid==SOURCES[0] else 0))
    plans={}
    for seed in cfg['seeds']:
        rng=np.random.default_rng(seed); order=np.concatenate([rng.permutation(24) for _ in range(42)])[:1000]
        starts=np.random.default_rng(seed).integers(0,len(base_plan)-192+1,2000)
        plans[str(seed)]=dict(slot_order=order.tolist(),base_starts=starts.tolist(),batch_size=192)
    write_json(out/'B/plans/steps.json',plans); table(out/'B/slot_manifest.csv',slot_rows);table(out/'B/source_budget.csv',rows);table(out/'B/prefix_budget.csv',prefix_rows)


def archives(out,jobs,qc):
    hashes={}; mappings=[]
    def check(path, expected=None, archived=None):
        key=rel(path); h=hashes.get(key) or digest(path)
        if expected is not None and h!=expected: raise ValueError(f'Archive fingerprint mismatch {path}')
        hashes[key]=h
        if archived and archived!=str(path): mappings.append(dict(original=archived,actual=str(path),sha256=h))
        return h
    for s,r in qc.items(): check(dataset(s),r['sha256'],r['path'])
    def lock(path):
        rec=read(path); assert rec['status']=='locked'; check(path)
        for name,h in rec['files'].items(): check(locate_archive(name),h,name)
    lock(D/'protocol_lock.json'); lock(O/'locks/PROTOCOL_LOCK.json')
    old=read(D/'legacy_hashes.json'); old={rel(locate_archive(p)):v for p,v in old.items()}
    archived={rel(locate_archive(p)) for p in read(D/'all_predictions_complete.json')['files']}
    for p in [D/'all_predictions_complete.json',D/'FINAL_REQUIREMENTS_AUDIT.json',D/'completion_audit.json',O/'manifests/core_jobs.json',O/'manifests/chronological.json',O/'manifests/data_qc.json',O/'locks/CORE_FINAL_MODEL_LOCK.json']:
        check(p)
    for name,h in read(D/'config.json')['code_hashes'].items(): check(locate_archive(name),h,name)
    for j in jobs:
        d=D/'runs'/j['id']; o=O/'runs/core'/j['id']; lock(d/'model_lock.json')
        for p in [o/'normalization.json',o/'base/best.pt']:
            check(p,old[rel(p)])
        assert read(o/'base/complete.json')['checkpoint_sha256']==check(o/'base/best.pt')
        assert read(o/'normalization.json')['train_sessions']==j['train']
        for name in ARCH:
            complete=read(d/name/'complete.json'); assert complete['contract']['train']==j['train']; check(d/name/'best.pt',complete['checkpoint_sha256']);check(d/name/'complete.json')
        for sid in j['test']:
            for name in [*ARCH,'moments']:
                path=(MOMENTS/'predictions'/j['id']/f'{sid}_moments_60.npz' if name=='moments' else D/'predictions'/j['id']/f'{sid}_{name}.npz')
                assert (name=='moments' and rel(path) in old) or rel(path) in archived
                side=read(path.with_suffix('.json')); assert side['identity']==identity(side['contract']);check(path,side['sha256']);check(path.with_suffix('.json'))
                if name=='moments': assert old[rel(path)]==hashes[rel(path)]
                else: assert side['contract']['model_lock_sha256']==hashes[rel(d/'model_lock.json')]
    write_json(out/'input_fingerprints.json',dict(root=str(ROOT),sha256=hashes,relocations=mappings,opaque_raw_file_hashes=True))


def prepare(args):
    out=args.out; reg=out/'registration.json'; plan=args.report/'EXPERIMENT_PLAN.md'
    if reg.exists():
        assert read(reg)['plan_sha256']==digest(plan)
    else: write_json(reg,dict(utc=timestamp(),plan_sha256=digest(plan)),exclusive=True)
    if (out/'prepared.json').exists(): return
    assert not (out/'protocol_lock.json').exists()
    for p in ['A/endpoints','B/endpoints','B/plans']: (out/p).mkdir(parents=True,exist_ok=True)
    jobs=read(D/'jobs.json'); core={j['id']:j for j in read(O/'manifests/core_jobs.json')}
    for j in jobs: assert all(j[k]==core[j['id']][k] for k in ('train','test','validation','scope','seed'))
    qc={r['session']:r for r in read(O/'manifests/data_qc.json') if r['animal']=='indy' and r['eligible']}
    dates=sorted({r['date'] for r in qc.values()}); source=[min(s for s in qc if qc[s]['date']==d) for d in dates[:6]]; assert source==SOURCES
    targets=sorted(s for s in qc if qc[s]['date']>dates[5]); assert len(targets)==30 and len(dates)==34 and targets[0]=='indy_20160622_01'
    older=[r for r in read(O/'manifests/chronological.json') if r['animal']=='indy' and r['role']=='test']; assert len({r['date'] for r in older})==7
    cfg=dict(run_id=args.run_id,created_utc=timestamp(),seeds=[0,1,2],sources=source,targets=targets,groups=GROUPS,
             akeys=akeys(),bkeys=bkeys(),time_contract=asdict(TC),steps_base=2000,steps_adapter=1000,batch_size=192,
             lr=.001,weight_decay=.0001,clip=1.,regularization=.0001,inference_batch=384,
             alpha_policy='11-code-only fixed heads or sigmoid joint alpha',selection='last',stats_seed=20261013,
             bootstrap=10000,permutations=100000,practical=.01,point_tolerance={'moments':[.001,1e-5],'aer':[.01,1e-4]},r2_tolerance=1e-5,
             primary=['A_Cres-Cfull','B6_G5-G4','B_G6sources','B_G6sources-G1source','B6_C5-C6'],historical_chronological_test=older)
    write_json(out/'config.json',cfg);write_json(out/'A/jobs.json',jobs)
    archives(out,jobs,qc)
    roles=[]; donor={};expected=[]
    for j in jobs:
        assert len(j['train'])==6
        for role in ('train','test','validation'):
            for s in j[role]: roles.append(dict(job=j['id'],fold=j['fold'],seed=j['seed'],session=s,date=qc[s]['date'],role=role,reference_s=32 if s==j['train'][0] else 0,context_s=60 if role!='validation' else 0))
        for s in j['test']:
            expected.extend(dict(part='A',job=j['id'],seed=j['seed'],session=s,condition=k) for k in akeys())
    table(out/'A/roles.csv',roles); roles=[]
    for s,r in qc.items():
        date=r['date']
        for n in (1,6):
            role='train' if s in source[:n] else ('test' if s in targets else 'unused')
            roles.append(dict(source_days=n,session=s,date=date,role=role,prefix_s=60 if role!='unused' else 0,reference_s=32 if s==source[0] else 0))
        t=times(s); a=TC.query_endpoints(t[0],t[-1],60,20);np.save(out/'A/endpoints'/f'{s}.npy',a)
        if s in targets:
            _,b=legal_grid(t,60000,t[-1]);np.save(out/'B/endpoints'/f'{s}.npy',b)
            previous=[k for k in targets if qc[k]['date']<date]
            donor[s]=min(k for k in previous if qc[k]['date']==qc[previous[-1]]['date']) if previous else source[0]
            for seed in cfg['seeds']:
                expected.extend(dict(part='B',job=f'seed{seed}',seed=seed,session=s,condition=k) for k in bkeys())
    assert len(expected)==5319 and len({tuple(x.values()) for x in expected})==5319
    table(out/'B/roles.csv',roles);table(out/'B/donors.csv',[dict(session=s,donor=d) for s,d in donor.items()]);write_json(out/'B/donors.json',donor)
    table(out/'expected_predictions.csv',expected);register_budget(out,cfg)
    write_json(out/'prepared.json',dict(utc=timestamp(),status='prepared',a_records=999,b_records=4320))


def lock(args):
    out=args.out
    if (out/'protocol_lock.json').exists():protocol(out);return
    pilot=read(out/'pilot/passed.json'); assert pilot['status']=='passed'
    for name in ('existing_contracts','regressions'):
        suite=ET.parse(out/'logs'/f'{name}.xml').getroot().find('testsuite');assert int(suite.get('tests'))>0 and all(int(suite.get(k))==0 for k in ('failures','errors','skipped'))
    for j in read(out/'A/jobs.json'):
        for sid in j['test']:
            q=np.load(out/'A/endpoints'/f'{sid}.npy')
            for g in [*ARCH,'moments']:
                p=(MOMENTS/'predictions'/j['id']/f'{sid}_moments_60.npz' if g=='moments' else D/'predictions'/j['id']/f'{sid}_{g}.npz')
                with np.load(p) as f:
                    np.testing.assert_array_equal(q,f['endpoints_s'])
                    np.testing.assert_array_equal(TC.neural_support(q),f['neural_support_s'])
    paths=[p for p in out.rglob('*') if p.is_file() and ('logs' not in p.parts and 'pilot' not in p.parts or p.name=='passed.json') and p.suffix in ('.json','.csv','.npy','.npz') and p.name not in ('queue_state.json','first_device_check.json') and 'queue' not in p.parts]
    paths += list(Path(__file__).parent.glob('*.py'))+[args.report/'EXPERIMENT_PLAN.md',args.report/'run_queue.sh',ROOT/'tests/test_indy_context_calibration.py',out/'logs/existing_contracts.xml',out/'logs/regressions.xml']
    deps=read(D/'config.json')['code_hashes']; paths.extend(locate_archive(p) for p in deps if '/src/' in p)
    paths.extend([ROOT/'src/body/models/reaching_phasec1_encoder.py',ROOT/'src/body/dynamics/networks.py'])
    # Capture the source actually exercised by the real-data pilot.
    assert all(digest(ROOT/p)==h for p,h in pilot['implementation'].items())
    write_json(out/'protocol_lock.json',dict(status='locked',utc=timestamp(),files={rel(p):digest(p) for p in sorted(set(paths))}),exclusive=True)


if __name__=='__main__':
    args=arguments('Register or lock the experiment',lambda p:p.add_argument('--lock',action='store_true'))
    (lock if args.lock else prepare)(args)
