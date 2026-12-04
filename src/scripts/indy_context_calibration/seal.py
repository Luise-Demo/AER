"""Content seals for the global model and prediction barriers."""
from .common import *
from .train import last_weights
from .data import slot_session,union
from src.body.evaluation.reaching_aer_benchmark.metrics import validate_prediction


def verify_files(record):
    for p,h in record['files'].items():
        if digest(ROOT/p)!=h: raise PermissionError(f'Changed sealed file {p}')


def seal_models(out):
    lock=protocol(out); path=out/'models_sealed.json'
    if path.exists(): verify_files(read(path));return
    files={}; stages=[];budgets=[];c=inputs(out);hist=read(out/'input_fingerprints.json')['sha256']
    for j in read(out/'A/jobs.json'):
        for p in [O/'runs/core'/j['id']/'base/best.pt',O/'runs/core'/j['id']/'normalization.json',*[D/'runs'/j['id']/g/'best.pt' for g in ARCH]]:
            assert hist[rel(p)]==digest(p);files[rel(p)]=hist[rel(p)]
    for seed in c['seeds']:
        task=out/'B/models'/f'seed{seed}';norm=task/'normalization.json';files[rel(norm)]=digest(norm);base=read(task/'base/complete.json'); initial=set()
        plan=read(out/'B/plans/steps.json')[str(seed)]
        for d in [task/'base',*[task/f'n{n}'/g for n in (1,6) for g in GROUPS.values()]]:
            rec=read(d/'complete.json'); ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
            steps=2000 if d.name=='base' else 1000
            assert ck['step']==rec['step']==steps and rec['effective_exposures']==steps*192
            assert rec['contract']['protocol']==lock and rec['file_sha256']==digest(d/'last.pt') and rec['weights_sha256']==tensor_hash(ck['model'])
            assert rec['device']=='cuda:0' and rec['contract']['normalization']==files[rel(norm)]
            stage_files=[d/'last.pt',d/'complete.json',d/'attempts.jsonl']
            if d.name!='base':
                pool=int(d.parent.name[1:]);assert rec['contract']['source']==SOURCES[:pool] and rec['contract']['base_step']==2000
                assert rec['contract']['base_weights']==base['weights_sha256'] and rec['contract']['base_file']==base['file_sha256']
                frozen={k[5:]:v for k,v in ck['model'].items() if k.startswith('base.')}
                assert tensor_hash(frozen)==base['weights_sha256'] and {k:tensor_hash({k:v}) for k,v in frozen.items()}==rec['frozen_tensors']
                stage_files.extend([d/'initialization.json',d/'context_cache_keys.json']);initial.add(read(d/'initialization.json')['template_sha256'])
            for p in stage_files: files[rel(p)]=digest(p)
            attempts=[a['step']-1 for a in map(json.loads,(d/'attempts.jsonl').read_text().splitlines()) if a['kind']=='update_attempt']
            if d.name=='base':
                with np.load(out/'B/plans/base.npz') as f:
                    selected=np.unique(np.asarray(plan['base_starts'])[:,None]+np.arange(192))
                    support=union(f['behavior_support_s'][selected])
                    budgets.append(dict(seed=seed,stage='base',session=SOURCES[0],unique_read_endpoints=len(f['relative_ms']),unique_used_endpoints=len(selected),effective_exposures=steps*192,repeated_exposures=steps*192-len(selected),attempted_exposures=len(attempts)*192,used_behavior_union_s=float(np.diff(support,axis=1).sum())))
            else:
                sessions=[slot_session(pool,j) for j in plan['slot_order']]
                for sid in SOURCES[:pool]:
                    effective=sessions.count(sid)*192
                    with np.load(out/f'B/plans/support_{pool}_{sid}.npz') as f:
                        raw_seconds=float(np.diff(f['intervals_s'],axis=1).sum())
                    unique=4608//pool
                    budgets.append(dict(seed=seed,stage=str(d.relative_to(task)),session=sid,unique_read_endpoints=unique,unique_used_endpoints=unique,effective_exposures=effective,repeated_exposures=effective-unique,attempted_exposures=sum(sessions[i]==sid for i in attempts)*192,used_behavior_union_s=raw_seconds))
            stages.append(dict(seed=seed,stage=str(d.relative_to(task)),step=steps,checkpoint=rel(d/'last.pt'),checkpoint_sha256=rec['file_sha256'],weights_sha256=rec['weights_sha256'],effective_exposures=rec['effective_exposures'],attempted_exposures=rec['attempted_exposures'],seconds=rec['seconds'],peak_mib=rec['peak_allocated_mib'],uuid=rec['uuid']))
        assert len(initial)==1
        for p in [task/'base_access.jsonl',*[task/f'n{n}/source_access.jsonl' for n in (1,6)]]:
            pool=6 if p.parent.name=='n6' else 1
            rows=list(map(json.loads,p.read_text().splitlines()));assert rows and all(x['session'] in SOURCES[:pool] and x['role']=='train' for x in rows)
            files[rel(p)]=digest(p)
    assert len(stages)==39 and len(budgets)==129
    table(out/'B/checkpoints.csv',stages);table(out/'B/actual_budget_by_session.csv',budgets)
    for p in [out/'B/checkpoints.csv',out/'B/actual_budget_by_session.csv']: files[rel(p)]=digest(p)
    write_json(path,dict(status='locked',kind='final_model',utc=timestamp(),protocol=lock,files=files,base_fits=3,adapter_fits=36,A_fits=0),exclusive=True)


def seal_predictions(out):
    lock=protocol(out); mp=out/'models_sealed.json';models=read(mp);verify_files(models); assert models['protocol']==lock
    path=out/'predictions_sealed.json'
    if path.exists(): verify_files(read(path));return
    with (out/'expected_predictions.csv').open() as f: expected=list(csv.DictReader(f))
    files={}; rows=[]; refs=[];ends_cache={}; param_cache={}; logs=set(); seen=set(); model_id=digest(mp)
    for row in expected:
        part,job,sid,key=[row[k] for k in ('part','job','session','condition')]; p=pred_path(out,part,job,sid,key); seen.add(p)
        meta=read(p.with_suffix('.json')); con=meta['contract']; assert all(con[k]==row[k] for k in ('part','job','session','condition')) and int(row['seed'])==con['seed']
        assert con['protocol']==lock and con['models']==model_id and con['target_gradient_steps']==0 and con['units']=='mm/s' and con['context_seconds']==60 and con['time_contract']==asdict(TC)
        assert models['files'][con['checkpoint']]==con['checkpoint_file_sha256'] and models['files'][con['normalization']]==con['normalization_sha256']
        if part=='B':
            assert con['checkpoint_step']==(2000 if key in ('Moments','Frozen') else 1000)
        else:
            assert con['checkpoint_step']>0
        if (part,sid) not in ends_cache:
            ends=np.load(out/part/'endpoints'/f'{sid}.npy');ends_cache[part,sid]=(ends,TC.neural_support(ends),identity(ends.tolist()))
        ends,sup,eid=ends_cache[part,sid]; assert eid==con['query_identity']
        record=validate_prediction(p,con);files[rel(p)]=record['sha256'];files[rel(p.with_suffix('.json'))]=digest(p.with_suffix('.json'))
        with np.load(p) as data:
            np.testing.assert_array_equal(data['endpoints_s'],ends);np.testing.assert_array_equal(data['neural_support_s'],sup)
        pp=ROOT/con['parameters'];h=param_cache.get(pp)
        if h is None: h=param_cache[pp]=digest(pp);files[rel(pp)]=h
        assert con['parameters_sha256']==h
        rows.append(dict(**row,path=rel(p),sha256=record['sha256'],endpoint_identity=eid,query_count=len(ends),first_s=ends[0],last_s=ends[-1],parameter_file=rel(pp),parameter_sha256=h,checkpoint=con['checkpoint'],checkpoint_sha256=con['checkpoint_file_sha256'],step=con['checkpoint_step']))
        logs.add((part,job))
    actual={p for part in ('A','B') for p in (out/part/'predictions').glob('*/*/*.npz')};assert actual==seen and len(rows)==5319
    for part,job in sorted(logs):
        base=out/part/'inference'/job;r=read(base/'complete.json');assert r['status']=='complete' and r['frozen'] and r['device']=='cuda:0'
        access=list(map(json.loads,(base/'access.jsonl').read_text().splitlines()));assert access and all(e['kind']=='neural' for e in access)
        if part=='A': assert not r['cudnn'] and not r['tf32']
        else: assert not r['tf32']
        for p in base.rglob('*'):
            if p.is_file(): files[rel(p)]=digest(p)
        refs.extend(r['replays'])
    assert sum(r['part']=='A' for r in refs)==444
    table(out/'replay_points.csv',refs);table(out/'prediction_manifest.csv',rows)
    for p in [out/'replay_points.csv',out/'prediction_manifest.csv',mp]: files[rel(p)]=digest(p)
    write_json(path,dict(kind='all_predictions',status='locked',utc=timestamp(),A=999,B=4320,files=files,model_seal=model_id,protocol=lock),exclusive=True)


if __name__=='__main__':
    a=arguments('Seal and verify model or prediction coverage',lambda p:p.add_argument('phase',choices=['models','predictions']))
    (seal_models if a.phase=='models' else seal_predictions)(a.out)
