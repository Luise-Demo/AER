"""Independent scorer shared by external and explicitly supervised result tables."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from src.body.data.reaching_aer_benchmark.contracts import AccessLedger, TimeContract, digest, identity, verify_seal, write_json
from src.body.data.reaching_aer_benchmark.io import behavior_at
from .metrics import metrics,validate_prediction


def score_group(root:Path,group:str,files:list[str],lock:Path):
    verify_seal(lock,'final_model')
    paths=sorted(Path(p) for p in files)
    actual=sorted((root/'predictions'/group).rglob('*.npz'))
    if paths!=actual or len(set(paths))!=len(paths):
        raise RuntimeError('Missing, duplicate, or unregistered prediction artifacts')
    rows={r['session']:r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    truth_cache={}; scores=[]
    for path in paths:
        meta=json.loads(path.with_suffix('.json').read_text())['contract']
        validate_prediction(path,meta)
        with np.load(path,allow_pickle=False) as arrays:
            sid=meta['session']; times=arrays['endpoints_s']
            if meta['query_identity']!=identity(times.tolist()):
                raise PermissionError('Physical query timestamps differ from contract')
            key=(sid,meta['query_identity'])
            if key not in truth_cache:
                row=rows[sid]
                ledger=AccessLedger(root/'runs'/f'{group}_scoring_access.jsonl',{sid:'test'},'independent_'+group,lock)
                y,support=behavior_at(Path(row['path']),times,TimeContract(),ledger,
                    allowed=(row['metadata']['recording_start_s'],row['metadata']['recording_end_s']),purpose='score')
                truth_cache[key]=y
                out=root/'scores/truth'/f'{sid}_{meta["query_identity"][:12]}.npz'
                out.parent.mkdir(parents=True,exist_ok=True)
                if out.exists():
                    with np.load(out,allow_pickle=False) as old:
                        np.testing.assert_array_equal(old['truth'],y)
                        np.testing.assert_array_equal(old['endpoints_s'],times)
                        np.testing.assert_array_equal(old['behavior_support_s'],support)
                else:
                    with out.open('xb') as f:
                        np.savez_compressed(f,truth=y,endpoints_s=times,behavior_support_s=support)
            scores.append(dict(meta,**metrics(truth_cache[key],arrays['prediction']),prediction_path=str(path),
                               prediction_sha256=digest(path)))
    write_json(root/'scores'/f'{group}_scores.json',scores)
    return scores


def completed_files(root:Path,markers:list[Path]):
    files=[]
    for p in markers:
        if not p.exists():
            raise RuntimeError(f'Not all registered runs completed: {p}')
        record=json.loads(p.read_text())
        if record['status']!='completed':
            raise RuntimeError('Unsuccessful prediction marker')
        files.extend(record['files'])
    return files


def validate_registered_times(root:Path,group:str,rows:list[dict]):
    """Reconstruct expected physical queries independently of prediction manifests."""
    data={r['session']:r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    checked=set()
    for row in rows:
        sid=row['session'];meta=data[sid]['metadata']
        a,b=meta['recording_start_s'],meta['recording_end_s']
        key=(sid,row['query_identity'])
        if key in checked:
            continue
        if group=='external':
            contract=TimeContract(20,20,600,count_interval='left_open_right_closed')
            times=contract.query_endpoints(a,b,60,20)
        elif group=='same_session':
            end=a+np.floor((b-a)/.02)*.02
            begin=a+np.floor(((a+.8*(b-a))-a)/.02)*.02
            times=TimeContract().query_endpoints(a,end,begin-a,20)
        else:
            times=TimeContract().query_endpoints(a,b,60,20)
        if identity(times.tolist())!=row['query_identity']:
            raise PermissionError('Predicted times violate the registered common query')
        checked.add(key)
    return len(checked)
