"""Bind raw, frozen-query cache aliases to complete immutable provenance."""
from __future__ import annotations
import fcntl
import json
from pathlib import Path
from src.body.data.reaching_aer_benchmark.contracts import digest,identity,write_json
from src.body.benchmarks.aer_benchmark.data import representation,common_query


def prepare_external_cache(root:Path,job:dict,*,verify_only=False):
    if job['method']!='lfads':return
    rows={r['session']:r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    project=Path(__file__).resolve().parents[4]
    code={str(p):digest(p) for p in [project/'src/body/data/reaching_aer_benchmark/io.py',
        project/'src/body/data/reaching_aer_benchmark/contracts.py',project/'src/body/data/reaching_aer_benchmark/episodes.py',
        project/'src/body/benchmarks/aer_benchmark/data.py',project/'src/body/benchmarks/aer_benchmark/predict.py']}
    contract,_=representation(job['version'],job['method'])
    directory=root/'cache/external_frozen_query';directory.mkdir(parents=True,exist_ok=True)
    for sid in job['test']:
        row=rows[sid];meta=row['metadata'];raw=Path(row['path']);stat=raw.stat()
        query=common_query(meta['recording_start_s'],meta['recording_end_s'])
        key=dict(session=sid,raw_data_sha256=row['sha256'],raw_bytes=stat.st_size,raw_mtime_ns=stat.st_mtime_ns,
            interval_s=[float(contract.neural_support(query)[0,0]),float(query[-1])],
            query_identity=identity(query.tolist()),preprocessing_contract=contract.__dict__,code_fingerprints=code,
            checkpoint_lock_sha256=digest(root/'locks/EXTERNAL_FINAL_MODEL_LOCK.json'),
            normalization_source='none applied to this raw count cache; downstream source normalizations are in final model lock',
            purpose='frozen inference input only;never adapted statistics or latents')
        payload=dict(identity=identity(key),key=key)
        cache=directory/f'{sid}_{contract.sha256[:12]}.npz';provenance=cache.with_suffix('.provenance.json')
        with cache.with_suffix('.building.lock').open('a') as stream:
            fcntl.flock(stream,fcntl.LOCK_EX)
            if verify_only and (not cache.exists() or not provenance.exists()):
                raise PermissionError('Missing registered frozen query cache/provenance')
            if provenance.exists():
                if json.loads(provenance.read_text())!=payload:
                    raise PermissionError('Frozen query cache provenance changed')
            elif cache.exists():
                raise PermissionError('Unregistered preexisting query cache')
            else:
                write_json(provenance,payload,exclusive=True)
            fcntl.flock(stream,fcntl.LOCK_UN)
