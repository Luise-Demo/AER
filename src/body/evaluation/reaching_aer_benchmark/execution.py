"""Exact registered coverage, independently of files that happen to exist."""
from __future__ import annotations
import json
from pathlib import Path
from src.body.data.reaching_aer_benchmark.contracts import write_json


def expected(root:Path):
    core=json.loads((root/'manifests/core_jobs.json').read_text())
    external=json.loads((root/'manifests/external_jobs.json').read_text())
    data=json.loads((root/'manifests/data_qc.json').read_text())
    groups={k:[] for k in ('core','external','diagnostics','same_session','capacity')}
    for job in core:
        variants=['frozen']+(['moments'] if job['scope'].startswith(('A/','B/')) else [])+job['adapters']
        if job['scope'].startswith('A/') and 'chronological' not in job['scope']:
            variants+=['mean_code','donor_code','fixed_gate','fixed_code','fixed_both','no_moments']
        for sid in job['test']:
            for method in variants:
                for seconds in (30,60):
                    groups['core'].append(dict(job_id=job['id'],scope=job['scope'],session=sid,
                        seed=job['seed'],method=method,context_seconds=seconds))
            if job['scope'].startswith('B/') and job['scope'].endswith('/natural'):
                for method in ('readout','input','both'):
                    for seconds in (5,30,60):
                        groups['diagnostics'].append(dict(job_id=job['id'],scope=job['scope'],session=sid,
                            seed=job['seed'],method=method,label_seconds=seconds))
            if job['scope'].startswith('C/') and job['scope'].endswith('/shared_joint'):
                for method in ('frozen','aer'):
                    groups['capacity'].append(dict(scope=job['scope'],session=sid,seed=job['seed'],method=method,context_seconds=60))
    for job in external:
        for sid in job['test']:
            for method in {'aer':['gru','aer'],'snn':['snn','mpa'],'lfads':['lfads','nomad']}[job['method']]:
                for seconds in (30,60):
                    groups['external'].append(dict(job_id=job['id'],scope=job['scope'],session=sid,
                        seed=job['seed'],method=method,context_seconds=seconds,version=job['version'],budget=job['budget']))
    for row in data:
        if row['animal']=='loco' and row['eligible']:
            for seed in (0,1,2):
                for method in ('gru','ridge'):
                    groups['same_session'].append(dict(session=row['session'],seed=seed,method=method))
    return groups


def verify_coverage(root:Path,group:str,scores:list[dict]):
    registered=expected(root)[group]
    keys=sorted(registered[0])
    wanted=sorted(tuple(r[k] for k in keys) for r in registered)
    got=sorted(tuple(r[k] for k in keys) for r in scores)
    if wanted!=got:
        raise RuntimeError(f'{group} does not match registered session/method/seed/budget coverage: {len(got)} vs {len(wanted)}')
    return len(got)


def register(root:Path):
    groups=expected(root)
    core=json.loads((root/'manifests/core_jobs.json').read_text())
    external=json.loads((root/'manifests/external_jobs.json').read_text())
    records=[]
    for group,jobs in [('core',core),('external',external)]:
        for job in jobs:
            records.append(dict(group=group,phase='base_fit',job=job,fit_count=1))
            for adapter in job.get('adapters', ['aer'] if job.get('method')=='aer' else []):
                records.append(dict(group=group,phase='shared_adapter_fit',job_id=job['id'],adapter=adapter,fit_count=1))
    summary=dict(base_neural_fits=len(core)+len(external)+30,ridge_fits=30,
        shared_adapter_fits=sum(len(j['adapters']) for j in core)+36,
        target_gradient_fits=dict(mpa=540,nomad=540,supervised_diagnostic=1269),
        prediction_files={g:len(rows) for g,rows in groups.items()},
        frozen_or_intervention_variants_are_not_extra_base_fits=True,
        selection='three seeds;one hyperparameter candidate per registered method;no outer selection',
        supersedes='initial candidate matrix;native_time sensitivity limited to fold0 in external contract')
    write_json(root/'manifests/formal_execution_plan.json',dict(summary=summary,training=records,prediction_and_scoring=groups),exclusive=True)
    return summary
