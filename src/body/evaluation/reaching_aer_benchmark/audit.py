"""Evidence-based completion audit; running or missing work never becomes success."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from src.body.data.reaching_aer_benchmark.contracts import digest, timestamp, verify_seal, write_json,TimeContract,assert_contained
from .metrics import metrics,validate_prediction
from .execution import verify_coverage
from .resources import usage


def audit(root:Path, *, final=False):
    result=dict(at_utc=timestamp(),status='incomplete',locks={},coverage={},failures=[],
                independently_recomputed_predictions=0,unfinished=[])
    for path in sorted((root/'locks').glob('*.json')):
        record=json.loads(path.read_text())
        try:
            verify_seal(path,record['kind'])
            result['locks'][path.name]='verified'
        except Exception as error:
            result['locks'][path.name]='failed'
            result['failures'].append(dict(artifact=str(path),error=repr(error)))
    jobs=json.loads((root/'manifests/core_jobs.json').read_text())
    counts=dict(registered=len(jobs),completed=0,failed=0,running=0,not_run=0,expected_predictions=0)
    states=[]
    for job in jobs:
        directory=root/'runs/core'/job['id']
        p=directory/'status.json'
        state=json.loads(p.read_text())['status'] if p.exists() else 'not_run'
        counts[state]+=1
        variants=1+len(job['adapters'])+int(job['scope'].startswith(('A/','B/')))
        if job['scope'].startswith('A/') and 'chronological' not in job['scope']:
            variants+=6
        expected=2*len(job['test'])*variants
        counts['expected_predictions']+=expected
        marker=root/'runs/prediction_complete'/f'{job["id"]}.json'
        predicted=len(json.loads(marker.read_text())['files']) if marker.exists() else 0
        if predicted and predicted!=expected:
            result['failures'].append(dict(job=job['id'],error='Prediction coverage mismatch',expected=expected,actual=predicted))
        states.append(dict(job=job['id'],scope=job['scope'],seed=job['seed'],training=state,
                           expected_predictions=expected,completed_predictions=predicted))
    result['coverage']['core']=counts
    write_json(root/'manifests/core_execution_reconciliation.json',states)
    if counts['completed']!=len(jobs):
        result['unfinished'].append('A/B/C training')
    external_path=root/'manifests/external_jobs.json'
    if external_path.exists():
        external=json.loads(external_path.read_text());completed=0
        for job in external:
            path=root/'runs/external'/job['id']/'complete.json'
            if not path.exists():
                continue
            record=json.loads(path.read_text())
            if record['job']!=job or record['status']!='completed':
                result['failures'].append(dict(job=job['id'],error='External training identity mismatch'))
            else:
                completed+=1
        result['coverage']['external_training']=dict(registered=len(external),completed=completed)
        if completed!=len(external):
            result['unfinished'].append('external source training')
    for name in ('CORE_FINAL_MODEL_LOCK.json','EXTERNAL_FINAL_MODEL_LOCK.json','INFERENCE_ANALYSIS_LOCK.json'):
        if name not in result['locks']:
            result['unfinished'].append('lock: '+name)
    required_groups=['core','external','diagnostics','same_session','capacity']
    for group in required_groups:
        p=root/'scores'/f'{group}_scores.json'
        if not p.exists():
            result['unfinished'].append(group+' independent scoring')
            continue
        rows=json.loads(p.read_text())
        result['coverage'][group+'_scoring']=len(rows)
        try:
            verify_coverage(root,group,rows)
        except Exception as error:
            result['failures'].append(dict(group=group,error=repr(error)))
        for row in rows:
            path=Path(row['prediction_path'])
            try:
                meta=json.loads(path.with_suffix('.json').read_text())['contract']
                validate_prediction(path,meta)
                truth=root/'scores/truth'/f'{row["session"]}_{row["query_identity"][:12]}.npz'
                with np.load(path,allow_pickle=False) as pred,np.load(truth,allow_pickle=False) as target:
                    np.testing.assert_array_equal(pred['endpoints_s'],target['endpoints_s'])
                    independent=metrics(target['truth'],pred['prediction'])
                    for key,value in independent.items():
                        if value is None or isinstance(value,str):
                            if row[key]!=value:
                                raise AssertionError('Metric mismatch: '+key)
                        else:
                            # Includes each dimension, physical RMSE and target variance.
                            np.testing.assert_allclose(np.asarray(row[key],dtype=float),np.asarray(value,dtype=float),
                                                       rtol=1e-12,atol=1e-12,equal_nan=True)
                if digest(path)!=row['prediction_sha256']:
                    raise PermissionError('Scored prediction content changed')
                cost_path=path.with_suffix('.cost.json')
                if group in ('core','external','diagnostics'):
                    cost=json.loads(cost_path.read_text())
                    if group=='core' and digest(path.with_suffix('.adaptation.pt'))!=cost['parameter_sha256']:
                        raise PermissionError('Target generated parameters changed')
                    if group=='external':
                        for checkpoint,sha in cost['adaptation_checkpoints'].items():
                            if digest(Path(checkpoint))!=sha:
                                raise PermissionError('External adaptation checkpoint changed')
                    if group=='diagnostics':
                        checkpoint=root/'runs/diagnostics'/row['job_id']/f'{row["session"]}_{row["label_seconds"]}_{row["method"]}.pt'
                        if digest(checkpoint)!=cost['checkpoint_sha256']:
                            raise PermissionError('Diagnostic checkpoint changed')
                result['independently_recomputed_predictions']+=1
            except Exception as error:
                result['failures'].append(dict(artifact=str(path),error=repr(error)))
    for name in ('core_primary_statistics.json','descriptive_statistics.json','secondary_statistics.json',
                 'actual_parameter_differences.json','external_statistics.json','diagnostic_statistics.json','costs.json',
                 'capacity_sensitivity.json','velocity_variance_and_performance.json'):
        if not (root/'tables'/name).exists():
            result['unfinished'].append('table: '+name)
    for name in ('indy_replication.png','loco_replication.png','core_paired_contrasts.png','external_comparison.png',
                 'supervised_diagnostics.png','velocity_variance_and_performance.png'):
        if not (root/'figures'/name).exists():
            result['unfinished'].append('figure: '+name)
    if not (root/'report/FINAL_REPORT.md').exists():
        result['unfinished'].append('seven-question final report')
    result['disk_bytes']=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    result['native_implementation_status']=dict(mpa='small developer-data author-operator check passed; paper performance not reproduced',
        nomad='original train_epoch incompatible; project dispatch of unchanged author operators passed training/freeze/reload checks')
    if result['disk_bytes']>120*(1024**3):
        result['failures'].append(dict(error='120GiB output storage ceiling exceeded'))
    result['cpu_resources']=usage(root)
    resource_contract=root/'protocol/CPU_RESOURCE_CONTRACT.json'
    if resource_contract.exists() and result['cpu_resources']['worker_hours']>json.loads(resource_contract.read_text())['maximum_formal_worker_hours']:
        result['failures'].append(dict(error='CPU worker-hour ceiling exceeded'))
    if final:
        data={r['session']:r for r in json.loads((root/'manifests/data_qc.json').read_text())}
        for row in data.values():
            if digest(Path(row['path']))!=row['sha256']:
                result['failures'].append(dict(error='Raw data fingerprint changed',session=row['session']))
        try:
            from .scoring import validate_registered_times
            for group in required_groups:
                score_path=root/'scores'/f'{group}_scores.json'
                if score_path.exists():
                    validate_registered_times(root,group,json.loads(score_path.read_text()))
            for group,registered_jobs in [('core',jobs),('external',json.loads(external_path.read_text()))]:
                for job in registered_jobs:
                    access=root/'runs'/group/job['id']/'access.jsonl'
                    for line in access.read_text().splitlines():
                        entry=json.loads(line)
                        if entry['session'] not in set(job['train']+job['validation']):
                            raise PermissionError('Source training accessed an unregistered or outer session')
                        assert_contained(np.asarray([entry['interval_s']]),entry['permitted_s'])
            from .frozen_cache import prepare_external_cache
            for job in json.loads(external_path.read_text()):
                prepare_external_cache(root,job,verify_only=True)
            source_lock=json.loads((root/'locks/CORE_FINAL_MODEL_LOCK.json').read_text())['at_utc']
            for path in (root/'runs/diagnostic_access').glob('*.jsonl'):
                for line in path.read_text().splitlines():
                    entry=json.loads(line)
                    if entry['kind']=='behavior':
                        start=data[entry['session']]['metadata']['recording_start_s']
                        if entry['at_utc']<source_lock or entry['interval_s'][1]>start+60+1e-8:
                            raise PermissionError('Diagnostic behavior outside post-lock first60s permission')
        except Exception as error:
            result['failures'].append(dict(error='Access/time audit: '+repr(error)))
    if not result['unfinished'] and not result['failures']:
        result['status']='completed'
    elif result['failures']:
        result['status']='failed_audit'
    destination=root/'report'/('COMPLETION_AUDIT.json' if final else 'PROGRESS_AUDIT.json')
    write_json(destination,result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--final',action='store_true');args=parser.parse_args()
    print(json.dumps(audit(args.root,final=args.final),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
