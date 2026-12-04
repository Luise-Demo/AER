"""Measured training, deployment and target adaptation costs, kept distinct."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from src.body.data.reaching_aer_benchmark.contracts import TimeContract,write_json,identity


def support_union(support):
    merged=[]
    for a,b in support:
        if merged and a<=merged[-1][1]:
            merged[-1][1]=max(merged[-1][1],float(b))
        else:
            merged.append([float(a),float(b)])
    return sum(b-a for a,b in merged)


def raw_label_support_metadata(path):
    # Timestamp metadata only; reproduces all raw interpolation/difference bounds.
    with h5py.File(path,'r') as stream:
        times=np.asarray(stream['t']).ravel()
    c=TimeContract()
    ends=c.query_endpoints(float(times[0]),min(float(times[-1]),float(times[0])+300),60,20)
    return label_support(times,ends)


def label_support(times,ends):
    k=np.floor((ends+.05-times[0])/.004+1e-10).astype(int)
    positions=times[0]+k[:,None]*.004+np.asarray([-1,0,1,2])[None]*.004
    upper=np.searchsorted(times,positions,side='left').clip(1,len(times)-1)
    return np.column_stack((times[upper[:,0]-1],times[upper[:,-1]]))


def collect(root:Path):
    jobs=json.loads((root/'manifests/core_jobs.json').read_text())
    training=[]
    data={r['session']:r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    supports={}
    for job in jobs:
        task=root/'runs/core'/job['id']
        if not (task/'scope_complete.json').exists():
            raise RuntimeError('Cannot summarize partial core training as completed cost')
        record=json.loads((task/'scope_complete.json').read_text())
        from src.body.trainers.reaching_aer_benchmark.workflow import make_base
        from src.body.models.reaching_aer_benchmark import BenchmarkAER,BenchmarkE1
        stats=json.loads((task/'normalization.json').read_text())
        for stage in ['base',*job['adapters']]:
            checkpoint=task/stage/'best.pt'
            complete=json.loads((task/stage/'complete.json').read_text())
            samples=[json.loads(line) for line in (task/f'{stage}_sampling.jsonl').read_text().splitlines()]
            exact_union=0.;per_session=[]
            for sid in {r['session'] for r in samples}:
                if sid not in supports:
                    supports[sid]=raw_label_support_metadata(data[sid]['path'])
                support=supports[sid];mask=np.zeros(len(support),dtype=bool)
                for sample in samples:
                    if sample['session']==sid:
                        first,last=sample['first_index'],sample['last_index']
                        np.testing.assert_allclose([support[first,0],support[last,1]],sample['raw_behavior_support_s'],atol=1e-9,rtol=0)
                        mask[first:last+1]=True
                exact=support_union(support[mask]);exact_union+=exact
                selected=[r for r in samples if r['session']==sid]
                per_session.append(dict(session=sid,animal=data[sid]['animal'],
                    unique_endpoint_seconds=int(mask.sum())*.02,unique_raw_label_support_seconds=exact,
                    sampled_endpoint_exposure_seconds=sum(r['endpoint_seconds'] for r in selected),updates=len(selected),
                    permitted_endpoint_seconds=len(support)*.02,permitted_raw_label_support_seconds=support_union(support)))
            exposure=dict(record['cost'][stage])
            exposure['sampled_block_raw_support_envelope_seconds']=exposure['unique_raw_label_support_seconds']
            exposure['unique_raw_label_support_seconds']=exact_union
            model=make_base(job['animal_input'])
            if stage!='base':
                model=BenchmarkE1(model,stats) if stage=='e1' else BenchmarkAER(model,stats,mode=stage)
            training.append(dict(job_id=job['id'],scope=job['scope'],seed=job['seed'],stage=stage,
                seconds=complete['elapsed_s'],updates=complete['updates'],
                base_parameters=record['cost']['source_parameters'],best_checkpoint_bytes=checkpoint.stat().st_size,
                resume_checkpoint_bytes=(task/stage/'last.pt').stat().st_size,
                shared_training_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                deployment_parameters=sum(p.numel() for p in model.parameters()),per_session_exposure=per_session,
                normalization_label_sessions=stats['train_sessions'],
                normalization_labels='all permissible source endpoints in listed normalization sessions; counted separately from sampled loss exposure',
                **exposure))
    targets=[]
    inventory=json.loads((root/'runs/nomad_parameter_inventory.json').read_text())
    for group in ('core','external','diagnostics'):
        for path in (root/'predictions'/group).rglob('*.cost.json'):
            metadata=path.with_name(path.name.replace('.cost.json','.json'))
            if not metadata.exists():
                raise RuntimeError('Cost has no prediction identity')
            meta=json.loads(metadata.read_text())['contract']
            cost=json.loads(path.read_text())
            if group=='external':
                adaptation=cost.get('adaptation') or {}
                cost['target_gradient_steps']=adaptation.get('target_gradient_steps',adaptation.get('updates',0))
            if group=='external' and meta['method']=='gru':
                source=json.loads((root/'runs/external'/meta['job_id']/'complete.json').read_text())
                cost['raw_reported_shared_model_parameters']=cost['shared_model_parameters']
                cost['shared_model_parameters']=source['cost']['base']['parameters']
                cost['parameter_count_correction']='baseline GRU deploys its base only; raw shared job metadata includes AER container'
            if group=='external' and meta['method'] in ('lfads','nomad'):
                cost['raw_reported_shared_model_parameters']=cost['shared_model_parameters']
                cost['shared_model_parameters']=inventory['source']['trainable_parameter_elements']
                head=sum(int(np.prod(v['shape'])) for v in inventory['source']['variables'] if 'behavior_decoder' in v['name'] and v['trainable'])
                cost['active_deployment_parameter_elements']=(inventory['dayk']['trainable_parameter_elements']+head) if meta['method']=='nomad' else cost['shared_model_parameters']
                cost['actual_runtime_container_parameter_elements']=inventory['source']['trainable_parameter_elements']+(inventory['dayk']['trainable_parameter_elements'] if meta['method']=='nomad' else 0)
                cost['parameter_count_correction']='TF raw .weights includes nontrainable state; inventory separates source parameters, active target chain and both-model author container'
            targets.append(dict(group=group,**meta,**cost))
    write_json(root/'tables/target_cost_records.json',targets)
    pd.json_normalize(targets).to_csv(root/'tables/target_cost_records.csv',index=False)
    pd.DataFrame(training).to_csv(root/'tables/training_cost_records.csv',index=False)
    comparisons=[]
    def phase_cost(scope,seed,stage):
        row=next(r for r in training if r['scope']==scope and r['seed']==seed and r['stage']==stage)
        return row
    for fold in range(5):
        for seed in (0,1,2):
            for budget in ('fixed_total','fixed_per_animal'):
                for kind in ('shared_joint','animal_input_joint'):
                    for aer in (False,True):
                        scopes=[f'C/{fold}/specialist_{a}' for a in ('indy','loco')]
                        joint_scope=f'C/{fold}/{budget}/{kind}'
                        selected=['base','aer'] if aer else ['base']
                        s=[phase_cost(scope,seed,stage) for scope in scopes for stage in selected]
                        j=[phase_cost(joint_scope,seed,stage) for stage in selected]
                        final_stage='aer' if aer else 'base'
                        comparisons.append(dict(fold=fold,seed=seed,budget=budget,kind=kind,aer=aer,
                            two_specialists_training_seconds=sum(r['seconds'] for r in s),
                            one_joint_training_seconds=sum(r['seconds'] for r in j),
                            two_specialists_deployment_checkpoint_bytes=sum(phase_cost(scope,seed,final_stage)['best_checkpoint_bytes'] for scope in scopes),
                            one_joint_deployment_checkpoint_bytes=phase_cost(joint_scope,seed,final_stage)['best_checkpoint_bytes'],
                            two_specialists_base_parameters=sum(phase_cost(scope,seed,'base')['base_parameters'] for scope in scopes),
                            one_joint_base_parameters=phase_cost(joint_scope,seed,'base')['base_parameters'],
                            two_specialists_total_parameters=sum(phase_cost(scope,seed,final_stage)['deployment_parameters'] for scope in scopes),
                            one_joint_total_parameters=phase_cost(joint_scope,seed,final_stage)['deployment_parameters'],
                            actual_exposure=[dict(scope=r['scope'],stage=r['stage'],
                                unique_endpoint_seconds=r['unique_endpoint_seconds'],
                                sampled_endpoint_exposure_seconds=r['sampled_endpoint_exposure_seconds']) for r in s+j]))
    ext=[];raw_times={}
    def timestamps(sid):
        if sid not in raw_times:
            with h5py.File(data[sid]['path'],'r') as f:raw_times[sid]=np.asarray(f['t']).ravel()
        return raw_times[sid]
    for path in (root/'runs/external').glob('*/complete.json'):
        r=json.loads(path.read_text());job=r['job'];exposures=[]
        if job['method']=='lfads':
            sampled=[json.loads(line)['sequence_indices'] for line in (path.parent/'lfads/source_sampling.jsonl').read_text().splitlines()]
            ids=np.asarray(sampled).ravel();used=np.unique(ids)
            with np.load(path.parent/'source_arrays.npz',allow_pickle=False) as arrays:
                sessions=arrays['train_sessions'];times=arrays['train_times_s']
                for sid in job['train']:
                    selected=used[sessions[used]==sid];unique_times=np.unique(times[selected].ravel())
                    exposures.append(dict(stage='lfads',session=sid,unique_endpoint_seconds=len(unique_times)*.02,
                        unique_raw_label_support_seconds=support_union(label_support(timestamps(sid),unique_times)),
                        sampled_endpoint_exposure_seconds=int(np.sum(sessions[ids]==sid))*times.shape[1]*.02))
        else:
            from src.body.benchmarks.aer_benchmark.data import common_query
            for stage in ('base','aer') if job['method']=='aer' else ('base',):
                samples=[json.loads(line) for line in (path.parent/f'{stage}_sampling.jsonl').read_text().splitlines()]
                for sid in job['train']:
                    t=timestamps(sid);a=t[0]+job['source_train_interval'][0];b=min(t[-1],t[0]+job['source_train_interval'][1])
                    q=common_query(a,b);mask=np.zeros(len(q),bool)
                    chosen=[s for s in samples if s['session']==sid]
                    for sample in chosen:mask[sample['indices'][0]:sample['indices'][1]+1]=True
                    exposures.append(dict(stage=stage,session=sid,unique_endpoint_seconds=int(mask.sum())*.02,
                        unique_raw_label_support_seconds=support_union(label_support(t,q[mask])),
                        sampled_endpoint_exposure_seconds=sum(s['endpoint_seconds'] for s in chosen),updates=len(chosen)))
        ext.append(dict(job=job,cost=r['cost'],sampled_loss_exposure=exposures,
            normalization_label_sessions=job['train'],normalization_labels='all permitted source endpoints'))
    same=[]
    for path in (root/'runs/same_session').glob('*/complete.json'):
        record=json.loads(path.read_text());sid,seed=path.parent.name.rsplit('_',1);seed=int(seed)
        t=timestamps(sid);a,b=float(t[0]),float(t[-1]);end=a+np.floor(((a+.6*(b-a))-a)/.02)*.02
        q=TimeContract().query_endpoints(a,end,0,20);mask=np.zeros(len(q),bool)
        for step in range(2000):
            rng=np.random.default_rng(int(identity([sid,seed,step])[:8],16))
            first=int(rng.integers(max(1,len(q)-192+1)));mask[first:min(first+192,len(q))]=True
        same.append(dict(session=sid,seed=seed,**record,gru_unique_sampled_endpoint_seconds=int(mask.sum())*.02,
            gru_sampled_endpoint_exposure_seconds=2000*min(192,len(q))*.02,
            gru_unique_raw_label_support_seconds=support_union(label_support(t,q[mask])),
            ridge_and_normalization_endpoint_seconds=len(q)*.02,
            ridge_and_normalization_raw_label_support_seconds=support_union(label_support(t,q)),
            reconstruction='fixed registered sid/seed/step generator;read timestamp metadata only'))
    from .resources import usage
    result=dict(device='CPU; GPUs remained occupied unless a later device amendment states otherwise',
        threads_per_worker=2,core_training_worker_hours=sum(r['seconds'] for r in training)/3600,
        inference_timing='resident tensors; batch1 2 warmups + 10 repeats where recorded; excludes disk IO and transfer',
        target_records=len(targets),training_records=training,external_training=ext,
        nomad_parameter_inventory=inventory,
        external_source_training_worker_hours=sum(r['cost']['total_seconds'] for r in ext)/3600,
        external_target_gradient_worker_hours=sum((r.get('adaptation') or {}).get('elapsed_s',(r.get('adaptation') or {}).get('adaptation_seconds',0)) for r in targets if r['group']=='external')/3600,
        same_session_references=same,all_formal_occupied_worker_accounting=usage(root),
        joint_vs_two_specialists=comparisons,
        limitations=['CPU process peak RSS is not a per-model memory allocation peak',
            'NoMAD raw optimizer iteration counters are restored checkpoint state; actual performed updates are the registered updates field and sampling logs',
            'Equal permitted label budgets and update exposure do not force identical realized unique sampled endpoints',
            'Saved best-checkpoint size includes serialization and provenance; resume checkpoints are not deployment storage',
            'SNN CPU/GPU runtime is not neuromorphic hardware energy'])
    write_json(root/'tables/costs.json',result)
    pd.json_normalize(comparisons).to_csv(root/'tables/joint_cost_comparison.csv',index=False)
    return result
