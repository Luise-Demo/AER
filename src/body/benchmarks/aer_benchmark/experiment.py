"""External retraining under one explicit, independently locked data contract."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import AccessLedger, digest, identity, verify_seal, write_json
from src.body.models.reaching_aer_benchmark import current_model, BenchmarkAER
from src.body.trainers.reaching_aer_benchmark.runtime import fit_current, seed_all
from src.body.evaluation.reaching_aer_benchmark.metrics import metrics
from .data import ExternalBlock, normalization, representation
from .mpa import make_snn

PROJECT = Path(__file__).resolve().parents[4]


def jobs_for_external(root, selected_folds=(0,1,2,3,4)):
    folds = json.loads((root/'manifests/five_folds.json').read_text())
    jobs=[]
    for fold in selected_folds:
        rows = [r for r in folds if r['fold']==fold and r['animal']=='indy']
        train = sorted(r['session'] for r in rows if r['role']=='train')
        validation = sorted(r['session'] for r in rows if r['role']=='validation')
        test = sorted(r['session'] for r in rows if r['role']=='test')
        for budget in ('single_source','multisource'):
            for version in ('unified','native_time'):
                if version=='native_time' and fold!=0:
                    continue  # Prespecified resource gate: sensitivity only on fold0.
                for method in ('aer','snn','lfads'):
                    for seed in (0,1,2):
                        j = dict(scope=f'D/indy/fold{fold}/{budget}/{version}', budget=budget, version=version,
                            fold=fold, method=method, seed=seed, train=train[:1] if budget=='single_source' else train,
                            validation=train[:1] if budget=='single_source' else validation, test=test,
                            source_train_interval=[0,180] if budget=='single_source' else [0,300],
                            source_validation_interval=[180,300] if budget=='single_source' else [0,300])
                        j['id']=identity(j)[:20]; jobs.append(j)
    return jobs


def nomad_subprocess(root, arguments, log, timeout=21600):
    command = [str(PROJECT/'.venvs/nomad_native/bin/python'),
               str(PROJECT/'src/body/benchmarks/aer_benchmark/nomad_runner.py'), *map(str,arguments),
               '--vendor',str(PROJECT/'third_party/nomad_aer_20261012')]
    with Path(log).open('a',buffering=1) as stream:
        stream.write(json.dumps({'command':command})+'\n')
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'Pinned NoMAD subprocess failed, exit={result.returncode}; see {log}')


def fit_job(root:Path, job:dict):
    lock = root/'locks/EXTERNAL_TRAINING_LOCK.json'
    verify_seal(lock,'training')
    torch.set_num_threads(2)
    seed_all(job['seed'])
    task=root/'runs/external'/job['id']; task.mkdir(parents=True,exist_ok=True)
    if (task/'complete.json').exists():
        record=json.loads((task/'complete.json').read_text())
        if record['job']!=job or record['training_lock_sha256']!=digest(lock):
            raise PermissionError('External completed fit identity changed')
        for path,expected in record['checkpoints'].items():
            if digest(Path(path))!=expected:
                raise PermissionError('External checkpoint changed')
        return record
    rows={r['session']:r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    roles={s:'source_fit_or_time_validation' for s in job['train']+job['validation']}
    if set(roles)&set(job['test']):
        raise PermissionError('External date roles overlap')
    ledger=AccessLedger(task/'access.jsonl',roles,job['scope'])
    contract,binary=representation(job['version'],job['method'])
    train=[ExternalBlock(rows[s],ledger,contract,begin=job['source_train_interval'][0],
             end=job['source_train_interval'][1],binary=binary) for s in job['train']]
    val=[ExternalBlock(rows[s],ledger,contract,begin=job['source_validation_interval'][0],
             end=job['source_validation_interval'][1],binary=binary) for s in job['validation']]
    stats=normalization(train)
    write_json(task/'normalization.json',stats)
    nm,ns,ym,ys=[torch.tensor(stats[k]) for k in ('neural_mean','neural_std','velocity_mean','velocity_std')]
    cost=dict(permitted_source_sessions=len(train), source_selection_sessions=len(val),
        permissible_endpoint_seconds=sum(len(b.query)*.02 for b in train),
        source_fit_intervals=[dict(session=b.sid,allowed=[b.start,b.stop]) for b in train],
        source_validation_intervals=[dict(session=b.sid,allowed=[b.start,b.stop]) for b in val])
    started=time.perf_counter()
    checkpoints={}
    if job['method']=='lfads':
        tx,ty,vx,vy=[],[],[],[]
        time_arrays=[]
        exposure=[]
        for pool,xs,labels in ((train,tx,ty),(val,vx,vy)):
            for b in pool:
                x,y,t,support=b.lfads_sequences(maximum=1200 if pool is train else 64)
                xs.append(x); labels.append((y-ym.numpy())/ys.numpy())
                if pool is train:
                    time_arrays.append(t)
                exposure.append(dict(session=b.sid,role='train' if pool is train else 'validation',
                    unique_label_times=len(np.unique(t)), sequence_count=len(x),
                    label_support_min=float(support[:,0].min()),label_support_max=float(support[:,1].max())))
        arrays=task/'source_arrays.npz'
        np.savez_compressed(arrays,train_x=np.concatenate(tx),train_y=np.concatenate(ty),
                            valid_x=np.concatenate(vx),valid_y=np.concatenate(vy),
                            train_times_s=np.concatenate(time_arrays),
                            train_sessions=np.concatenate([np.full(len(v),b.sid) for v,b in zip(tx,train)]),
                            valid_groups=np.concatenate([np.full(len(v),i,dtype=int) for i,v in enumerate(vx)]))
        nomad_subprocess(root,['train','--directory',task/'lfads','--arrays',arrays,
            '--output',task/'lfads_result.json','--seed',job['seed'],'--updates',1000,'--batch',192],task/'nomad.log')
        cost.update(sequence_label_exposure=exposure, lfads=json.loads((task/'lfads_result.json').read_text()))
        sampled=[json.loads(line)['sequence_indices'] for line in (task/'lfads/source_sampling.jsonl').read_text().splitlines()]
        used=np.unique(np.asarray(sampled).ravel())
        cost['actual_sampled_sequences']=int(np.asarray(sampled).size)
        cost['actual_unique_source_sequences']=len(used)
        cost['actual_endpoint_label_exposure_seconds']=int(np.asarray(sampled).size)*contract.history_bins*.02
        cost['actual_unique_endpoint_label_seconds']=len(used)*contract.history_bins*.02
        checkpoints[str(task/'lfads_source_startup/lfads_source.h5')]=digest(task/'lfads_source_startup/lfads_source.h5')
        for path in (task/'lfads').rglob('*'):
            if path.is_file() and (path.name=='checkpoint' or path.name.startswith(('selected_weights','ckpt')) or path.suffix=='.yaml' or '.data-' in path.name or path.suffix=='.index'):
                checkpoints[str(path)]=digest(path)
    else:
        def select(step,stage):
            rng=np.random.default_rng(int(identity([job['seed'],stage,step])[:8],16))
            b=train[int(rng.integers(len(train)))]
            begin=int(rng.integers(max(1,len(b.query)-192+1)))
            ids=np.arange(begin,min(begin+192,len(b.query)))
            with (task/f'{stage}_sampling.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=step,session=b.sid,indices=[int(ids[0]),int(ids[-1])],
                                       count=len(ids),endpoint_seconds=len(ids)*.02))+'\n')
            return b,ids
        base=current_model() if job['method']=='aer' else make_snn(contract.stride_ms)
        def predict(model,x,parameters=None):
            if parameters is not None:
                return model.predict(x,parameters)
            if job['method']=='snn':
                return model(x.transpose(1,2))[:,:,-1]
            return model.velocity_decoder(model.encoder((x-nm)/ns)[:,-1])
        def validation(model,adapted=False):
            values=[]
            for b in val:
                p=model.infer(train[0].contexts[32],b.contexts[60]) if adapted else None
                ix=np.arange(0,len(b.query),5)
                preds=[(predict(model,b.bank.batch(part),p)*ys+ym).numpy()
                       for part in np.array_split(ix,max(1,int(np.ceil(len(ix)/384))))]
                values.append(metrics(b.y[ix].numpy(),np.concatenate(preds))['r2_mean'])
            return float(np.mean(values))
        def batch(model,step):
            b,ix=select(step,'base'); x,y=b.batch(ix)
            return predict(model,x),(y-ym)/ys,x.new_zeros(())
        identity_contract=dict(job=job,objective='current_only',stage='external_base',
            normalization=stats,training_lock_sha256=digest(lock))
        optimizer=torch.optim.AdamW(base.parameters(),lr=.001,weight_decay=.0001)
        record=fit_current(base,optimizer,directory=task/'base',contract=identity_contract,steps=2000,
            train_batch=batch,validation=validation,allow_cpu=True)
        cost['base']=dict(seconds=record['elapsed_s'],updates=2000,parameters=sum(p.numel() for p in base.parameters()))
        checkpoints[str(task/'base/best.pt')]=digest(task/'base/best.pt')
        if job['method']=='aer':
            adapter=BenchmarkAER(copy.deepcopy(base),stats,history_bins=contract.history_bins)
            def batch_adapter(model,step):
                b,ix=select(step,'aer'); x,y=b.batch(ix)
                p=model.infer(train[0].contexts[32],b.contexts[(30,60)[step%2]])
                q=model.infer(train[0].contexts[32],train[0].contexts[32])
                diagonal,mixing=model.channel_penalties(p)
                penalty=.0001*(model.parameter_penalty(q)+model.parameter_penalty(p)+diagonal+mixing)
                return model.predict(x,p),(y-ym)/ys,penalty
            optimizer=torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad],lr=.001,weight_decay=.0001)
            record=fit_current(adapter,optimizer,directory=task/'aer',
                contract=dict(identity_contract,stage='external_aer',base_sha256=digest(task/'base/best.pt')),
                steps=1000,train_batch=batch_adapter,validation=lambda m:validation(m,True),allow_cpu=True)
            cost['aer']=dict(seconds=record['elapsed_s'],updates=1000,
                parameters=sum(p.numel() for p in adapter.parameters() if p.requires_grad))
            checkpoints[str(task/'aer/best.pt')]=digest(task/'aer/best.pt')
    cost['total_seconds']=time.perf_counter()-started
    result=dict(status='completed',job=job,training_lock_sha256=digest(lock),checkpoints=checkpoints,cost=cost)
    write_json(task/'complete.json',result,exclusive=True)
    return result
