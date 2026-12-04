"""Bounded target neural adaptation and frozen predictions for external methods."""
from __future__ import annotations
import json
from pathlib import Path
import time
import fcntl
import resource
import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import AccessLedger, digest, identity, verify_seal, write_json
from src.body.data.reaching_aer_benchmark.io import NeuralReader
from src.body.data.reaching_aer_benchmark.episodes import WindowBank
from src.body.models.reaching_aer_benchmark import current_model, BenchmarkAER
from src.body.trainers.reaching_aer_benchmark.runtime import seed_all
from src.body.evaluation.reaching_aer_benchmark.metrics import save_predictions, validate_prediction
from .data import representation, common_query, binary_context
from .mpa import make_snn, adapt, finite_windows
from .experiment import nomad_subprocess


def split_neural(context, bins):
    a,b=float(context.intervals_s[0,0]),float(context.intervals_s[-1,1])
    candidates=context.intervals_s[:-1,1]
    cut=float(candidates[abs(candidates-(a+.8*(b-a))).argmin()])
    values=[finite_windows(context,bins,block_start=start,block_stop=stop).numpy().transpose(0,2,1)
            for start,stop in ((a,cut),(cut,b))]
    return values,dict(fit_interval=[a,cut],validation_interval=[cut,b],budget_seconds=b-a)


def predict_job(root:Path,job:dict):
    lock=root/'locks/EXTERNAL_FINAL_MODEL_LOCK.json'
    verify_seal(lock,'final_model')
    # Keep all behavior results sealed until every core direction is fixed too.
    verify_seal(root/'locks/CORE_FINAL_MODEL_LOCK.json','final_model')
    marker=root/'runs/external_prediction_complete'/f'{job["id"]}.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved['job']!=job or len(saved['files'])!=4*len(job['test']):
            raise PermissionError('Completed external prediction identity mismatch')
        for name in saved['files']:
            path=Path(name);meta=json.loads(path.with_suffix('.json').read_text())['contract']
            if meta['model_lock_sha256']!=digest(lock):
                raise PermissionError('External model lock changed')
            validate_prediction(path,meta)
            cost=json.loads(path.with_suffix('.cost.json').read_text())
            for artifact,expected in cost['adaptation_checkpoints'].items():
                if digest(Path(artifact))!=expected:
                    raise PermissionError('Frozen adaptation checkpoint changed')
        return saved
    torch.set_num_threads(2)
    seed_all(job['seed'])
    task=root/'runs/external'/job['id']
    stats=json.loads((task/'normalization.json').read_text())
    rows={r['session']:r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    ledger=AccessLedger(root/'runs/external_prediction_access'/f'{job["id"]}.jsonl',
        {**{s:'source' for s in job['train']},**{s:'test' for s in job['test']}},job['scope'],lock)
    contract,binary=representation(job['version'],job['method'])
    reader=NeuralReader(Path(rows[job['train'][0]]['path']),contract,ledger)
    reference=reader.context(32)
    if binary:
        reference=binary_context(reference)
    nm,ns,ym,ys=[torch.tensor(stats[k]) for k in ('neural_mean','neural_std','velocity_mean','velocity_std')]
    if job['method']=='aer':
        base=current_model()
        base.load_state_dict(torch.load(task/'base/best.pt',weights_only=False)['model'])
        model=BenchmarkAER(base,stats,history_bins=contract.history_bins)
        model.load_state_dict(torch.load(task/'aer/best.pt',weights_only=False)['model'])
        model.eval().requires_grad_(False)
    elif job['method']=='snn':
        base=make_snn(contract.stride_ms)
        base.load_state_dict(torch.load(task/'base/best.pt',weights_only=False)['model'])
        base.eval().requires_grad_(False)
    files=[]
    for sid in job['test']:
        reader=NeuralReader(Path(rows[sid]['path']),contract,ledger)
        query=common_query(reader.start,reader.stop)
        models,parameters,costs,adaptation_files={}, {}, {}, {}
        # Complete all adaptation before instantiating target query arrays.
        for seconds in (30,60):
            target=reader.context(seconds)
            if binary:
                target=binary_context(target)
            directory=task/'target_adaptation'/f'{sid}_{seconds}'
            if directory.exists() and any(directory.iterdir()):
                raise PermissionError('Incomplete external prediction attempt: preserve artifacts and register recovery before restarting')
            directory.mkdir(parents=True,exist_ok=True)
            if job['method']=='aer':
                started=time.perf_counter()
                with torch.no_grad():
                    parameters[seconds]=model.infer(reference,target)
                costs[seconds]=dict(context_seconds=seconds,target_gradient_steps=0,
                    adaptation_seconds=time.perf_counter()-started)
                p=parameters[seconds]
                torch.save(dict(tensors={k:v for k,v in vars(p).items() if torch.is_tensor(v)},
                                operators=p.operators),directory/'parameters.pt')
            elif job['method']=='snn':
                seed_all(job['seed'])
                models[seconds],costs[seconds]=adapt(base,reference,target,
                    history_bins=contract.history_bins,updates=100,batch_size=32,seed=job['seed'])
                torch.save(models[seconds].state_dict(),directory/'mpa.pt')
            else:
                (sx,sv),source_intervals=split_neural(reference,contract.history_bins)
                (tx,tv),target_intervals=split_neural(target,contract.history_bins)
                arrays=directory/'neural_only.npz'
                np.savez_compressed(arrays,source_train=sx,source_valid=sv,target_train=tx,target_valid=tv)
                result=directory/'result.json'
                if not result.exists():
                    nomad_subprocess(root,['adapt','--directory',directory/'nomad','--source',task/'lfads',
                        '--arrays',arrays,'--output',result,'--seed',job['seed'],'--updates',100,'--batch',32],
                        directory/'nomad.log')
                costs[seconds]=dict(json.loads(result.read_text()),context_seconds=seconds,
                    source_intervals=source_intervals,target_intervals=target_intervals,
                    neural_only_arrays_sha256=digest(arrays))
                models[seconds]=directory/'nomad'
            candidates=[p for p in directory.rglob('*') if p.is_file() and
                        (p.suffix in ('.pt','.yaml','.index') or p.name=='checkpoint' or '.data-' in p.name)]
            adaptation_files[seconds]={str(p):digest(p) for p in candidates}
        bank=WindowBank(reader,query,allowed=(reader.start+60,reader.stop),purpose='frozen_external_query')
        if binary:
            bank.counts=(bank.counts>0).float()
        if job['method']=='lfads':
            # This cache contains inference input only; it is never supplied to adaptation.
            query_path=root/'cache/external_frozen_query'/f'{sid}_{contract.sha256[:12]}.npz'
            query_path.parent.mkdir(parents=True,exist_ok=True)
            with query_path.with_suffix('.building.lock').open('a') as guard:
                fcntl.flock(guard,fcntl.LOCK_EX)
                if not query_path.exists():
                    x=bank.batch(np.arange(len(query))).numpy()
                    np.savez_compressed(query_path,query_x=x)
                    write_json(query_path.with_suffix('.json'),dict(session=sid,neural_contract=contract.sha256,
                        query_identity=identity(query.tolist()),sha256=digest(query_path),purpose='frozen_query_only'),exclusive=True)
                fcntl.flock(guard,fcntl.LOCK_UN)
            cache_meta=json.loads(query_path.with_suffix('.json').read_text())
            if cache_meta['sha256']!=digest(query_path) or cache_meta['query_identity']!=identity(query.tolist()):
                raise PermissionError('Frozen inference cache identity mismatch')
        variants={'aer':['gru','aer'],'snn':['snn','mpa'],'lfads':['lfads','nomad']}[job['method']]
        frozen_cache=None
        for seconds in (30,60):
            for variant in variants:
                path=root/'predictions/external'/job['id']/f'{sid}_{variant}_{seconds}.npz'
                meta=dict(job_id=job['id'],scope=job['scope'],budget=job['budget'],version=job['version'],
                    session=sid,date=rows[sid]['date'],animal='indy',seed=job['seed'],method=variant,
                    context_seconds=seconds,query_identity=identity(query.tolist()),
                    time_contract=contract.__dict__,model_lock_sha256=digest(lock),units='mm/s')
                if path.exists() and path.with_suffix('.json').exists():
                    validate_prediction(path,meta); files.append(str(path)); continue
                started=time.perf_counter()
                latency=[]
                reused=variant in ('gru','snn','lfads') and frozen_cache is not None
                if reused:
                    pred,latency=frozen_cache
                elif job['method']=='lfads':
                    directory=task/'target_adaptation'/f'{sid}_{seconds}'
                    args=['predict','--directory',models[seconds] if variant=='nomad' else task/'lfads',
                        '--arrays',query_path,'--output',directory/f'{variant}_predicted.json','--seed',job['seed']]
                    if variant=='nomad':
                        args.append('--aligned')
                    nomad_subprocess(root,args,directory/f'{variant}_predict.log')
                    pred=np.load(directory/f'{variant}_predicted.npy')*ys.numpy()+ym.numpy()
                    latency=[json.loads((directory/f'{variant}_predicted.json').read_text())['batch1_inference_s']]
                else:
                    values=[]
                    def forward(x):
                        if variant=='gru':
                            return base.velocity_decoder(base.encoder((x-nm)/ns)[:,-1])
                        if variant=='aer':
                            return model.predict(x,parameters[seconds])
                        selected=base if variant=='snn' else models[seconds]
                        return selected(x.transpose(1,2))[:,:,-1]
                    with torch.no_grad():
                        one=bank.batch(slice(0,1))
                        for repeat in range(12):
                            tick=time.perf_counter();forward(one)
                            if repeat>=2:
                                latency.append(time.perf_counter()-tick)
                        for start in range(0,len(query),384):
                            x=bank.batch(slice(start,start+384))
                            y=forward(x)
                            values.append((y*ys+ym).numpy())
                    pred=np.concatenate(values)
                if variant in ('gru','snn','lfads'):
                    frozen_cache=(pred,latency)
                save_predictions(path,pred,query,contract.neural_support(query),contract=meta)
                write_json(path.with_suffix('.cost.json'),dict(adaptation=costs[seconds] if variant in ('aer','mpa','nomad') else None,
                    adaptation_checkpoints=adaptation_files[seconds] if variant in ('aer','mpa','nomad') else {},
                    shared_model_parameters=sum(p.numel() for p in (model if job['method']=='aer' else base).parameters()) if job['method']!='lfads' else json.loads((task/'lfads_result.json').read_text())['shared_parameters'],
                    target_trainable_parameters=0 if variant not in ('mpa','nomad') else costs[seconds]['target_trainable_parameters'],
                    generated_code_dimensions=11 if variant=='aer' else 0,
                    target_parameter_storage_bytes=sum(Path(p).stat().st_size for p in adaptation_files[seconds]) if variant in ('aer','mpa','nomad') else 0,
                    context_seconds=seconds if variant in ('aer','mpa','nomad') else 0,
                    batch1_inference_s=float(np.mean(latency)),batch1_resident_input=True,
                    batch1_includes_io_or_transfer=False,batch1_warmup=2,batch1_repeats=10,
                    identical_frozen_prediction_reused=reused,
                    process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    gpu_peak_memory_bytes=0,query_seconds=time.perf_counter()-started,query_count=len(query),device='cpu',threads=2))
                files.append(str(path))
        if job['method']=='aer':
            model.clear_context_cache()
    write_json(marker,dict(status='completed',files=files,job=job))
