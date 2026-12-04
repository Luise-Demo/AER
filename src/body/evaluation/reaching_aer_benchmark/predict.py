"""Frozen target inference, followed by independent locked behavior scoring."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import time
import resource

import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import (
    AccessLedger, TimeContract, digest, identity, verify_seal, write_json)
from src.body.data.reaching_aer_benchmark.io import NeuralReader, behavior_at
from src.body.models.reaching_context_adaptation import moments
from src.body.models.reaching_aer_benchmark import BenchmarkAER, BenchmarkE1, select_animal
from src.body.trainers.reaching_aer_benchmark.workflow import make_base
from .metrics import metrics, save_predictions, validate_prediction


def predict_job(root: Path, job: dict) -> dict:
    job_started=time.perf_counter()
    lock = root/'locks/CORE_FINAL_MODEL_LOCK.json'
    verify_seal(lock, 'final_model')
    torch.set_num_threads(2)
    task = root/'runs/core'/job['id']
    rows = {r['session']: r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    stats = json.loads((task/'normalization.json').read_text())
    ledger = AccessLedger(root/'runs/prediction_access'/f'{job["id"]}.jsonl',
        {**{s:'train' for s in job['train']}, **{s:'test' for s in job['test']}}, job['scope'], lock)
    base = make_base(job['animal_input'])
    base.load_state_dict(torch.load(task/'base/best.pt', map_location='cpu', weights_only=False)['model'])
    base.eval().requires_grad_(False)
    models = {}
    for kind in job['adapters']:
        import copy
        m = BenchmarkE1(copy.deepcopy(base), stats) if kind=='e1' else BenchmarkAER(copy.deepcopy(base), stats, mode=kind)
        m.load_state_dict(torch.load(task/kind/'best.pt', map_location='cpu', weights_only=False)['model'])
        models[kind] = m.eval().requires_grad_(False)
    references = {}
    for sid in job['train']:
        animal = rows[sid]['animal']
        if animal not in references:
            references[animal] = NeuralReader(Path(rows[sid]['path']), TimeContract(), ledger).context(32)
    bank = torch.load(task/'aer/code_bank.pt', map_location='cpu', weights_only=False) if 'aer' in models else None
    if bank and bank['checkpoint_sha256'] != digest(task/'aer/best.pt'):
        raise PermissionError('Code bank from a different checkpoint coordinate system')
    nm, ns, ym, ys = [torch.tensor(stats[k]) for k in ('neural_mean', 'neural_std', 'velocity_mean', 'velocity_std')]
    files = []
    with torch.no_grad():
        for sid in job['test']:
            reader = NeuralReader(Path(rows[sid]['path']), TimeContract(), ledger)
            query = reader.contract.query_endpoints(reader.start, reader.stop, 60, 20)
            support = reader.contract.neural_support(query)
            select_animal(base, rows[sid]['animal'])
            for m in models.values():
                select_animal(m, rows[sid]['animal'])
                if isinstance(m, BenchmarkAER):
                    m.clear_context_cache()
            reference = references.get(rows[sid]['animal'], next(iter(references.values())))
            # Target adaptation ends before query counts are materialized.
            states, adaptation_cost = {}, {}
            for seconds in (30, 60):
                context = reader.context(seconds)
                tick=time.perf_counter()
                states[(seconds, 'moments')] = moments(context)
                adaptation_cost[(seconds, 'moments')]=time.perf_counter()-tick
                for kind, model in models.items():
                    started = time.perf_counter()
                    p = model.infer(reference, context)
                    adaptation_cost[(seconds, kind)] = time.perf_counter()-started
                    states[(seconds, kind)] = p
                    if kind=='aer' and job['scope'].startswith('A/') and 'chronological' not in job['scope']:
                        states[(seconds, 'mean_code')] = model.intervene(p, code=bank['mean'])
                        states[(seconds, 'donor_code')] = model.intervene(p, code=bank['donor'])
                        states[(seconds, 'fixed_gate')] = model.intervene(p, gate=1.)
                        states[(seconds, 'fixed_code')] = model.intervene(p, code=bank['mean'])
                        states[(seconds, 'fixed_both')] = model.intervene(p, code=bank['mean'], gate=1.)
                        states[(seconds, 'no_moments')] = model.intervene(p, disable_moments=True)
            # Causal inference is allowed to read query neural observations; these
            # counts never enter adaptation or source/target normalization fitting.
            first = int(np.floor((query[0]-reader.start)/.004))-99
            last = int(np.rint((query[-1]-reader.start)/.004))
            ends = reader.start + np.arange(first, last+1)*.004
            neural = torch.from_numpy(reader.counts(ends, allowed=(reader.start+60, reader.stop), purpose='frozen_query_inference'))
            indices = np.rint((query-reader.start)/.004).astype(int)-first
            variants = ['frozen'] + (['moments'] if job['scope'].startswith(('A/', 'B/')) else []) + list(models)
            if 'aer' in models and job['scope'].startswith('A/') and 'chronological' not in job['scope']:
                variants += ['mean_code','donor_code','fixed_gate','fixed_code','fixed_both','no_moments']
            prediction_cache={}
            for seconds in (30, 60):
                for kind in variants:
                    meta = dict(job_id=job['id'], scope=job['scope'], session=sid, date=rows[sid]['date'],
                        animal=rows[sid]['animal'], seed=job['seed'], method=kind, context_seconds=seconds,
                        time_contract=as_time(reader.contract), model_lock_sha256=digest(lock),
                        query_identity=identity(query.tolist()), units='mm/s')
                    path = root/'predictions/core'/job['id']/f'{sid}_{kind}_{seconds}.npz'
                    if path.exists() and path.with_suffix('.json').exists():
                        validate_prediction(path, meta)
                        cost_path=path.with_suffix('.cost.json')
                        parameter_path=path.with_suffix('.adaptation.pt')
                        if not cost_path.exists() or not parameter_path.exists():
                            raise PermissionError('Incomplete saved prediction bundle; preserve and audit before recovery')
                        if json.loads(cost_path.read_text())['parameter_sha256']!=digest(parameter_path):
                            raise PermissionError('Saved target parameters changed')
                        files.append(str(path)); continue
                    outputs = []
                    def forward(x):
                        if kind=='frozen':
                            return base.velocity_decoder(base.encoder((x-nm)/ns)[:, -1])
                        if kind=='moments':
                            tm, ts = states[(seconds, kind)]
                            return base.velocity_decoder(base.encoder((x-tm)/ts)[:, -1])
                        selected = models[kind] if kind in models else models['aer']
                        return selected.predict(x, states[(seconds, kind)])
                    one = neural[indices[:1, None] + np.arange(-99, 1)[None]]
                    canonical=(0 if kind in ('frozen','static_no_context') else seconds,
                               'mean_code' if kind=='fixed_code' else kind)
                    reused=canonical in prediction_cache
                    if reused:
                        prediction,latency=prediction_cache[canonical]
                        inference_s=0.
                    else:
                        latency=[]
                        for repeat in range(12):
                            tick=time.perf_counter(); forward(one)
                            if repeat>=2:
                                latency.append(time.perf_counter()-tick)
                        started = time.perf_counter()
                        for begin in range(0, len(query), 384):
                            ix = indices[begin:begin+384, None] + np.arange(-99, 1)[None]
                            outputs.append((forward(neural[ix])*ys+ym).numpy())
                        inference_s = time.perf_counter()-started
                        prediction=np.concatenate(outputs)
                        prediction_cache[canonical]=(prediction,latency)
                    save_predictions(path, prediction, query, support, contract=meta)
                    parameter_path = path.with_suffix('.adaptation.pt')
                    if kind in ('frozen', 'moments'):
                        parameters = None if kind=='frozen' else states[(seconds, 'moments')]
                    else:
                        p = states[(seconds, kind)]
                        parameters = {k:v.detach().cpu() for k,v in vars(p).items() if torch.is_tensor(v)}
                        if hasattr(p, 'operators') and p.operators:
                            parameters['operators'] = {k:v.detach().cpu() for k,v in p.operators.items()}
                    torch.save(parameters, parameter_path)
                    write_json(path.with_suffix('.cost.json'), dict(device='cpu', threads=2,
                        target_gradient_steps=0, context_seconds=0 if kind in ('frozen','static_no_context') else seconds,
                        adaptation_inference_s=0. if kind=='frozen' else adaptation_cost.get((seconds, kind),adaptation_cost.get((seconds,'aer'))),
                        query_total_s=inference_s, queries=len(query), resident_input=True,
                        identical_prediction_reused=reused,reuse_identity=list(canonical),
                        batch1_inference_s=float(np.mean(latency)),batch1_warmup=2,batch1_repeats=10,
                        includes_io_or_transfer=False,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        target_trainable_parameters=0,generated_code_dimensions=11 if kind in ('aer','mean_code','donor_code','fixed_gate','fixed_code','fixed_both','no_moments') else 5 if kind=='e1' else 0,
                        base_parameters=sum(p.numel() for p in base.parameters()),
                        shared_adapter_parameters=(sum(p.numel() for p in models.get(kind,models.get('aer')).parameters())-sum(p.numel() for p in base.parameters())) if kind not in ('frozen','moments') else 0,
                        parameter_bytes=parameter_path.stat().st_size,parameter_sha256=digest(parameter_path), prediction_bytes=path.stat().st_size))
                    files.append(str(path))
            del neural
    write_json(root/'runs/prediction_complete'/f'{job["id"]}.json', dict(status='completed', files=files, job=job,
        elapsed_s=time.perf_counter()-job_started))
    return dict(job=job['id'], predictions=len(files))


def as_time(contract: TimeContract) -> dict:
    from dataclasses import asdict
    return asdict(contract)


def score_all(root: Path) -> None:
    from .scoring import score_group, completed_files
    lock = root/'locks/CORE_FINAL_MODEL_LOCK.json'
    verify_seal(lock, 'final_model')
    jobs = json.loads((root/'manifests/core_jobs.json').read_text())
    files=completed_files(root,[root/'runs/prediction_complete'/f'{j["id"]}.json' for j in jobs])
    score_group(root,'core',files,lock)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    if not args.score_only:
        jobs = json.loads((args.root/'manifests/core_jobs.json').read_text())
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(predict_job, args.root, job) for job in jobs]
            for future in as_completed(futures):
                print(json.dumps(future.result()), flush=True)
    score_all(args.root)


if __name__=='__main__':
    main()
