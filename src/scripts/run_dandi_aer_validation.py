"""Pinned DANDI validation, reusing the current AER model and training primitive."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np
import torch

from src.body.data.dandi_reaching import NWBNeuralReader, NeuralQuery, SourceSession, nwb_behavior_at
from src.body.data.reaching_aer_benchmark.contracts import (
    AccessLedger, digest, identity, seal, timestamp, verify_seal, write_json,
)
from src.body.models.dandi_aer import MomentOnlyAdapter, batch_context_encoders
from src.body.models.reaching_aer_benchmark import BenchmarkAER, current_model
from src.body.evaluation.reaching_aer_benchmark.metrics import metrics, save_predictions, validate_prediction
from src.body.trainers.reaching_aer_benchmark.runtime import fit_current, seed_all

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT/'outputs/reaching/dandi_aer_validation_20261029'
REPORT = PROJECT/'reports/dandi_aer_validation_20261029'
METHODS = ['frozen', 'moments', 'fixed_gate', 'gate_only', 'aer']
SPLITS = {
    'C': {'train': ['20150629','20150630','20150701','20150703','20150706','20150707'],
          'validation': ['20150708','20150709'], 'test': ['20150710','20150713','20150714','20150715']},
    'M': {'train': ['20140203','20140217','20140218','20140303'],
          'validation': ['20140304'], 'test': ['20140306','20140307']},
    'T': {'train': ['20130819','20130821','20130823'],
          'validation': ['20130903'], 'test': ['20130905','20130909']},
    'J': {'train': [], 'validation': [], 'test': ['20160405','20160406','20160407']},
}


def code_files():
    return [PROJECT/p for p in (
        'src/scripts/run_dandi_aer_validation.py', 'src/body/data/dandi_reaching.py',
        'src/body/models/dandi_aer.py', 'src/body/models/reaching_aer_benchmark.py',
        'src/body/models/reaching_phasec2_aer_extended.py', 'src/body/models/reaching_phasec2_aer.py',
        'src/body/models/reaching_context_adaptation.py', 'src/body/models/reaching_decoders.py',
        'src/body/models/reaching_phasec1_encoder.py', 'src/body/data/reaching_phasec.py',
        'src/body/data/odoherty_reaching.py', 'src/body/data/reaching_aer_benchmark/io.py',
        'src/body/trainers/reaching_aer_benchmark/runtime.py',
        'src/body/data/reaching_aer_benchmark/contracts.py',
        'src/body/evaluation/reaching_aer_benchmark/metrics.py')]


def prepare(root):
    raw = PROJECT/'data/raw/dandi/000688'
    official = {a['path']: a for a in json.loads((raw/'download_metadata/asset_checksums.json').read_text())}
    manifest = []
    for animal, roles in SPLITS.items():
        for role, dates in roles.items():
            for date in dates:
                path = raw/f'sub-{animal}'/f'sub-{animal}_ses-CO-{date}_behavior+ecephys.nwb'
                ledger = AccessLedger(root/'metadata_access.jsonl', {path.stem: role}, 'metadata_only')
                reader = NWBNeuralReader(path, ledger)
                if reader.stop-reader.start < 601:
                    raise ValueError('Need source-tail/target support')
                expected = official[str(path.relative_to(raw))]
                if path.stat().st_size != expected['size']:
                    raise ValueError('Verified source changed size')
                with h5py.File(path, 'r') as f:
                    v = f['processing/behavior/Velocity/cursor_vel/data']
                    vunit = str(v.attrs['unit'])
                    unit_count = len(f['units/id'])
                manifest.append(dict(animal=animal, role=role, date=date, session=path.stem,
                    path=str(path), file_sha256=expected['digest']['dandi:sha2-256'],
                    start=reader.start, stop=reader.stop, duration=reader.stop-reader.start,
                    channel_labels=reader.channel_labels, occupied_channels=sum(bool(u) for u in reader.units),
                    m1_units=sum(map(len, reader.units)), all_region_units=unit_count,
                    velocity_unit=vunit, trials=len(reader.trial_starts)))
    mapping = {tuple(r['channel_labels']) for r in manifest}
    if len(mapping) != 1:
        raise ValueError('Physical-channel registry differs; explicit mapping is required')
    jobs = [dict(animal=a, mode=m, seed=s, id=f'{a}_{m}_seed{s}')
            for s in (0,1,2) for a in ('C','M','T') for m in ('multi','single')]
    config = dict(schema='dandi-aer-v1', started_unix=1793278424, dandiset='000688', version='0.250122.1735',
        seeds=[0,1,2], methods=METHODS, base_updates=2000, adapter_updates=1000, batch_size=192,
        validation_interval=100, lr=.001, weight_decay=.0001, regularization=.0001,
        training_seconds=300, tail_stop_seconds=600, context_seconds=60,
        training_context_seconds=[30,60], reference_seconds=32, region='M1',
        source_velocity_unit='cm/s', scoring_velocity_unit='mm/s', output_rate_ms=20,
        neural_history_bins=100, neural_stride_ms=4, neural_count_ms=28, behavior_lag_ms=50,
        j_no_training=True, plan_sha256=digest(REPORT/'EXPERIMENT_PLAN.md'),
        code_sha256={str(p.relative_to(PROJECT)): digest(p) for p in code_files()})
    write_json(root/'config.json', config, exclusive=True)
    write_json(root/'manifest.json', manifest, exclusive=True)
    write_json(root/'jobs.json', jobs, exclusive=True)
    seal(root/'protocol_lock.json', 'protocol', [root/'config.json',root/'manifest.json',root/'jobs.json'])
    print(json.dumps(dict(jobs=len(jobs), sessions=len(manifest), root=str(root))), flush=True)


def verify_config(root):
    verify_seal(root/'protocol_lock.json', 'protocol')
    c = json.loads((root/'config.json').read_text())
    for name, sha in c['code_sha256'].items():
        if digest(PROJECT/name) != sha:
            raise RuntimeError(f'Implementation changed after protocol lock: {name}')
    return c


def normalizer(sessions):
    means, seconds = [], []
    for s in sessions:
        x = s.stat_counts.double()
        means.append(x.mean(0)); seconds.append(x.square().mean(0))
    mean, var = torch.stack(means).mean(0), torch.stack(seconds).mean(0)
    std = (var-mean.square()).clamp_min(0).sqrt()
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    y = torch.cat([s.y for s in sessions]).double()
    ym, ys = y.mean(0), y.std(0, unbiased=False)
    if torch.any(ys < 1e-8):
        raise ValueError('No source target variation')
    return dict(neural_mean=mean.float().tolist(), neural_std=std.float().tolist(),
                velocity_mean=ym.float().tolist(), velocity_std=ys.float().tolist(),
                train_sessions=[s.sid for s in sessions])


@torch.no_grad()
def predict(model, query, stats, p=None, ids=None, batch=384):
    model.eval()
    dev = query.counts.device
    nm, ns, ym, ys = [torch.tensor(stats[k], device=dev) for k in
                     ('neural_mean','neural_std','velocity_mean','velocity_std')]
    ids = np.arange(len(query.ends)) if ids is None else np.asarray(ids)
    outputs = []
    for start in range(0, len(ids), batch):
        x = query.batch(ids[start:start+batch])
        y = model.predict(x, p) if p is not None else model.velocity_decoder(model.encoder((x-nm)/ns)[:, -1])
        outputs.append((y*ys+ym).cpu().numpy())
    return np.concatenate(outputs)


def build_adapter(base, stats, kind):
    model = BenchmarkAER(copy.deepcopy(base), stats) if kind == 'aer' else MomentOnlyAdapter(copy.deepcopy(base), stats, kind)
    return batch_context_encoders(model)


@torch.no_grad()
def ridge_positive_control(reader, device, path):
    """GPU ridge on three disjoint source-only time blocks; never selects the main model."""
    blocks = []
    for begin, stop in ((60, 180), (180, 240), (240, 300)):
        ends, allowed = reader.query_endpoints(begin, stop)
        q = NeuralQuery(reader, ends, allowed, device)
        y, _ = nwb_behavior_at(reader, ends, allowed=allowed, purpose='source_ridge_control')
        x = torch.cat([q.batch(np.arange(i, min(i+384, len(ends)))).reshape(-1, 10, 10, 96).mean(2).flatten(1)
                       for i in range(0, len(ends), 384)]).double()
        blocks.append((x, torch.as_tensor(y, device=device).double()))
    x, y = blocks[0]
    xm, xs, ym = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6), y.mean(0)
    z = (x-xm)/xs
    candidates = []
    for alpha in (1., 10., 100.):
        w = torch.linalg.solve(z.T@z+alpha*torch.eye(z.shape[1], device=device, dtype=z.dtype), z.T@(y-ym))
        scores = [metrics(yy.cpu().numpy(), (((xx-xm)/xs)@w+ym).cpu().numpy()) for xx, yy in blocks]
        candidates.append(dict(alpha=alpha, scores=scores))
    selected = max(candidates, key=lambda c: c['scores'][1]['r2_mean'])
    write_json(path, dict(device=str(device), session=reader.session, blocks_seconds=[[60,180],[180,240],[240,300]],
                         features='ten chronological means of ten 4ms-stride bins, 96 channels',
                         selection='source 180-240s only; main experiment unchanged', candidates=candidates,
                         selected_alpha=selected['alpha'], selected_scores=selected['scores']))


def choose(pool, step, seed, tag, size=192):
    rng = np.random.default_rng(int(identity([seed, step, tag])[:8], 16))
    s = pool[int(rng.integers(len(pool)))]
    begin = int(rng.integers(max(1, len(s.y)-size+1)))
    ids = np.arange(begin, min(begin+size, len(s.y)))
    return s, ids


def run_job(root, animal, mode, seed, device_name, pilot=False):
    c = verify_config(root)
    if animal not in ('C','M','T'):
        raise PermissionError('J must never train')
    if not torch.cuda.is_available() or not device_name.startswith('cuda') or not os.environ.get('TMUX'):
        raise RuntimeError('CUDA and real tmux are required; no CPU fallback')
    torch.set_num_threads(2)
    dev = torch.device(device_name)
    torch.cuda.set_device(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    job_id = f'{animal}_{mode}_seed{seed}'
    task = root/('pilots' if pilot else 'runs')/job_id
    task.mkdir(parents=True, exist_ok=True)
    start = time.time()
    rows = json.loads((root/'manifest.json').read_text())
    source_rows = [r for r in rows if r['animal']==animal and r['role'] in ('train','validation')]
    roles = {r['session']: r['role'] for r in source_rows}
    ledger = AccessLedger(task/'source_access.jsonl', roles, job_id)
    sessions = {r['session']: SourceSession(NWBNeuralReader(Path(r['path']), ledger), dev) for r in source_rows}
    train = [sessions[r['session']] for r in source_rows if r['role']=='train']
    val = [sessions[r['session']] for r in source_rows if r['role']=='validation']
    base_train = train[:1] if mode=='single' else train
    stats = normalizer(base_train)
    if (task/'normalization.json').exists():
        if json.loads((task/'normalization.json').read_text()) != stats:
            raise RuntimeError('Resume normalization changed')
    else:
        write_json(task/'normalization.json', stats)
    reference = train[0].contexts[32]
    if not (task/'ridge_positive_control.json').exists():
        ridge_positive_control(train[0].reader, dev, task/'ridge_positive_control.json')
    nm, ns, ym, ys = [torch.tensor(stats[k], device=dev) for k in
                     ('neural_mean','neural_std','velocity_mean','velocity_std')]
    seed_all(seed)
    base = current_model().to(dev)
    common = dict(objective='current_only', source_animal=animal, base_mode=mode, seed=seed,
                  protocol_sha256=digest(root/'config.json'), normalization_sha256=digest(task/'normalization.json'),
                  device=str(dev), physical_cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  train=[s.sid for s in train], validation=[s.sid for s in val], pilot=pilot)

    def validation(model, kind='base'):
        scores=[]
        for s in val:
            p = model.infer(reference, s.contexts[60]) if kind!='base' else None
            ids = np.arange(0, len(s.y), 5)
            if pilot:
                ids=ids[:96]
            pred = predict(model, s, stats, p, ids)
            scores.append(metrics(s.y[ids].cpu().numpy(), pred)['r2_mean'])
        return float(np.mean(scores))

    def base_batch(model, step):
        s, ids = choose(base_train, step, seed, 'base', c['batch_size'])
        x = s.batch(ids)
        return model.velocity_decoder(model.encoder((x-nm)/ns)[:, -1]), (s.y[ids]-ym)/ys, x.new_zeros(())

    opt = torch.optim.AdamW(base.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
    base_info = fit_current(base, opt, directory=task/'base', contract=dict(common,stage='base'),
        steps=20 if pilot else c['base_updates'], train_batch=base_batch,
        validation=validation, interval=10 if pilot else c['validation_interval'])
    base_sha = digest(task/'base/best.pt')
    models={'frozen': base, 'moments': build_adapter(base, stats, 'moments').to(dev)}
    ckpts={'frozen': task/'base/best.pt', 'moments': task/'base/best.pt'}
    for kind in ('fixed_gate','gate_only','aer'):
        seed_all(seed)
        model = build_adapter(base, stats, kind).to(dev)

        def adaptation_batch(model, step):
            s, ids = choose(train, step, seed, kind, c['batch_size'])
            p = model.infer(reference, s.contexts[(30,60)[step%2]])
            source_p = model.infer(reference, reference)
            penalty = model.parameter_penalty(p)+model.parameter_penalty(source_p)
            if kind=='aer':
                diagonal, mixing = model.channel_penalties(p)
                penalty = penalty + diagonal + mixing
            return model.predict(s.batch(ids),p), (s.y[ids]-ym)/ys, c['regularization']*penalty

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=c['lr'], weight_decay=c['weight_decay'])
        fit_current(model, opt, directory=task/kind,
            contract=dict(common,stage=kind,base_checkpoint_sha256=base_sha),
            steps=20 if pilot else c['adapter_updates'], train_batch=adaptation_batch,
            validation=lambda m: validation(m,kind), interval=10 if pilot else c['validation_interval'])
        models[kind], ckpts[kind] = model, task/kind/'best.pt'
    if pilot:
        write_json(task/'pilot_complete.json',dict(elapsed_seconds=time.time()-start,device=str(dev),
            cuda_name=torch.cuda.get_device_name(dev),peak_memory_mib=torch.cuda.max_memory_allocated(dev)/2**20,
            base_elapsed_seconds=base_info['elapsed_s'],no_test_data_access=True))
        return

    lock = task/'final_model_lock.json'
    if lock.exists():
        verify_seal(lock,'final_model')
    else:
        seal(lock,'final_model',[*set(ckpts.values()),task/'normalization.json',root/'config.json'],
             source_animal=animal, seed=seed, base_mode=mode, target_gradient_steps=0)
    # Test readers/labels are created only after the source-selected models are sealed.
    targets = [r for r in rows if r['role']=='test' and r['animal'] in (animal,'J')]
    all_scores=[]
    for row in targets:
        group = 'cross_subject' if row['animal']=='J' else 'within_subject'
        led = AccessLedger(task/'target_access.jsonl',{row['session']:'test'},job_id,lock)
        reader = NWBNeuralReader(Path(row['path']),led)
        context=reader.context(60).to(dev)
        ends, allowed=reader.query_endpoints(60)
        query=NeuralQuery(reader,ends,allowed,dev)
        for name, model in models.items():
            out=task/'predictions'/group/row['session']/f'{name}.npz'
            contract=dict(source_animal=animal,target_animal=row['animal'],base_mode=mode,seed=seed,
                method=name,session=row['session'],date=row['date'],group=group,
                checkpoint_sha256=digest(ckpts[name]),model_lock_sha256=digest(lock),
                data_sha256=row['file_sha256'],query_identity=identity(ends.tolist()),
                context_seconds=0 if name=='frozen' else 60,target_gradient_steps=0,
                units='mm/s',time_contract_sha256=reader.contract.sha256)
            if out.exists():
                validate_prediction(out,contract)
                continue
            model.eval()
            with torch.no_grad():
                p=None if name=='frozen' else model.infer(reference,context)
                prediction=predict(model,query,stats,p)
                parameter_info=dict(alpha_o=0. if p is None else float(p.alpha_o),
                    encoder_code=[] if p is None or not hasattr(p,'a_e') else p.a_e.cpu().tolist())
            save_predictions(out,prediction,ends,reader.contract.neural_support(ends),contract=contract)
            write_json(out.with_suffix('.parameters.json'),parameter_info)
        # Independent label read happens after all five predictions for this session exist.
        y,support=nwb_behavior_at(reader,ends,allowed=(reader.start,reader.stop),purpose='score')
        move=reader.movement_mask(ends)
        truth_path=task/'truth'/f'{row["session"]}.npz'
        truth_path.parent.mkdir(exist_ok=True)
        np.savez_compressed(truth_path,truth=y,endpoints_s=ends,behavior_support_s=support,movement=move)
        for name in METHODS:
            out=task/'predictions'/group/row['session']/f'{name}.npz'
            contract=json.loads(out.with_suffix('.json').read_text())['contract']
            with np.load(out) as a:
                pred=a['prediction']
                score=metrics(y,pred)
                movement=metrics(y[move],pred[move]) if move.sum()>=2 else None
            parameters=json.loads(out.with_suffix('.parameters.json').read_text())
            all_scores.append(dict(contract,**score,movement_metrics=movement,**parameters,prediction_path=str(out)))
        del query,context
    write_json(task/'scores.json',all_scores)

    # Best/last frozen-base training fit and same-session tail quantify overfitting separately from day shift.
    diagnostics=[]
    best_state=copy.deepcopy(base.state_dict())
    for checkpoint in ('best','last'):
        base.load_state_dict(torch.load(task/f'base/{checkpoint}.pt',map_location=dev,weights_only=False)['model'])
        for subset,pool in [('source_fit',base_train),('source_validation',val)]:
            for s in pool:
                pred=predict(base,s,stats)
                diagnostics.append(dict(checkpoint=checkpoint,subset=subset,session=s.sid,
                                        **metrics(s.y.cpu().numpy(),pred)))
        for s in base_train:
            ends,allowed=s.reader.query_endpoints(300,600)
            q=NeuralQuery(s.reader,ends,allowed,dev)
            y,_=nwb_behavior_at(s.reader,ends,allowed=(s.reader.start+300,s.reader.start+600),purpose='source_tail_diagnostic')
            diagnostics.append(dict(checkpoint=checkpoint,subset='source_tail',session=s.sid,
                                    **metrics(y,predict(base,q,stats))))
            del q
    base.load_state_dict(best_state)
    write_json(task/'diagnostics.json',diagnostics)
    verify_seal(lock,'final_model')
    write_json(task/'job_complete.json',dict(status='completed',job_id=job_id,
        checkpoints={k:str(v) for k,v in ckpts.items()},score_rows=len(all_scores),
        scores_sha256=digest(task/'scores.json'),elapsed_seconds=time.time()-start,
        device=str(dev),physical_cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        cuda_name=torch.cuda.get_device_name(dev),peak_memory_mib=torch.cuda.max_memory_allocated(dev)/2**20,
        completed_at=timestamp()))
    print(json.dumps(dict(event='job_complete',job_id=job_id,elapsed_seconds=time.time()-start)),flush=True)


def queue(root,worker,device):
    jobs=json.loads((root/'jobs.json').read_text())[worker::2]
    failures=[]
    for job in jobs:
        task=root/'runs'/job['id']; task.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'-m','src.scripts.run_dandi_aer_validation','--root',str(root),'run',
                 '--animal',job['animal'],'--mode',job['mode'],'--seed',str(job['seed']),'--device',device]
        with (task/'process.log').open('a') as stream:
            p=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,cwd=PROJECT)
            write_json(root/f'worker_{worker}.json',dict(status='running',pid=p.pid,job=job,started_at=timestamp()))
            code=p.wait()
        if code:
            failures.append(dict(job=job,exitcode=code))
            write_json(task/'process_failure.json',dict(exitcode=code,at_utc=timestamp()))
        print(json.dumps(dict(event='process_exit',job=job,exitcode=code)),flush=True)
    write_json(root/f'worker_{worker}.json',dict(status='completed' if not failures else 'completed_with_failures',
                                               failures=failures,finished_at=timestamp()))
    if failures:
        raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare')
    for name in ('run','pilot'):
        p=sub.add_parser(name)
        p.add_argument('--animal',choices=['C','M','T'],default='C')
        p.add_argument('--mode',choices=['single','multi'],default='multi')
        p.add_argument('--seed',type=int,default=0)
        p.add_argument('--device',default='cuda:0')
    p=sub.add_parser('queue');p.add_argument('--worker',type=int,choices=[0,1],required=True);p.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if args.command=='prepare': prepare(args.root)
    elif args.command=='queue': queue(args.root,args.worker,args.device)
    else: run_job(args.root,args.animal,args.mode,args.seed,args.device,pilot=args.command=='pilot')


if __name__=='__main__':
    main()
