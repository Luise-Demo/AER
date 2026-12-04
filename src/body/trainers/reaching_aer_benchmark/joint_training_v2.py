"""Joint-only technical correction: balance context duration within each animal."""
from __future__ import annotations

from dataclasses import asdict
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import (
    AccessLedger, NeuralContext, TimeContract, digest, identity, seal, verify_seal, write_json)
from src.body.data.reaching_aer_benchmark.io import NeuralReader, behavior_at
from src.body.models.reaching_aer_benchmark import (
    AnimalInputProjection, BenchmarkAER, BenchmarkE1, current_model, select_animal)
from src.body.evaluation.reaching_aer_benchmark.metrics import metrics, save_predictions
from .runtime import fit_current, seed_all


from .workflow import PermittedSession, normalizer, make_base


def training_context_seconds(step: int, animal_count: int) -> int:
    if step < 0 or animal_count < 1:
        raise ValueError("Nonnegative step and positive animal count required")
    local_update = step // animal_count
    return (30, 60)[local_update % 2]

def fit_scope(root: Path, job: dict, device_name: str = 'cpu') -> dict:
    """No test data is instantiated anywhere in this function."""
    verify_seal(root/'locks/CORE_TRAINING_LOCK.json', 'training')
    amendment = root/'locks/JOINT_CONTEXT_TRAINING_LOCK.json'
    verify_seal(amendment, 'training')
    effective = json.loads((root/'manifests/joint_context_training_identities.json').read_text())
    if job['id'] not in effective['jobs'] or effective['jobs'][job['id']]['registered_job'] != job:
        raise PermissionError('Joint context repair is restricted to its registered jobs')
    technical_identity = dict(technical_training_lock_sha256=digest(amendment),
        effective_training_identity=effective['jobs'][job['id']]['effective_training_identity'])
    torch.set_num_threads(2)
    device = torch.device(device_name)
    cfg = json.loads((root/'protocol/base.resolved.json').read_text())
    task = root/'runs/core'/job['id']
    task.mkdir(parents=True, exist_ok=True)
    roles = {s: 'train' for s in job['train']}
    roles.update({s: 'validation' for s in job['validation']})
    if set(job['train']) & set(job['validation']) or set(roles) & set(job['test']):
        raise PermissionError('Fold role collision')
    rows = {r['session']: r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    ledger = AccessLedger(task/'access.jsonl', roles, job['scope'])
    sessions = {sid: PermittedSession(rows[sid], ledger) for sid in roles}
    train, val = [sessions[s] for s in job['train']], [sessions[s] for s in job['validation']]
    if len({s.animal for s in train}) != 2 or not job['scope'].startswith('C/'):
        raise PermissionError('Only the two-animal joint training branch is amended')
    animal_count = 2
    base_train = train if job['base_mode']=='multi' else train[:1]
    stats = normalizer(base_train, balanced=job['base_mode']=='multi')
    write_json(task/'normalization.json', stats)
    tensors = {k: torch.tensor(v, device=device) for k, v in stats.items() if k.endswith(('mean', 'std'))}
    nm, ns, ym, ys = (tensors[k] for k in ('neural_mean', 'neural_std', 'velocity_mean', 'velocity_std'))
    counts = dict(base_updates=cfg['training']['base_updates']*job['update_multiplier'],
                  adapter_updates=cfg['training']['adapter_updates']*job['update_multiplier'])
    references = {a: next(s for s in train if s.animal==a).contexts[32].to(device)
                  for a in sorted({s.animal for s in train})}
    contexts = {(s.sid, seconds): s.contexts[seconds].to(device) for s in train+val for seconds in (30, 60)}
    def reference(s):
        # Cross-animal validation is source-only. Target inference chooses fixed source reference.
        return references.get(s.animal, next(iter(references.values())))
    batch_size = cfg['training']['batch_size']
    def choose(pool, step, tag):
        rng = np.random.default_rng(int(identity([job['seed'], step, tag])[:8], 16))
        animals = sorted({s.animal for s in pool})
        animal = animals[step % len(animals)]
        candidates = [s for s in pool if s.animal==animal]
        s = candidates[int(rng.integers(len(candidates)))]
        begin = int(rng.integers(max(1, len(s.y)-batch_size+1)))
        ix = np.arange(begin, min(begin+batch_size, len(s.y)))
        with (task/f'{tag}_sampling.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(step=step, session=s.sid,
                training_context_seconds=training_context_seconds(step, animal_count) if tag!='base' else None, first_index=int(ix[0]),
                last_index=int(ix[-1]), count=len(ix), endpoint_seconds=len(ix)*.02,
                raw_behavior_support_s=[float(s.support[ix[0], 0]), float(s.support[ix[-1], 1])]))+'\n')
        return s, ix
    def validation(model, kind='base'):
        scores = []
        for s in val:
            select_animal(model, s.animal)
            p = model.infer(reference(s), contexts[(s.sid, 60)]) if kind!='base' else None
            ids = np.arange(0, len(s.y), 5)  # fixed 100ms selection grid, no test access
            predictions = []
            for part in np.array_split(ids, max(1, int(np.ceil(len(ids)/384)))):
                x, _ = s.batch(part, device)
                y = model.velocity_decoder(model.encoder((x-nm)/ns)[:, -1]) if kind=='base' else model.predict(x, p)
                predictions.append((y*ys+ym).cpu().numpy())
            score = metrics(s.y[ids].numpy(), np.concatenate(predictions))['r2_mean']
            if score is not None:
                scores.append(score)
        return float(np.mean(scores)) if scores else float('nan')
    seed_all(job['seed'])
    base = make_base(job['animal_input']).to(device)
    base_contract = dict(job=job, stage='base', objective='current_only', normalization=stats,
                         permission_manifest_sha256=digest(root/'manifests/core_jobs.json'),
                         training_lock_sha256=digest(root/'locks/CORE_TRAINING_LOCK.json'), **technical_identity)
    def base_batch(model, step):
        s, ix = choose(base_train, step, 'base')
        select_animal(model, s.animal)
        x, y = s.batch(ix, device)
        return model.velocity_decoder(model.encoder((x-nm)/ns)[:, -1]), (y-ym)/ys, x.new_zeros(())
    optimizer = torch.optim.AdamW(base.parameters(), lr=.001, weight_decay=.0001)
    fit_current(base, optimizer, directory=task/'base', contract=base_contract, steps=counts['base_updates'],
                train_batch=base_batch, validation=validation, allow_cpu=True)
    result = dict(job=job, technical_identity=technical_identity, normalization=stats, checkpoints={'base': str(task/'base/best.pt')})
    for kind in job['adapters']:
        seed_all(job['seed'])
        model = (BenchmarkE1(copy.deepcopy(base), stats) if kind=='e1' else
                 BenchmarkAER(copy.deepcopy(base), stats, mode=kind)).to(device)
        def adaptation_batch(model, step):
            s, ix = choose(train, step, kind)
            select_animal(model, s.animal)
            x, y = s.batch(ix, device)
            p = model.infer(reference(s), contexts[(s.sid, training_context_seconds(step, animal_count))])
            pred = model.predict(x, p)
            # C.2 exact penalties where defined; E1 explicit magnitude regularizer.
            if kind=='e1':
                penalty = .0001*p.a_e.square().sum()
            else:
                source_p = model.infer(reference(s), reference(s))
                diagonal, mixing = model.channel_penalties(p)
                penalty = .0001*(model.parameter_penalty(source_p)+model.parameter_penalty(p)+diagonal+mixing)
            return pred, (y-ym)/ys, penalty
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001, weight_decay=.0001)
        contract = dict(job=job, stage=kind, objective='current_only',
                        base_checkpoint_sha256=digest(task/'base/best.pt'), normalization=stats,
                        training_lock_sha256=digest(root/'locks/CORE_TRAINING_LOCK.json'), **technical_identity)
        fit_current(model, opt, directory=task/kind, contract=contract, steps=counts['adapter_updates'],
            train_batch=adaptation_batch, validation=lambda m: validation(m, kind), allow_cpu=True)
        result['checkpoints'][kind] = str(task/kind/'best.pt')
        if kind=='aer':
            bank = []
            with torch.no_grad():
                for s in train:
                    select_animal(model, s.animal)
                    bank.append(model.infer(reference(s), contexts[(s.sid, 60)]).a_e.cpu())
            torch.save(dict(mean=torch.stack(bank).mean(0), donor=bank[0], donor_session=train[0].sid,
                            sessions=[s.sid for s in train], checkpoint_sha256=digest(task/kind/'best.pt')),
                       task/'aer/code_bank.pt')
        del model
    # Actual permitted labels and effective exposure are kept separate.
    result['cost'] = dict(permitted_training_sessions=len(train),
        permitted_label_endpoint_seconds=sum(len(s.y)*.02 for s in train),
        permitted_label_raw_support_union_seconds=sum(float(s.support[-1, 1]-s.support[0, 0]) for s in train),
        base_sampled_label_endpoint_exposure_seconds=counts['base_updates']*batch_size*.02,
        adapter_sampled_label_endpoint_exposure_seconds=counts['adapter_updates']*batch_size*.02,
        updates=counts, source_parameters=sum(p.numel() for p in base.parameters()))
    for stage in ['base', *job['adapters']]:
        path = task/f'{stage}_sampling.jsonl'
        samples = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        # Interrupted steps can be repeated; unique supports count once, exposure
        # includes every attempted optimization call and is explicitly labeled.
        unique, raw_seconds = 0, 0.
        for sid in sorted({r['session'] for r in samples}):
            mask = np.zeros(len(sessions[sid].y), dtype=bool)
            intervals = []
            for r in samples:
                if r['session']==sid:
                    mask[r['first_index']:r['last_index']+1] = True
                    intervals.append(r['raw_behavior_support_s'])
            unique += int(mask.sum())
            merged = []
            for a, b in sorted(intervals):
                if merged and a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            raw_seconds += sum(b-a for a, b in merged)
        result['cost'][stage] = dict(unique_label_endpoints=unique, unique_endpoint_seconds=unique*.02,
            unique_raw_label_support_seconds=raw_seconds, attempted_updates=len(samples),
            sampled_endpoint_exposure_seconds=sum(r['endpoint_seconds'] for r in samples))
    write_json(task/'scope_complete.json', result)
    return result
