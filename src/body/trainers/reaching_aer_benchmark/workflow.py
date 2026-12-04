"""Actual A/B/C execution with fold-owned data, training, prediction and scoring."""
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


class PermittedSession:
    def __init__(self, row: dict, ledger: AccessLedger, *, seconds: int = 300):
        self.sid, self.animal = row['session'], row['animal']
        self.contract = TimeContract()
        self.reader = NeuralReader(Path(row['path']), self.contract, ledger)
        self.start, self.stop = self.reader.start, min(self.reader.start+seconds, self.reader.stop)
        ends = self.start + np.arange(7, int((self.stop-self.start)/.004))*.004
        self.counts = torch.from_numpy(self.reader.counts(ends, allowed=(self.start, self.stop), purpose='source_fit'))
        self.ends = self.contract.query_endpoints(self.start, self.stop, 60, 20)
        labels, support = behavior_at(Path(row['path']), self.ends, self.contract, ledger,
                                     allowed=(self.start, self.stop), purpose='source_fit_or_selection')
        self.y = torch.as_tensor(labels, dtype=torch.float32)
        self.support = support
        self.indices = torch.as_tensor(np.rint((self.ends-self.start)/.004).astype(int)-7)
        self.contexts = {s: self.reader.context(s) for s in (30, 32, 60)}

    def batch(self, ids: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ix = self.indices[ids, None] + torch.arange(-99, 1)[None]
        return self.counts[ix].to(device), self.y[ids].to(device)


def normalizer(sessions: list[PermittedSession], *, balanced: bool) -> dict:
    # Animal-balanced then session-equal moments for joint/specialist pretraining.
    groups = [[s for s in sessions if s.animal==a] for a in sorted({s.animal for s in sessions})]
    def pooled(attribute: str):
        means, seconds = [], []
        for group in groups:
            x = torch.cat([getattr(s, attribute) for s in group]).double()
            means.append(x.mean(0)); seconds.append((x*x).mean(0))
        m, second = torch.stack(means).mean(0), torch.stack(seconds).mean(0)
        sd = torch.sqrt((second-m*m).clamp_min(0))
        sd = torch.where(sd < 1e-8, torch.ones_like(sd), sd)
        return m.float().tolist(), sd.float().tolist()
    nm, ns = pooled('counts'); ym, ys = pooled('y')
    return dict(neural_mean=nm, neural_std=ns, velocity_mean=ym, velocity_std=ys,
                train_sessions=sorted(s.sid for s in sessions), balanced_by_animal=balanced)


def make_base(animal_input: bool = False):
    model = current_model()
    if animal_input:
        model.encoder.projection[0] = AnimalInputProjection()
    return model


def fit_scope(root: Path, job: dict, device_name: str = 'cpu') -> dict:
    """No test data is instantiated anywhere in this function."""
    verify_seal(root/'locks/CORE_TRAINING_LOCK.json', 'training')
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
            stream.write(json.dumps(dict(step=step, session=s.sid, first_index=int(ix[0]),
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
                         training_lock_sha256=digest(root/'locks/CORE_TRAINING_LOCK.json'))
    def base_batch(model, step):
        s, ix = choose(base_train, step, 'base')
        select_animal(model, s.animal)
        x, y = s.batch(ix, device)
        return model.velocity_decoder(model.encoder((x-nm)/ns)[:, -1]), (y-ym)/ys, x.new_zeros(())
    optimizer = torch.optim.AdamW(base.parameters(), lr=.001, weight_decay=.0001)
    fit_current(base, optimizer, directory=task/'base', contract=base_contract, steps=counts['base_updates'],
                train_batch=base_batch, validation=validation, allow_cpu=True)
    result = dict(job=job, normalization=stats, checkpoints={'base': str(task/'base/best.pt')})
    for kind in job['adapters']:
        seed_all(job['seed'])
        model = (BenchmarkE1(copy.deepcopy(base), stats) if kind=='e1' else
                 BenchmarkAER(copy.deepcopy(base), stats, mode=kind)).to(device)
        def adaptation_batch(model, step):
            s, ix = choose(train, step, kind)
            select_animal(model, s.animal)
            x, y = s.batch(ix, device)
            p = model.infer(reference(s), contexts[(s.sid, (30, 60)[step % 2])])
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
                        training_lock_sha256=digest(root/'locks/CORE_TRAINING_LOCK.json'))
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


def build_core_jobs(root: Path) -> list[dict]:
    """One job per scope+seed; linked reference jobs avoid repeated base fitting."""
    folds = json.loads((root/'manifests/five_folds.json').read_text())
    chrono = json.loads((root/'manifests/chronological.json').read_text())
    cross = json.loads((root/'manifests/cross_roles.json').read_text())
    jobs = []
    def add(scope, rows, mode, adapters, *, multiplier=1, animal_input=False, subset=None):
        train = sorted(r['session'] for r in rows if r['role']=='train') if subset is None else sorted(subset)
        val = sorted(r['session'] for r in rows if r['role']=='validation')
        test = sorted(r['session'] for r in rows if r['role']=='test')
        for seed in (0, 1, 2):
            job = dict(scope=scope, train=train, validation=val, test=test, seed=seed,
                       base_mode=mode, adapters=adapters, update_multiplier=multiplier, animal_input=animal_input)
            job['id'] = identity(job)[:20]
            jobs.append(job)
    for fold in [*range(5), 'chronological']:
        for animal in ('indy', 'loco'):
            rows = [r for r in (chrono if fold=='chronological' else folds)
                    if r['animal']==animal and (fold=='chronological' or r['fold']==fold)]
            add(f'A/{animal}/{fold}', rows, 'single', ['e1', 'aer', 'static_moments', 'static_no_context'])
            add(f'A_multisession/{animal}/{fold}', rows, 'multi', [])
    for direction in ('indy_to_loco', 'loco_to_indy'):
        rows = [r for r in cross if r['direction']==direction]
        add('B/'+direction+'/natural', rows, 'single', ['aer'])
        rng = np.random.default_rng(int(identity([20261012, direction])[:8], 16))
        chosen = set()
        for role, n in [('train', 6), ('validation', 2)]:
            ids = sorted(r['session'] for r in rows if r['role']==role)
            chosen.update(rng.choice(ids, n, replace=False).tolist())
        add('B/'+direction+'/matched', [r for r in rows if r['session'] in chosen or r['role']=='test'], 'single', ['aer'])
    for fold in range(5):
        selected = {}
        for animal in ('indy', 'loco'):
            rows = [r for r in folds if r['fold']==fold and r['animal']==animal]
            rng = np.random.default_rng(int(identity([20261012, fold, animal, 'joint'])[:8], 16))
            selected[animal] = sorted(rng.choice(sorted(r['session'] for r in rows if r['role']=='train'), 6, replace=False).tolist())
            add(f'C/{fold}/specialist_{animal}', rows, 'multi', ['aer'], subset=selected[animal])
        rows = [r for r in folds if r['fold']==fold]
        for budget, n, multiplier in [('fixed_total', 3, 1), ('fixed_per_animal', 6, 2)]:
            for kind in ('shared_joint', 'animal_input_joint'):
                add(f'C/{fold}/{budget}/{kind}', rows, 'multi', ['aer'], multiplier=multiplier,
                    animal_input=kind=='animal_input_joint', subset=selected['indy'][:n]+selected['loco'][:n])
    write_json(root/'manifests/core_jobs.json', jobs, exclusive=True)
    return jobs


def development_pilot(root: Path) -> None:
    """Real-data technical execution on one registered fold-0 training session."""
    import resource
    torch.set_num_threads(2)
    seed_all(0)
    folds = json.loads((root/'manifests/five_folds.json').read_text())
    sid = sorted(r['session'] for r in folds if r['animal']=='indy' and r['fold']==0 and r['role']=='train')[0]
    rows = {r['session']: r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    ledger = AccessLedger(root/'runs/development_pilot_access.jsonl', {sid:'train'}, 'A/indy/0/technical_pilot')
    started = time.perf_counter()
    session = PermittedSession(rows[sid], ledger)
    io_seconds = time.perf_counter()-started
    stats = normalizer([session], balanced=False)
    model = current_model()
    x, y = session.batch(np.arange(192), torch.device('cpu'))
    nm, ns, ym, ys = [torch.tensor(stats[k]) for k in ('neural_mean','neural_std','velocity_mean','velocity_std')]
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    timings = []
    for step in range(12):
        started = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        pred = model.velocity_decoder(model.encoder((x-nm)/ns)[:, -1])
        loss = ((pred-(y-ym)/ys)**2).mean()
        loss.backward(); opt.step()
        if step>=2:
            timings.append(time.perf_counter()-started)
    aer = BenchmarkAER(model, stats).eval()
    started = time.perf_counter()
    with torch.no_grad():
        p = aer.infer(session.contexts[32], session.contexts[60])
    context_seconds = time.perf_counter()-started
    latency = []
    with torch.no_grad():
        for i in range(12):
            started = time.perf_counter(); aer.predict(x[:1], p)
            if i>=2:
                latency.append(time.perf_counter()-started)
    write_json(root/'runs/development_cpu_pilot.json', dict(status='passed', session=sid, role='train',
        outer_test_behavior_read=False, source_io_seconds=io_seconds, batch_size=192, cpu_threads=2,
        mean_base_step_s=float(np.mean(timings)), context60_inference_s=context_seconds,
        batch1_inference_s=float(np.mean(latency)), includes_data_transfer=False,
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source_unique_label_endpoint_seconds=len(session.y)*.02,
        query_count=len(session.y), finite_loss=bool(torch.isfinite(loss)),
        training_checkpoint_reused=False))
