"""Post-lock, explicitly supervised transfer diagnostics; never main selection."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from src.body.data.reaching_aer_benchmark.contracts import (
    AccessLedger, TimeContract, digest, identity, verify_seal, write_json)
from src.body.data.reaching_aer_benchmark.io import NeuralReader, behavior_at
from src.body.data.reaching_aer_benchmark.episodes import WindowBank
from src.body.models.reaching_aer_benchmark import BenchmarkAER
from src.body.evaluation.reaching_aer_benchmark.metrics import save_predictions, validate_prediction
from .workflow import make_base
from .runtime import seed_all, atomic_checkpoint


class Repair(nn.Module):
    def __init__(self, aer, parameters, path):
        super().__init__()
        self.aer = aer.eval().requires_grad_(False)
        self.parameters_fixed = parameters
        self.left = nn.Parameter(torch.zeros(96, 8), requires_grad=path in ('input','both'))
        self.right = nn.Parameter(torch.randn(8, 96)*.01, requires_grad=path in ('input','both'))
        self.readout = copy.deepcopy(aer.base.velocity_decoder)
        self.readout.requires_grad_(path in ('readout','both'))

    def forward(self, x):
        # A fixed source scale gives the added low-rank input map physical meaning.
        scale = self.aer.calibration.source_std
        x = x + ((x/scale) @ self.right.T @ self.left.T)*scale
        z = self.aer.encode(x, self.parameters_fixed)[:, -1]
        return self.readout(z)

    def repair_state(self):
        return dict(left=self.left.detach().cpu(), right=self.right.detach().cpu(),
                    readout=self.readout.state_dict())


def diagnostic_blocks(reader, budget):
    """The validation budget is inside, not additional to, the labeled interval."""
    start, cut, stop = reader.start, reader.start+.8*budget, reader.start+budget
    return (reader.contract.query_endpoints(start, cut, 0, 20),
            reader.contract.query_endpoints(cut, stop, 0, 20)), ((start, cut), (cut, stop))


def run_job(root: Path, job: dict):
    lock = root/'locks/CORE_FINAL_MODEL_LOCK.json'
    certificate = verify_seal(lock, 'final_model')
    if not certificate.get('both_cross_directions_locked'):
        raise PermissionError('Both directions must be locked before any target supervision')
    verify_seal(root/'locks/DIAGNOSTIC_TRAINING_LOCK.json', 'training')
    if not job['scope'].startswith('B/') or not job['scope'].endswith('/natural'):
        raise ValueError('Only registered natural-source diagnostics')
    torch.set_num_threads(2)
    task = root/'runs/core'/job['id']
    stats = json.loads((task/'normalization.json').read_text())
    rows = {r['session']:r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    base = make_base()
    base.load_state_dict(torch.load(task/'base/best.pt', weights_only=False)['model'])
    aer = BenchmarkAER(base, stats)
    aer.load_state_dict(torch.load(task/'aer/best.pt', weights_only=False)['model'])
    aer.eval().requires_grad_(False)
    ledger = AccessLedger(root/'runs/diagnostic_access'/f'{job["id"]}.jsonl',
        {**{s:'train' for s in job['train']}, **{s:'post_lock_supervised_diagnostic' for s in job['test']}},
        'few_shot_supervised/'+job['scope'], lock)
    reference = NeuralReader(Path(rows[job['train'][0]]['path']), TimeContract(), ledger).context(32)
    ym, ys = [torch.tensor(stats[k]) for k in ('velocity_mean','velocity_std')]
    files = []
    for sid in job['test']:
        reader = NeuralReader(Path(rows[sid]['path']), TimeContract(), ledger)
        with torch.no_grad():
            p = aer.infer(reference, reader.context(60))
        # Freeze generated tensors too; supervised repairs cannot train the AER head.
        query = reader.contract.query_endpoints(reader.start, reader.stop, 60, 20)
        query_bank = WindowBank(reader, query, allowed=(reader.start+60, reader.stop),
                                purpose='frozen_diagnostic_query')
        for budget in (5, 30, 60):
            endpoints, intervals = diagnostic_blocks(reader, budget)
            x = [torch.from_numpy(reader.windows(t, allowed=interval, purpose='post_lock_supervised_fit'))
                 for t, interval in zip(endpoints, intervals)]
            labels = [behavior_at(reader.path, t, reader.contract, ledger, allowed=interval,
                                  purpose='post_lock_supervised_fit')[0]
                      for t, interval in zip(endpoints, intervals)]
            y = [(torch.tensor(v, dtype=torch.float32)-ym)/ys for v in labels]
            for path in ('readout', 'input', 'both'):
                out = root/'predictions/diagnostics'/job['id']/f'{sid}_{budget}_{path}.npz'
                meta = dict(job_id=job['id'], scope=job['scope'], session=sid, date=rows[sid]['date'],
                    animal=rows[sid]['animal'], seed=job['seed'], method=path, label_seconds=budget,
                    context_seconds=60, category='few_shot_supervised', units='mm/s',
                    query_identity=identity(query.tolist()), model_lock_sha256=digest(lock),
                    diagnostic_lock_sha256=digest(root/'locks/DIAGNOSTIC_TRAINING_LOCK.json'))
                if out.exists() and out.with_suffix('.json').exists():
                    validate_prediction(out, meta); files.append(str(out)); continue
                seed_all(job['seed'])
                model = Repair(aer, p, path)
                optimizer = torch.optim.Adam([v for v in model.parameters() if v.requires_grad], lr=.001)
                best, state, history = float('inf'), None, []
                started = time.perf_counter()
                for step in range(100):
                    ids = torch.randint(len(x[0]), (min(64, len(x[0])),))
                    optimizer.zero_grad(set_to_none=True)
                    loss = (model(x[0][ids])-y[0][ids]).square().mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Supervised diagnostic failed')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad], 1.)
                    optimizer.step()
                    if (step+1)%10==0:
                        with torch.no_grad():
                            score = torch.cat([model(b) for b in x[1].split(128)]).sub(y[1]).square().mean().item()
                        history.append(dict(step=step+1, validation_normalized_mse=score))
                        if score < best:
                            best, state = score, copy.deepcopy(model.repair_state())
                if state is None:
                    raise FloatingPointError('No valid diagnostic checkpoint')
                model.left.data.copy_(state['left']); model.right.data.copy_(state['right'])
                model.readout.load_state_dict(state['readout'])
                train_seconds = time.perf_counter()-started
                checkpoint = root/'runs/diagnostics'/job['id']/f'{sid}_{budget}_{path}.pt'
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                atomic_checkpoint(checkpoint, dict(state=state, contract=meta, history=history))
                pred = []
                with torch.no_grad():
                    for begin in range(0, len(query), 384):
                        pred.append((model(query_bank.batch(slice(begin, begin+384)))*ys+ym).numpy())
                save_predictions(out, np.concatenate(pred), query, reader.contract.neural_support(query), contract=meta)
                write_json(out.with_suffix('.cost.json'), dict(target_gradient_steps=100,
                    training_seconds=train_seconds, target_trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
                    labeled_budget_seconds=budget, label_fit_interval=intervals[0], label_validation_interval=intervals[1],
                    unique_label_endpoints=sum(map(len, endpoints)), neural_context_seconds=60,
                    checkpoint_sha256=digest(checkpoint)))
                files.append(str(out))
        aer.clear_context_cache()
    write_json(root/'runs/diagnostic_complete'/f'{job["id"]}.json', dict(status='completed', files=files))


def main():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    jobs = [j for j in json.loads((args.root/'manifests/core_jobs.json').read_text())
            if j['scope'].startswith('B/') and j['scope'].endswith('/natural')]
    with ProcessPoolExecutor(4, mp_context=mp.get_context('spawn')) as pool:
        list(pool.map(run_job, [args.root]*len(jobs), jobs))


if __name__=='__main__':
    main()
