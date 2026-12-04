"""Bounded GPU pilot and resumable current-only optimization primitives."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Callable

import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import (
    NeuralContext, digest, identity, timestamp, verify_seal, write_json)
from src.body.models.reaching_aer_benchmark import BenchmarkAER, current_model


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gpu_snapshot() -> dict:
    command = ['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,utilization.gpu', '--format=csv,noheader,nounits']
    result = subprocess.run(command, capture_output=True, text=True)
    processes = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True)
    rows = []
    if result.returncode == 0 and processes.returncode == 0:
        occupied = {line.split(',')[0].strip() for line in processes.stdout.splitlines()}
        for line in result.stdout.splitlines():
            index, uuid, name, used, util = [x.strip() for x in line.split(',')]
            rows.append(dict(index=int(index), uuid=uuid, name=name, memory_used_mib=int(used),
                             utilization_percent=int(util), idle=int(used)<1024 and int(util)<=5 and uuid not in occupied))
    return dict(at_utc=timestamp(), gpus=rows, command=command, exitcode=result.returncode,
                stderr=result.stderr, compute_query_exitcode=processes.returncode,
                compute_processes=processes.stdout)


def atomic_checkpoint(path: Path, payload: dict) -> None:
    tmp = path.with_suffix('.pt.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def fit_current(model: torch.nn.Module, optimizer: torch.optim.Optimizer, *, directory: Path,
                contract: dict, steps: int, train_batch: Callable, validation: Callable,
                interval: int = 100, allow_synthetic_cpu: bool = False, allow_cpu: bool = False) -> dict:
    """Callbacks own permitted data. All behavior objectives are 2D current MSE.

    This primitive does not create or authorize fold roles or final model locks.
    Exact continuation stores optimizer/RNG and never trusts a completion marker alone.
    """
    directory.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    if not allow_synthetic_cpu and (not os.environ.get('TMUX') or
                                   (device.type != 'cuda' and not allow_cpu)):
        raise RuntimeError('Formal training requires tmux and an authorized device')
    if contract.get('objective') != 'current_only':
        raise PermissionError('Only current supervision is permitted')
    cid = identity(contract)
    last, best, done = directory/'last.pt', directory/'best.pt', directory/'complete.json'
    if done.exists():
        value = json.loads(done.read_text())
        if value['contract_id'] != cid or value['checkpoint_sha256'] != digest(best):
            raise PermissionError('Completed training identity or checkpoint changed')
        model.load_state_dict(torch.load(best, map_location=device, weights_only=False)['model'])
        return value
    step0, best_score, history, elapsed = 0, -float('inf'), [], 0.
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        if state['contract_id'] != cid:
            raise PermissionError('Resume training contract changed')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step0, best_score, history, elapsed = state['step'], state['best_score'], state['history'], state['elapsed_s']
        torch.set_rng_state(state['torch_rng'].cpu())
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    frozen = {k: v.detach().clone() for k, v in model.base.state_dict().items()} if hasattr(model, 'base') else {}
    start = time.perf_counter()
    for step in range(step0, steps):
        model.train()
        if hasattr(model, 'base'):
            model.base.eval()
            # cuDNN requires train=True to backprop into adapted GRU inputs/weights.
            model.base.encoder.gru.train()
        optimizer.zero_grad(set_to_none=True)
        prediction, current_label, penalty = train_batch(model, step)
        if prediction.shape != current_label.shape or prediction.ndim != 2 or prediction.shape[1] != 2:
            raise ValueError('Only paired [batch,2] current targets accepted')
        mse = torch.nn.functional.mse_loss(prediction, current_label)
        loss = mse + penalty
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        if frozen and any(p.grad is not None for p in model.base.parameters()):
            raise AssertionError('Frozen base received gradients')
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite gradients')
        optimizer.step()
        if (step+1) % interval == 0 or step+1 == steps:
            model.eval()
            with torch.no_grad():
                score = float(validation(model))
            if not np.isfinite(score):
                raise FloatingPointError('No finite permitted validation score')
            history.append(dict(step=step+1, validation_r2=score, current_mse=float(mse.detach())))
            print(json.dumps(dict(stage=contract.get('stage'), step=step+1,
                                  validation_r2=score, directory=str(directory))), flush=True)
            if score > best_score:
                best_score = score
                atomic_checkpoint(best, dict(model=model.state_dict(), contract=contract, contract_id=cid, step=step+1))
            for key, original in frozen.items():
                if not torch.equal(original, model.base.state_dict()[key]):
                    raise AssertionError('Frozen checkpoint modified')
            atomic_checkpoint(last, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                step=step+1, contract_id=cid, best_score=best_score, history=history,
                elapsed_s=elapsed+time.perf_counter()-start, torch_rng=torch.get_rng_state(),
                numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []))
    model.load_state_dict(torch.load(best, map_location=device, weights_only=False)['model'])
    record = dict(status='completed', contract_id=cid, contract=contract,
                  checkpoint_sha256=digest(best), updates=steps, history=history,
                  elapsed_s=elapsed+time.perf_counter()-start, at_utc=timestamp())
    write_json(done, record, exclusive=True)
    return record


def pilot(root: Path, device_name: str = 'cuda') -> None:
    verify_seal(root/'locks/PROTOCOL_LOCK.json', 'protocol')
    if not os.environ.get('TMUX'):
        raise RuntimeError('GPU pilot must run in tmux')
    snapshot = gpu_snapshot() if device_name == 'cuda' else dict(at_utc=timestamp(), gpus=[])
    with (root/'runs/gpu_checks.jsonl').open('a') as f:
        f.write(json.dumps(snapshot)+'\n')
    free = [r for r in snapshot['gpus'] if r['idle']]
    if device_name == 'cuda' and not free:
        write_json(root/'runs/pilot_status.json', dict(status='blocked_gpu_busy', at_utc=timestamp(),
                   next_check_after_seconds=1800, snapshot=snapshot))
        raise RuntimeError('No idle GPU; do not occupy another workload')
    if device_name == 'cuda':
        os.environ['CUDA_VISIBLE_DEVICES'] = free[0]['uuid']
    device = torch.device('cuda:0' if device_name == 'cuda' else 'cpu')
    seed_all(0)
    c = json.loads((root/'protocol/base.resolved.json').read_text())
    stats = dict(neural_mean=[0.]*96, neural_std=[1.]*96)
    model = BenchmarkAER(current_model(), stats).to(device)
    chunks = tuple(torch.rand(993, 96, device=device) for _ in range(15))
    context = NeuralContext(chunks, np.asarray([[i*4, (i+1)*4] for i in range(15)], float),
        tuple(i*4+np.arange(7, 1000)*.004 for i in range(15)), 60., 'synthetic_pilot')
    x = torch.rand(c['training']['batch_size'], 100, 96, device=device)
    y = torch.rand(len(x), 2, device=device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    sync = torch.cuda.synchronize if device.type == 'cuda' else lambda: None
    times = []
    for i in range(12):
        sync(); started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        model.base.encoder.gru.train()
        p = model.infer(context, context)
        loss = (model.predict(x, p)-y).square().mean()
        loss.backward(); optimizer.step()
        sync()
        if i >= 2:
            times.append(time.perf_counter()-started)
        print(json.dumps(dict(pilot_step=i, seconds=time.perf_counter()-started)), flush=True)
    record = dict(status='synthetic_pilot_completed', device=device_name, at_utc=timestamp(), gpu=free[0] if free else None,
        mean_adapter_step_s=float(np.mean(times)), peak_memory_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
        batch_size=len(x), context_seconds=60, includes_h2d=False, repeats=10, warmup=2,
        scientific_data_used=False, final_matrix_lock_ready=False,
        limitation='Adapter timing only; base/external fits, disk and batch1 latency need separate measurements.')
    write_json(root/'runs'/f'pilot_{device_name}_status.json', record)
