"""Synchronized, warmed server-GPU timing without claiming FLOPs are latency."""
from __future__ import annotations

import time
from typing import Callable
import numpy as np
import torch
from torch import nn


@torch.no_grad()
def timed_gpu_call(function: Callable, *, warmup: int = 5, repeats: int = 20) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError('Formal neural timing requires the allocated server GPU')
    if warmup < 1 or repeats < 5:
        raise ValueError('Use warmed, repeated measurements')
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    wall, cuda = [], []
    for _ in range(repeats):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        begin.record()
        result = function()
        end.record()
        torch.cuda.synchronize()
        wall.append(time.perf_counter() - started)
        cuda.append(begin.elapsed_time(end) / 1000.)
        if isinstance(result, torch.Tensor) and not torch.isfinite(result).all():
            raise FloatingPointError('Benchmark produced nonfinite output')
    return dict(warmup=warmup, repetitions=repeats,
        wall_seconds_median=float(np.median(wall)), wall_seconds_p95=float(np.quantile(wall, .95)),
        cuda_seconds_median=float(np.median(cuda)), cuda_seconds_p95=float(np.quantile(cuda, .95)),
        synchronized=True, timed_scope='already-resident tensors; excludes loading/transfers/metrics')


@torch.no_grad()
def current_benchmark(model: nn.Module, reference, target, raw: torch.Tensor,
                      decode: Callable, *, repeats: int = 20) -> dict:
    """decode(model, raw, parameters) must execute the actual current path."""
    if raw.device.type != 'cuda' or raw.ndim != 3 or raw.shape[1:] != (100, 96):
        raise ValueError('Require resident causal100-bin neural windows on CUDA')
    if len(raw) < 384:
        raise ValueError('The registered throughput batch requires384 windows')
    model.eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    context = timed_gpu_call(lambda: model.infer(reference, target), repeats=repeats)
    parameters = model.infer(reference, target)
    queries = {}
    for batch in (1, 384):
        value = timed_gpu_call(lambda: decode(model, raw[:batch], parameters), repeats=repeats)
        value['windows_per_batch'] = batch
        value['wall_seconds_per_window'] = value['wall_seconds_median'] / batch
        value['cuda_seconds_per_window'] = value['cuda_seconds_median'] / batch
        queries[str(batch)] = value
    if not all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()):
        raise AssertionError('A benchmark must not update model tensors')
    return dict(context=context, query=queries, context_seconds=target.duration_seconds,
        GPU_name=torch.cuda.get_device_name(raw.device), dtype=str(raw.dtype), model_unchanged=True)
