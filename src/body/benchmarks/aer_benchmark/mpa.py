"""MPA adapter using author operators and neural-only bounded episodes."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import time

import torch
from src.body.data.reaching_aer_benchmark.contracts import NeuralContext

VENDOR = Path(__file__).resolve().parents[4]/'third_party/mpa_aer_20261012'


def author_modules():
    # Add only this pinned root. Do not call author training/evaluation entrypoints.
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    from snn_baseline.model import SNN3
    from snn_kl_cost.model import LoRASNN3, collect_membrane_potentials
    from snn_kl_cost.kl_loss import kl_cost
    return SNN3, LoRASNN3, collect_membrane_potentials, kl_cost


def make_snn(stride_ms: int, device='cpu'):
    SNN3, *_ = author_modules()
    # Preserve beta's physical decay time when moving from 4ms to 20ms.
    return SNN3(input_size=96, hidden_size=64, tau=.96**(stride_ms/4),
                dropout_p=.2, device=str(device)).to(device)


def finite_windows(context: NeuralContext, history_bins: int, *, block_start: float,
                   block_stop: float) -> torch.Tensor:
    if type(context) is not NeuralContext:
        raise TypeError('Target labels cannot enter MPA')
    windows = []
    for x, interval, endpoints in zip(context.chunks, context.intervals_s, context.endpoint_times_s):
        # Whole independent chunks assigned to disjoint adaptation/validation blocks.
        if interval[0] >= block_start-1e-9 and interval[1] <= block_stop+1e-9:
            if len(x) >= history_bins:
                windows.append(x.unfold(0, history_bins, 1)[::history_bins].contiguous())
    if not windows:
        raise ValueError('No fully supported windows within the designated budget block')
    return torch.cat(windows)


def adapt(pretrained, source: NeuralContext, target: NeuralContext, *, history_bins: int,
          updates: int = 100, batch_size: int = 32, seed: int = 0) -> tuple[torch.nn.Module, dict]:
    """No target y, evaluator callback, whole-session statistics, or test-time updates."""
    if type(source) is not NeuralContext or type(target) is not NeuralContext:
        raise TypeError('Only neural context is permitted')
    _, LoRASNN3, capture, kl_cost = author_modules()
    start, end = float(target.intervals_s[0, 0]), float(target.intervals_s[-1, 1])
    # Cut at a real chunk boundary so no history can bridge train/validation.
    candidates = target.intervals_s[:-1, 1]
    split = float(candidates[abs(candidates-(start+.8*(end-start))).argmin()])
    tx = finite_windows(target, history_bins, block_start=start, block_stop=split)
    vx = finite_windows(target, history_bins, block_start=split, block_stop=end)
    sx = finite_windows(source, history_bins, block_start=float(source.intervals_s[0, 0]),
                        block_stop=float(source.intervals_s[-1, 1]))
    pretrained.eval()
    model = LoRASNN3(copy.deepcopy(pretrained), rank=8)
    device = next(pretrained.parameters()).device
    generator = torch.Generator(device='cpu').manual_seed(seed)
    optimizer = torch.optim.Adam(model.lora_parameters(), lr=.0005)
    best, state, history = float('inf'), None, []
    started = time.perf_counter()
    def sample(x):
        return x[torch.randint(len(x), (batch_size,), generator=generator)].to(device)
    for step in range(updates):
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            sm = capture(pretrained, sample(sx))['mem1']
        tm = model.forward_with_membrane(sample(tx))['mem1']
        loss = kl_cost(sm, tm)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite MPA KL')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 1.)
        optimizer.step()
        if (step+1) % 10 == 0 or step+1 == updates:
            with torch.no_grad():
                # Equal batch sizes are required by author's covariance denominator.
                sm = capture(pretrained, sample(sx))['mem1']
                vm = model.forward_with_membrane(sample(vx))['mem1']
                score = float(kl_cost(sm, vm))
            history.append(dict(step=step+1, validation_neural_kl=score))
            if score < best:
                best, state = score, copy.deepcopy(model.state_dict())
    if state is None:
        raise FloatingPointError('No finite neural-only MPA checkpoint')
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    return model, dict(context_seconds=target.duration_seconds, target_updates=updates,
        fit_interval_s=[start, split], validation_interval_s=[split, end],
        target_trainable_parameters=sum(p.numel() for p in model.lora_parameters()),
        seconds=time.perf_counter()-started, history=history,
        inference_reset='author_forward_reinitializes_all_membrane_states',
        labels_used=False, adaptation='first_layer_rank8_full_covariance_KL')


def synthetic_native_check() -> dict:
    """Operator compatibility only; not a claim to reproduce paper performance."""
    _, LoRASNN3, _, kl = author_modules()
    torch.manual_seed(0)
    base = make_snn(4).eval()
    x = torch.randint(0, 2, (2, 96, 50)).float()
    wrapped = LoRASNN3(copy.deepcopy(base), rank=8).eval()
    with torch.no_grad():
        y = base(x)
        z = wrapped(x)
        gap = float((y-z).abs().max())
        again = float((wrapped(x)-z).abs().max())
    if gap > 1e-6 or again > 1e-6:
        raise AssertionError('Author zero-LoRA/state-reset behavior failed')
    a = torch.randn(256, 64)
    value = float(kl(a, a))
    if abs(value) > 1e-5:
        raise AssertionError('Author self-KL failed')
    return dict(status='synthetic_operator_check_passed', seed=0, zero_lora_max_abs=gap,
                repeated_call_max_abs=again, self_kl=value, paper_reproduction=False,
                native_beta=.96, unified20_beta=.96**5, native_window_ms=200)
