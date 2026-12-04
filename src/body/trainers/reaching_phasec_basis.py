"""Meta-train-only callable F basis with validation-only dimensionality selection."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.reaching_phasec import read_json, write_json, write_csv, stable_seed, digest
from src.body.models.reaching_context_adaptation import freeze, FunctionBasis, predict_flow
from src.body.trainers.reaching_phasec import Experiment, checkpoint, restore, physical_metrics


def c1_gate(exp: Experiment, selected_rank: int) -> dict:
    destination = exp.output / 'C1_success_gate.json'
    if destination.exists():
        return read_json(destination)
    rows = []
    for seed in exp.spec['seeds']:
        for name in ('OE', 'Target-stat', 'Frozen'):
            model = exp.oe(seed, selected_rank, use_o=name != 'Frozen', use_e=name == 'OE',
                           gates=name == 'OE')
            if name == 'OE':
                restore(exp.output / f'C1_OE_rank{selected_rank}/seed{seed}/best_checkpoint.pt', model, exp.device)
            _, result = exp.validation(model, exp.output / 'C1_gate', seed)
            rows.extend(dict(seed=seed, method=name, **r) for r in result)
    comparisons = []
    for sid in exp.access.sessions('meta_val'):
        means = {m: float(np.mean([r['mean_r2'] for r in rows if r['session_id'] == sid and
                                   r['method'] == m and r['horizon_steps'] == 0]))
                 for m in ('OE', 'Target-stat', 'Frozen')}
        comparisons.append(dict(session_id=sid, **means,
                                 oe_minus_target_stat=means['OE'] - means['Target-stat'],
                                 oe_minus_frozen=means['OE'] - means['Frozen']))
    diff = [r['oe_minus_target_stat'] for r in comparisons]
    frozen = [r['oe_minus_frozen'] for r in comparisons]
    passed = np.mean(diff) > 0 and np.mean(np.asarray(diff) > 0) > .5 and np.mean(frozen) > 0
    decision = dict(passed=bool(passed), decision_split='meta_val', meta_test_used=False,
                     oe_minus_target_stat=float(np.mean(diff)), oe_minus_frozen=float(np.mean(frozen)),
                     session_fraction_better_than_target_stat=float(np.mean(np.asarray(diff) > 0)),
                     later_stages_status='confirmatory_model_comparison' if passed else 'research_analysis_after_failed_C1_gate',
                     interpretation='learned state adaptation improves calibration on validation' if passed else
                     'learned state adaptation did not improve upon simple observation calibration',
                     sessions=comparisons)
    write_json(destination, decision)
    write_csv(exp.output / 'C1_context_OE_runs.csv', rows)
    write_csv(exp.output / 'C1_context_OE_summary.csv', comparisons)
    return decision


@torch.no_grad()
def arrays(exp: Experiment, oe: nn.Module, sid: str, purpose: str,
           directory: Path, *, final: bool = False) -> dict[str, dict[str, torch.Tensor]]:
    data = exp.data(sid, purpose, final)
    result = {}
    context_seed = stable_seed('canonical', sid)
    context = data.context(60, context_seed, 'random').to(exp.device)
    p = oe.infer(exp.reference, context)
    for split in ('train', 'validation', 'test'):
        path = directory / f'{split}.npz'
        if not path.exists():
            step = exp.spec['oracle_sample_step'] if split == 'train' else exp.spec['oracle_validation_sample_step']
            _, origins = exp.episode(data, 60, context_seed, 'random', split, step,
                                      directory / f'{split}_indices.npz')
            values = {k: [] for k in ('z', 'teacher', 'y')}
            for start in range(0, len(origins), exp.spec['evaluation_batch_size']):
                x, y = data.query(split, origins[start:start + exp.spec['evaluation_batch_size']], exp.device)
                z = oe.encode(x, p)
                values['z'].append(z[:, 99].cpu().numpy())
                values['teacher'].append(z[:, [115, 131, 163]].cpu().numpy())
                values['y'].append(y[:, [16, 32, 64]].cpu().numpy())
            np.savez_compressed(path, origins=origins, **{k: np.concatenate(v) for k, v in values.items()})
        with np.load(path, allow_pickle=False) as value:
            result[split] = {k: torch.as_tensor(value[k], device=exp.device) for k in ('z', 'teacher', 'y')}
    return result


def oracle_loss(flow: nn.Module, decoder: nn.Module, batch: dict) -> torch.Tensor:
    prediction = predict_flow(flow, batch['z'], [16, 32, 64])
    behavior = decoder(prediction)
    return F.mse_loss(behavior[:, 1:], batch['y'][:, 1:]) + .1 * F.mse_loss(behavior[:, :1], batch['y'][:, :1]) + .1 * F.mse_loss(prediction, batch['teacher'])


def fit_oracle(exp: Experiment, oe: nn.Module, sid: str, seed: int,
               data: dict, path: Path) -> nn.Module:
    flow = copy.deepcopy(oe.base.dynamics).requires_grad_(True)
    complete = path.parent / 'completed.json'
    if complete.exists():
        if digest(path) != read_json(complete)['checkpoint_sha256']:
            raise ValueError('Oracle checkpoint changed')
        restore(path, flow, exp.device)
        return freeze(flow)
    optimizer = torch.optim.AdamW(flow.parameters(), lr=exp.spec['learning_rate'], weight_decay=exp.spec['weight_decay'])
    best, stale, history, start_epoch = float('inf'), 0, [], 0
    last = path.parent / 'last_checkpoint.pt'
    if last.exists():
        saved = restore(last, flow, exp.device)
        optimizer.load_state_dict(saved['optimizer'])
        best, stale, history, start_epoch = saved['best'], saved['stale'], saved['history'], saved['epoch'] + 1
    for epoch in range(start_epoch, exp.spec['oracle_epochs']):
        rng = np.random.default_rng(stable_seed('oracle', seed, sid, epoch))
        indices = rng.permutation(len(data['train']['z']))
        losses = []
        for start in range(0, len(indices), exp.spec['query_batch_size']):
            ix = torch.as_tensor(indices[start:start + exp.spec['query_batch_size']], device=exp.device)
            batch = {k: v[ix] for k, v in data['train'].items()}
            optimizer.zero_grad(set_to_none=True)
            loss = oracle_loss(flow, oe.base.velocity_decoder, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Oracle {sid} diverged')
            loss.backward()
            nn.utils.clip_grad_norm_(flow.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            validation = float(oracle_loss(flow, oe.base.velocity_decoder, data['validation']))
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), validation_loss=validation))
        if validation < best - 1e-7:
            best, stale = validation, 0
            checkpoint(path, flow, session_id=sid, seed=seed, epoch=epoch, train_split='train',
                       selection_split='validation', analysis_only=True,
                       role=exp.access.roles[sid], validation_loss=validation)
        else:
            stale += 1
        checkpoint(last, flow, epoch=epoch, best=best, stale=stale, history=history,
                   optimizer=optimizer.state_dict())
        write_json(path.parent / 'history.json', history)
        if stale >= exp.spec['oracle_patience']:
            break
    restore(path, flow, exp.device)
    write_json(complete, dict(checkpoint_sha256=digest(path), best_validation_loss=best))
    print(f'F oracle complete {exp.protocol} {sid} seed={seed}', flush=True)
    return freeze(flow)


@torch.no_grad()
def fit_coefficients(basis: FunctionBasis, flow: nn.Module, base: nn.Module,
                     bank: torch.Tensor) -> torch.Tensor:
    target = (flow(bank) - base(bank) - basis(bank, bank.new_zeros(basis.rank))).reshape(-1)
    design = torch.stack([(bank @ w[:-1] + w[-1]).reshape(-1) for w in basis.basis], 1)
    gram = design.T.double() @ design.double() + torch.eye(basis.rank, device=bank.device, dtype=torch.double) * 1e-8
    return torch.linalg.solve(gram, design.T.double() @ target.double()).float()


def c2(exp: Experiment, rank_e: int, seed: int, oe_name: str | None = None) -> dict:
    label = oe_name or f'C1_OE_rank{rank_e}'
    root = exp.output / 'C2' / label / f'seed{seed}'
    selection_path = root / 'basis_selection.json'
    if selection_path.exists():
        return read_json(selection_path)
    oe = exp.oe(seed, rank_e, use_o=label != 'C1_E', use_e=label != 'C1_O', gates=label != 'C1_OE_no_gates')
    if label == 'C1_frozen':
        restore(exp.output / f'C1_OE_rank{rank_e}/seed{seed}/best_checkpoint.pt', oe, exp.device)
        oe.use_o = oe.use_e = False
    else:
        restore(exp.output / label / f'seed{seed}/best_checkpoint.pt', oe, exp.device)
    freeze(oe)
    flows = {}
    states, state_sessions, oracle_rows = [], [], []
    for sid in exp.access.sessions('meta_train'):
        exp.access.check(sid, 'basis')
        cache = root / 'oracle_cache' / sid
        data = arrays(exp, oe, sid, 'basis', cache)
        flow = fit_oracle(exp, oe, sid, seed, data, root / 'oracles' / sid / 'best_checkpoint.pt')
        flows[sid] = flow
        available = data['train']['z']
        count = min(exp.spec['function_bank_states_per_session'], len(available))
        ix = np.random.default_rng(stable_seed('state_bank', sid, seed)).choice(len(available), count, replace=False)
        states.append(available[ix])
        state_sessions.extend([sid] * count)
        oracle_rows.append(dict(session_id=sid, seed=seed, role='meta_train',
                                checkpoint=str(root / 'oracles' / sid / 'best_checkpoint.pt')))
    source = exp.audit['source_session']
    source_data = exp.data(source, 'basis')
    from src.body.data.reaching_phasec import query_origins
    candidates = query_origins(len(source_data.aligned['train'].spikes))
    ix = np.random.default_rng(stable_seed('source_bank', seed)).choice(candidates,
                        min(exp.spec['function_bank_source_states'], len(candidates)), replace=False)
    with torch.no_grad():
        for start in range(0, len(ix), exp.spec['evaluation_batch_size']):
            x, _ = source_data.query('train', ix[start:start + exp.spec['evaluation_batch_size']], exp.device)
            z = oe.base.encoder(oe.normalize_source(x[:, :100]))[:, -1]
            states.append(z)
            state_sessions.extend([source] * len(z))
        bank = torch.cat(states)
        base_values = oe.base.dynamics(bank)
        corrections = torch.stack([flow(bank) - base_values for flow in flows.values()])
        for sid in set(state_sessions):
            exp.access.check(sid, 'basis')
        np.savez_compressed(root / 'function_bank.npz', states=bank.cpu().numpy(),
                             state_session=np.asarray(state_sessions), oracle_sessions=np.asarray(list(flows)))
    bases, teacher_map, basis_info = {}, {}, {}
    for k in exp.spec['ranks_F']:
        basis, coefficients, info = FunctionBasis.fit(bank, corrections, k, exp.spec['basis_ridge'])
        bases[k] = basis
        teacher_map[k] = {sid: coefficients[i].cpu().tolist() for i, sid in enumerate(flows)}
        basis_info[k] = info
        checkpoint(root / f'basis_K{k}.pt', basis, rank=k, info=info,
                   basis_sessions=list(flows), state_sessions=sorted(set(state_sessions)),
                   construction='function_output_SVD_then_callable_affine_distillation', meta_test_used=False)
        write_json(root / f'teacher_coefficients_K{k}.json', teacher_map[k])
    recovery_rows = []
    for sid in exp.access.sessions('meta_val'):
        data = arrays(exp, oe, sid, 'selection', root / 'oracle_cache' / sid)
        oracle = fit_oracle(exp, oe, sid, seed, data, root / 'oracles' / sid / 'best_checkpoint.pt')
        oracle_rows.append(dict(session_id=sid, seed=seed, role='meta_val_selection_only',
                                checkpoint=str(root / 'oracles' / sid / 'best_checkpoint.pt')))
        with torch.no_grad():
            z, truth = data['test']['z'], data['test']['y']
            base_y = oe.base.velocity_decoder(predict_flow(oe.base.dynamics, z, [16, 32, 64]))
            oracle_y = oe.base.velocity_decoder(predict_flow(oracle, z, [16, 32, 64]))
            for k, basis in bases.items():
                a = fit_coefficients(basis, oracle, oe.base.dynamics, bank)
                predicted = oe.base.velocity_decoder(predict_flow(lambda z: oe.base.dynamics(z) + basis(z, a), z, [16, 32, 64]))
                rmse = (basis(bank, a) - (oracle(bank) - base_values)).square().mean().sqrt()
                for i, h in enumerate((16, 32, 64)):
                    y = truth[:, i].cpu().numpy()
                    source_r2 = physical_metrics(y, base_y[:, i].cpu().numpy(), exp.audit)['mean_r2']
                    oracle_r2 = physical_metrics(y, oracle_y[:, i].cpu().numpy(), exp.audit)['mean_r2']
                    actual = physical_metrics(y, predicted[:, i].cpu().numpy(), exp.audit)['mean_r2']
                    denominator = oracle_r2 - source_r2
                    recovery_rows.append(dict(session_id=sid, seed=seed, K=k, horizon_ms=h * 4,
                        source_r2=source_r2, oracle_r2=oracle_r2, reconstructed_r2=actual,
                        recovery=(actual - source_r2) / denominator if denominator > exp.spec['recovery_denominator_min'] else None,
                        recovery_denominator=denominator, function_rmse=float(rmse),
                        meta_val_only=True, **basis_info[k]))
    scores = {k: float(np.mean([r['reconstructed_r2'] for r in recovery_rows if r['K'] == k and r['horizon_ms'] in (128, 256)])) for k in bases}
    best = max(scores, key=scores.get)
    selected = 4 if scores[best] - scores[4] <= exp.spec['selection_tolerance_r2'] else best
    result = dict(selected_K=selected, seed=seed, rank_E=rank_e, oe_name=label,
                   decision_split='meta_val', scores=scores, meta_test_used=False,
                   basis_root=str(root), basis_sessions=list(flows), state_sessions=sorted(set(state_sessions)))
    write_csv(root / 'F_basis_reconstruction.csv', recovery_rows)
    write_csv(root / 'F_basis_oracle_models.csv', oracle_rows)
    write_json(selection_path, result)
    return result


def load_basis(root: Path, rank: int, device: torch.device) -> FunctionBasis:
    saved = load_checkpoint(root / f'basis_K{rank}.pt', map_location=device, weights_only=False)
    state = saved['model_state']
    return FunctionBasis(state['mean'], state['basis']).to(device)
