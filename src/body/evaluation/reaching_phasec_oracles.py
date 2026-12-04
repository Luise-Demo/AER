"""Supervised references fitted only after the frozen final predictions are saved."""
from __future__ import annotations
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import Ridge

from src.body.data.reaching_phasec import query_origins, read_json, write_json, write_csv, stable_seed, digest
from src.body.models.reaching_context_adaptation import freeze, predict_flow
from src.body.trainers.reaching_phasec import Experiment, load_base, checkpoint, restore, physical_metrics
from src.body.trainers.reaching_phasec_contextf import load_oe
from src.body.trainers.reaching_phasec_basis import arrays, fit_oracle, load_basis, fit_coefficients
from src.body.trainers.reaching import set_seed


def _normalizer(data, device):
    train = data.raw['train'].spikes.astype(np.float64)
    mean, std = train.mean(0), train.std(0)
    std = np.where(std < 1e-8, 1., std)
    return torch.as_tensor(mean, device=device, dtype=torch.float32), torch.as_tensor(std, device=device, dtype=torch.float32)


def _prediction(model, raw, mean, std, kind, *, teacher=False):
    x = (raw - mean) / std
    if kind.startswith('gru'):
        return model(x[:, :100])
    z = model.encoder(x if teacher else x[:, :100])
    state = z[:, 99]
    states = predict_flow(model.dynamics, state, [0, 16, 32, 64])
    prediction = model.velocity_decoder(states)
    return (prediction, z[:, [115, 131, 163]], states[:, 1:]) if teacher else prediction


def fit_supervised(exp: Experiment, data, seed: int, kind: str, directory: Path):
    model = load_base(exp.audit, exp.config, seed, kind, exp.device).requires_grad_(True)
    path = directory / 'best_checkpoint.pt'
    if (directory / 'completed.json').exists():
        if digest(path) != read_json(directory / 'completed.json')['checkpoint_sha256']:
            raise ValueError('Supervised reference checkpoint changed')
        restore(path, model, exp.device)
        return freeze(model)
    set_seed(stable_seed('supervised_reference', data.session, seed, kind))
    optimizer = torch.optim.AdamW(model.parameters(), lr=exp.spec['learning_rate'] * .1,
                                  weight_decay=exp.spec['weight_decay'])
    mean, std = _normalizer(data, exp.device)
    train_origins = query_origins(len(data.aligned['train'].spikes), step=exp.spec['oracle_sample_step'])
    val_origins = query_origins(len(data.aligned['validation'].spikes), step=exp.spec['oracle_validation_sample_step'])
    best, stale, history, start_epoch = float('inf'), 0, [], 0
    last = directory / 'last_checkpoint.pt'
    if last.exists():
        saved = restore(last, model, exp.device)
        optimizer.load_state_dict(saved['optimizer'])
        best, stale, history, start_epoch = saved['best'], saved['stale'], saved['history'], saved['epoch'] + 1
    for epoch in range(start_epoch, exp.spec['oracle_epochs']):
        model.train()
        order = np.random.default_rng(stable_seed(data.session, kind, seed, epoch)).permutation(train_origins)
        training_loss = []
        for start in range(0, len(order), exp.spec['query_batch_size']):
            x, y = data.query('train', order[start:start + exp.spec['query_batch_size']], exp.device)
            optimizer.zero_grad(set_to_none=True)
            if kind == 'm6':
                pred, target_z, predicted_z = _prediction(model, x, mean, std, kind, teacher=True)
                loss = F.mse_loss(pred, y[:, [0, 16, 32, 64]]) + .1 * F.mse_loss(predicted_z, target_z.detach())
            else:
                pred = _prediction(model, x, mean, std, kind)
                loss = F.mse_loss(pred, y if kind == 'gru_future' else y[:, :1])
            if not torch.isfinite(loss):
                raise FloatingPointError('Supervised reference loss diverged')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            training_loss.append(float(loss.detach()))
        losses, weights = [], []
        model.eval()
        with torch.no_grad():
            for start in range(0, len(val_origins), exp.spec['evaluation_batch_size']):
                ix = val_origins[start:start + exp.spec['evaluation_batch_size']]
                x, y = data.query('validation', ix, exp.device)
                prediction = _prediction(model, x, mean, std, kind)
                target = y[:, [0, 16, 32, 64]] if kind == 'm6' else y if kind == 'gru_future' else y[:, :1]
                losses.append(float(F.mse_loss(prediction, target)))
                weights.append(len(ix))
        score = float(np.average(losses, weights=weights))
        history.append(dict(epoch=epoch, train_loss=float(np.mean(training_loss)), validation_loss=score))
        if score < best - 1e-7:
            best, stale = score, 0
            checkpoint(path, model, epoch=epoch, kind=kind, seed=seed, session_id=data.session,
                       analysis_only=True, fit_split='train', selection_split='validation')
        else:
            stale += 1
        checkpoint(last, model, optimizer=optimizer.state_dict(), epoch=epoch, best=best, stale=stale, history=history)
        write_json(directory / 'history.json', history)
        if stale >= exp.spec['oracle_patience']:
            break
    restore(path, model, exp.device)
    write_json(directory / 'completed.json', dict(checkpoint_sha256=digest(path), best_validation_loss=best))
    return freeze(model)


@torch.no_grad()
def evaluate_supervised(exp: Experiment, data, model, kind):
    mean, std = _normalizer(data, exp.device)
    origins = query_origins(len(data.aligned['test'].spikes), step=exp.spec['evaluation_sample_step'])
    predictions, truths = [], []
    horizons = [0] if kind == 'gru_current' else [0, 16, 32, 64]
    for start in range(0, len(origins), exp.spec['evaluation_batch_size']):
        x, y = data.query('test', origins[start:start + exp.spec['evaluation_batch_size']], exp.device)
        pred = _prediction(model, x, mean, std, kind)
        if kind == 'gru_future':
            pred = pred[:, horizons]
        predictions.append(pred.cpu().numpy())
        truths.append(y[:, horizons].cpu().numpy())
    truth, pred = np.concatenate(truths), np.concatenate(predictions)
    return [dict(horizon_ms=h * 4, **physical_metrics(truth[:, i], pred[:, i], exp.audit))
            for i, h in enumerate(horizons)]


@torch.no_grad()
def decoder_reference(exp: Experiment, data, seed: int, directory: Path):
    model = load_base(exp.audit, exp.config, seed, 'm6', exp.device)
    mean, std = _normalizer(data, exp.device)
    values = {}
    for split in ('train', 'validation', 'test'):
        origins = query_origins(len(data.aligned[split].spikes),
                                step=exp.spec['oracle_sample_step'] if split != 'test' else 1)
        states, targets = [], []
        for start in range(0, len(origins), exp.spec['evaluation_batch_size']):
            x, y = data.query(split, origins[start:start + exp.spec['evaluation_batch_size']], exp.device)
            z = model.encoder(((x[:, :100] - mean) / std))[:, -1]
            states.append(predict_flow(model.dynamics, z, [0, 16, 32, 64]).cpu().numpy())
            targets.append(y[:, [0, 16, 32, 64]].cpu().numpy())
        values[split] = (np.concatenate(states), np.concatenate(targets))
    candidates, models = [], []
    for alpha in (1e-4, 1e-3, 1e-2, .1, 1., 10., 100.):
        reg = Ridge(alpha=alpha).fit(values['train'][0][:, 0], values['train'][1][:, 0])
        mse = np.mean((reg.predict(values['validation'][0][:, 0]) - values['validation'][1][:, 0]) ** 2)
        candidates.append(float(mse)); models.append(reg)
    best = models[int(np.argmin(candidates))]
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / 'decoder.npz', coefficient=best.coef_, intercept=best.intercept_, alpha=best.alpha)
    z, y = values['test']
    return [dict(horizon_ms=h * 4, **physical_metrics(y[:, i], best.predict(z[:, i]), exp.audit))
            for i, h in enumerate((0, 16, 32, 64))]


def supervised_references(exp: Experiment) -> None:
    if not (exp.output / 'MAIN_PREDICTIONS_COMPLETED.json').exists():
        raise RuntimeError('Save all fixed formal predictions before meta-test supervised oracle fitting')
    selection = read_json(exp.output / 'C3_selection.json')
    rows, coefficient_rows = [], []
    for seed in exp.spec['seeds']:
        oe = freeze(load_oe(exp, selection['selected_rank_E'], seed))
        basis_root = Path(selection['basis_roots'][str(seed)])
        basis = load_basis(basis_root, selection['selected_K'], exp.device)
        with np.load(basis_root / 'function_bank.npz', allow_pickle=False) as content:
            bank = torch.as_tensor(content['states'], device=exp.device)
        for sid in exp.access.sessions('meta_test'):
            directory = exp.output / 'posthoc_oracles' / f'seed{seed}' / sid
            results_path = directory / 'metrics.json'
            if results_path.exists():
                saved = read_json(results_path)
                rows.extend(saved['rows']); coefficient_rows.append(saved['coefficients'])
                continue
            data = exp.data(sid, 'posthoc_oracle', final=True)
            local = []
            for kind, name in [('m6', 'Full supervised M6 fine-tune'),
                                ('gru_current', 'Supervised GRU-current fine-tune'),
                                ('gru_future', 'Supervised GRU-future-MH fine-tune')]:
                model = fit_supervised(exp, data, seed, kind, directory / kind)
                metrics = evaluate_supervised(exp, data, model, kind)
                local.extend(dict(session_id=sid, seed=seed, method=name, analysis_only=True,
                                   target_labels_fit_split='train', target_labels_selection_split='validation', **r) for r in metrics)
            local.extend(dict(session_id=sid, seed=seed, method='Target-stat + supervised decoder recalibration',
                               analysis_only=True, **r) for r in decoder_reference(exp, data, seed, directory / 'decoder'))
            ar = arrays(exp, oe, sid, 'posthoc_oracle', directory / 'F_cache', final=True)
            oracle = fit_oracle(exp, oe, sid, seed, ar, directory / 'F_oracle/best_checkpoint.pt')
            with torch.no_grad():
                a = fit_coefficients(basis, oracle, oe.base.dynamics, bank)
            # Evaluate the canonical 60s representation on the full common query origins.
            context_seed = stable_seed('canonical', sid)
            context, origins = exp.episode(data, 60, context_seed, 'random', 'test', 1,
                                             directory / 'F_oracle/evaluation_indices.npz')
            oracle_oe = copy.deepcopy(oe)
            oracle_oe.base.dynamics = oracle
            truth, predicted, detail = exp.predict(data, 'test', origins, oracle_oe, context)
            _, identity, _ = exp.predict(data, 'test', origins, oracle_oe, context, identity=True)
            for i, h in enumerate(detail['horizons']):
                metric = physical_metrics(truth[:, i], predicted[:, i], exp.audit)
                im = physical_metrics(truth[:, i], identity[:, i], exp.audit)['mean_r2']
                local.append(dict(session_id=sid, seed=seed, method='Target F oracle (canonical 60s OE)',
                                  horizon_ms=h * 4, analysis_only=True, pure_f_gain=metric['mean_r2'] - im, **metric))
            coefficient = dict(session_id=sid, seed=seed, a_F_oracle=a.cpu().tolist(), analysis_only=True)
            write_json(results_path, dict(rows=local, coefficients=coefficient))
            rows.extend(local); coefficient_rows.append(coefficient)
            print(f'Posthoc supervised references complete {exp.protocol} seed={seed} {sid}', flush=True)
    write_csv(exp.output / 'supervised_oracle_references.csv', rows)
    write_json(exp.output / 'oracle_coefficients.json', coefficient_rows)
