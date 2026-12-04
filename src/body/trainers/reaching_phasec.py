"""Staged Phase C training, immutable artifacts, and paired evaluation helpers."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

from pathlib import Path
from typing import Any, Sequence
import copy
from src.body.utils import artifact_json as json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.reaching_phasec import (
    NeuralContext, SessionAccess, SessionData, digest, read_json, write_json,
    write_csv, stable_seed, query_origins, save_episode,
)
from src.body.evaluation.evaluate_indy_phaseB import _load_current_gru, _load_future_gru
from src.body.evaluation.evaluate_m6_transition_attribution import _load_model
from src.body.evaluation.reaching_metrics import regression_metrics
from src.body.models.reaching_context_adaptation import (
    ContextOE, ContextF, ConstantContextF, ContextGRU, FunctionBasis, freeze, moments,
    predict_flow, flow_diagnostics, relative, trainable_count, match_gru_budget,
)
from src.body.trainers.reaching import set_seed


def load_base(audit: dict, config: dict, seed: int, kind: str,
              device: torch.device) -> nn.Module:
    name = {'m6': 'M6', 'm3': 'M3', 'gru_current': 'GRU-current',
            'gru_future': 'GRU-future-MH-dense-[0:4:384ms]'}[kind]
    record = next(r for r in audit['models'] if r['model'] == name and r['seed'] == seed)
    path = Path(record['checkpoint'])
    if digest(path) != record['checkpoint_sha256']:
        raise ValueError(f'Base checkpoint changed: {path}')
    if kind in ('m6', 'm3'):
        arm = 'm6_nonlinear_future' if kind == 'm6' else 'm3_no_dynamics'
        model, _ = _load_model(path, config, arm=arm, input_dim=96, device=device)
    else:
        loader = _load_current_gru if kind == 'gru_current' else _load_future_gru
        model = loader(path, config, 96, device)
    return freeze(model)


def checkpoint(path: Path, model: nn.Module, **metadata: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pt.tmp')
    torch.save({'model_state': model.state_dict(), **metadata}, temporary)
    temporary.replace(path)


def restore(path: Path, model: nn.Module, device: torch.device) -> dict:
    saved = load_checkpoint(path, map_location=device, weights_only=False)
    model.load_state_dict(saved['model_state'])
    return saved


def restore_rng(saved: dict, device: torch.device) -> None:
    # map_location also moves serialized RNG ByteTensors; generators require CPU states.
    torch.set_rng_state(saved['torch_rng'].cpu())
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])


def physical_metrics(y: np.ndarray, prediction: np.ndarray, audit: dict) -> dict:
    norm = audit['normalization']
    scale = np.asarray(norm['velocity_std'])
    mean = np.asarray(norm['velocity_mean'])
    result = regression_metrics(y * scale + mean, prediction * scale + mean)
    return {k: (int(v) if k == 'num_samples' else float(v) if np.isfinite(v) else None)
            if np.isscalar(v) else v for k, v in result.items()}


class Experiment:
    def __init__(self, config: dict, protocol: str, device: torch.device) -> None:
        self.config, self.spec, self.device = config, config['phaseC'], device
        self.root = Path(config['outputs']['phaseC_root']).resolve()
        self.output = self.root / protocol
        self.output.mkdir(parents=True, exist_ok=True)
        self.audit = read_json(self.root / 'provenance_audit.json')
        self.access = SessionAccess(self.root, protocol)
        self.protocol = protocol
        self.data_cache: dict[str, SessionData] = {}
        bank = np.load(self.root / 'phaseC_reference_context.npz', allow_pickle=False)
        self.reference = NeuralContext(tuple(torch.as_tensor(bank[k], device=device)
                                            for k in sorted(bank.files) if k.startswith('chunk_')),
                                       bank['intervals'], 32.)

    def data(self, session: str, purpose: str, final: bool = False) -> SessionData:
        self.access.check(session, purpose, final_locked=final)
        if session not in self.data_cache:
            # Bound CPU cache memory; keep current plus a few sessions.
            if len(self.data_cache) >= 3:
                self.data_cache.pop(next(iter(self.data_cache)))
            self.data_cache[session] = SessionData(self.config, session, self.audit)
        return self.data_cache[session]

    def oe(self, seed: int, rank: int, use_o: bool = True, use_e: bool = True,
           gates: bool = True) -> ContextOE:
        set_seed(stable_seed('OE_initialization', seed, rank, use_o, use_e, gates))
        return ContextOE(load_base(self.audit, self.config, seed, 'm6', self.device),
                         self.audit['normalization'], rank, self.spec['context_width'],
                         self.spec['hidden_width'], use_o=use_o, use_e=use_e,
                         gates=gates).to(self.device)

    def episode(self, data: SessionData, seconds: int, seed: int, style: str,
                split: str, step: int, path: Path, sample: int | None = None):
        context = data.context(seconds, seed, style).to(self.device)
        origins = query_origins(len(data.aligned[split].spikes),
                                context.intervals if split == 'train' else None, step=step)
        if sample is not None:
            rng = np.random.default_rng(seed)
            origins = np.sort(rng.choice(origins, min(sample, len(origins)), replace=False))
        save_episode(path, context, origins, split, data.session)
        return context, origins

    @torch.no_grad()
    def c0(self, seed: int, roles: Sequence[str], final: bool = False) -> None:
        """Reproduce native Phase B origins before any context-model fitting."""
        import csv
        set_seed(seed)
        old = Path(self.config['outputs']['phaseB_root'])
        prior_current = list(csv.DictReader((old / 'zero_shot_current_long.csv').open()))
        prior_future = list(csv.DictReader((old / 'zero_shot_future_long.csv').open()))
        prior_norm = list(csv.DictReader((old / 'target_norm_control.csv').open()))
        models = {k: load_base(self.audit, self.config, seed, k, self.device)
                  for k in ('m6', 'm3', 'gru_current', 'gru_future')}
        for role in roles:
            for sid in self.access.sessions(role):
                path = self.output / f'C0/seed{seed}/{sid}.json'
                if path.exists():
                    continue
                data = self.data(sid, 'final_evaluation' if final else 'development_baseline', final)
                rows = []
                for target_stat in (False, True):
                    stats = self.audit['normalization']
                    mean = np.asarray(stats['neural_mean'])
                    std = np.asarray(stats['neural_std'])
                    if target_stat:
                        raw = data.raw['train'].spikes.astype(np.float64)
                        mean, std = raw.mean(0), raw.std(0)
                        std = np.where(std < 1e-8, 1., std)
                    mean = torch.as_tensor(mean, device=self.device)
                    std = torch.as_tensor(std, device=self.device)
                    for key, model in models.items():
                        current_only = key != 'gru_future'
                        endpoints = [0] if current_only else [16, 32, 64, 96]
                        groups = [endpoints]
                        if key in ('m6', 'm3'):
                            groups.append([32, 64] if target_stat else [16, 32, 64, 96])
                        for horizons in groups:
                            maximum = max(horizons)
                            origins = query_origins(len(data.aligned['test'].spikes),
                                future=maximum, enforce_raw_boundary=False)
                            truth, values, identity = [], [], []
                            for start in range(0, len(origins), self.spec['evaluation_batch_size']):
                                x, y = data.query('test', origins[start:start + self.spec['evaluation_batch_size']],
                                                  self.device, future=maximum)
                                normalized = ((x[:, :100].double() - mean) / std).float()
                                if key.startswith('gru'):
                                    prediction = model(normalized)[:, horizons]
                                else:
                                    z = model.encoder(normalized)[:, -1]
                                    zi = z[:, None].expand(-1, len(horizons), -1)
                                    states = predict_flow(model.dynamics, z, horizons) if key == 'm6' else zi
                                    prediction = model.velocity_decoder(states)
                                    if key == 'm6':
                                        identity.append(model.velocity_decoder(zi).cpu().numpy())
                                truth.append(y[:, horizons].cpu().numpy())
                                values.append(prediction.cpu().numpy())
                            truth, values = np.concatenate(truth), np.concatenate(values)
                            name = {'m6': 'M6', 'm3': 'M3',
                                    'gru_current': 'GRU-current',
                                    'gru_future': 'GRU-future-MH-dense-[0:4:384ms]'}[key]
                            for index, horizon in enumerate(horizons):
                                metric = physical_metrics(truth[:, index], values[:, index], self.audit)
                                row = dict(session_id=sid, seed=seed, model=name, horizon_steps=horizon,
                                           target_stat_full_train=target_stat, analysis_only=target_stat, **metric)
                                candidates = prior_current if horizon == 0 else prior_future
                                match_name = name
                                if horizon and key in ('m6', 'm3'):
                                    match_name = 'M6 learned-F' if key == 'm6' else 'M3 identity'
                                matches = [r for r in candidates if r['session_id'] == sid
                                    and int(r['seed']) == seed and r['model'] == match_name
                                    and (horizon == 0 or int(r['horizon_steps']) == horizon)]
                                if target_stat:
                                    matches = [r for r in prior_norm if r['session_id'] == sid
                                        and int(r['seed']) == seed and r['model'] ==
                                        ('M6' if key == 'm6' and horizon == 0 else match_name)
                                        and r['metric'] == ('current_mean_R2' if horizon == 0 else f'future_R2_{horizon * 4}')]
                                if matches:
                                    expected = float(matches[0]['target_stat_R2' if target_stat else 'mean_r2'])
                                    row['phaseB_reference_r2'] = expected
                                    row['absolute_r2_error'] = abs(metric['mean_r2'] - expected)
                                    if row['absolute_r2_error'] > self.spec['c0_r2_tolerance']:
                                        raise RuntimeError(f'C0 mismatch {row}')
                                elif not target_stat:
                                    raise RuntimeError(f'Missing Phase B comparator for {sid}/{seed}/{match_name}/{horizon}')
                                rows.append(row)
                                if key == 'm6':
                                    im = physical_metrics(truth[:, index], np.concatenate(identity)[:, index], self.audit)
                                    rows.append(dict(session_id=sid, seed=seed, model='M6-identity',
                                                     horizon_steps=horizon, target_stat_full_train=target_stat,
                                                     analysis_only=target_stat, **im))
                write_json(path, rows)
                print(f'C0 verified seed={seed} session={sid}', flush=True)

    @torch.no_grad()
    def predict(self, data: SessionData, split: str, origins: np.ndarray,
                model: nn.Module, context: NeuralContext,
                cf: ContextF | None = None, *, identity: bool = False,
                coefficients: tuple | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
        model.eval()
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        adaptation_start = time.perf_counter()
        p = model.infer(self.reference, context)
        details = dict(alpha_O=float(p.alpha_o), alpha_E=float(p.alpha_e),
                       a_E=p.a_e.cpu().tolist())
        cal = model.calibration
        details.update(context_population_count=float(p.mean.sum()),
                       input_mean_shift=float(((p.mean - cal.source_mean) / cal.source_std).abs().mean()),
                       input_log_scale_shift=float((p.std.log() - cal.source_std.log()).abs().mean()))
        horizons = [0] if isinstance(model, ContextGRU) and model.base.future_steps == 0 else [0, 16, 32, 64]
        flow = model.base.dynamics if isinstance(model, ContextOE) else None
        if cf is not None:
            if coefficients is not None:
                gate, a = coefficients
            else:
                gate, a, _ = self.infer_f(model, cf, context, p)
            flow = cf.flow(model.base.dynamics, gate, a)
            details.update(alpha_F=float(gate), a_F=a.cpu().tolist())
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        details['context_inference_seconds'] = time.perf_counter() - adaptation_start
        predictions, truth = [], []
        for start in range(0, len(origins), self.spec['evaluation_batch_size']):
            x, y = data.query(split, origins[start:start + self.spec['evaluation_batch_size']], self.device)
            if isinstance(model, ContextGRU):
                pred = model(x[:, :100], p)[:, horizons]
            else:
                z = model.encode(x[:, :100], p)[:, -1]
                states = z[:, None].expand(-1, len(horizons), -1) if identity else predict_flow(flow, z, horizons)
                pred = model.base.velocity_decoder(states)
            predictions.append(pred.cpu().numpy())
            truth.append(y[:, horizons].cpu().numpy())
        details['horizons'] = horizons
        return np.concatenate(truth), np.concatenate(predictions), details

    def infer_f(self, oe: ContextOE, cf: ContextF, context: NeuralContext, p=None):
        if isinstance(cf, ConstantContextF):
            gate, a = cf.infer()
            return gate, a, {}
        with torch.no_grad():
            p = oe.infer(self.reference, context) if p is None else p
            rp = oe.infer(self.reference, self.reference)
            zt = oe.context_latents(context, p)
            zr = oe.context_latents(self.reference, rp)
            cz = relative(oe.qz(zt), oe.qz(zr))
            dt = flow_diagnostics(zt, oe.base.dynamics, oe.base.velocity_decoder,
                                  self.spec['diagnostic_stride'])
            dr = flow_diagnostics(zr, oe.base.dynamics, oe.base.velocity_decoder,
                                  self.spec['diagnostic_stride'])
        gate, a = cf.infer(p.cx.detach(), cz.detach(), dt, dr)
        return gate, a, dict(target_diagnostics=dt, reference_diagnostics=dr,
                             cx=p.cx.detach(), cz=cz.detach(), latent_chunks=zt)

    def validation(self, model: nn.Module, directory: Path, seed: int,
                   cf: ContextF | None = None, *, future: bool = False) -> tuple[float, list[dict]]:
        rows = []
        for sid in self.access.sessions('meta_val'):
            data = self.data(sid, 'selection')
            for seconds in self.spec['primary_context_seconds']:
                for style in ('first', 'random'):
                    context, origins = self.episode(data, seconds,
                        stable_seed('validation', sid, seconds, style), style, 'validation',
                        self.spec['validation_sample_step'],
                        directory / 'validation_indices' / f'{sid}_{seconds}_{style}.npz')
                    y, pred, detail = self.predict(data, 'validation', origins, model, context, cf)
                    for i, h in enumerate(detail['horizons']):
                        rows.append(dict(session_id=sid, context_seconds=seconds, style=style,
                                         horizon_steps=h, **physical_metrics(y[:, i], pred[:, i], self.audit)))
        selected = [r['mean_r2'] for r in rows if r['horizon_steps'] in ([32, 64] if future else [0])]
        return float(np.mean(selected)), rows

    def fit_context(self, model: nn.Module, name: str, seed: int,
                    cf: ContextF | None = None, teacher: dict | None = None,
                    stable_weight: float | None = None, dense_gru_outer: bool = False,
                    learning_rate: float | None = None) -> Path:
        directory = self.output / name / f'seed{seed}'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'best_checkpoint.pt'
        completed = directory / 'completed.json'
        trained = cf if cf is not None else model
        if completed.exists():
            info = read_json(completed)
            if digest(path) != info['checkpoint_sha256']:
                raise ValueError('Completed checkpoint changed')
            restore(path, trained, self.device)
            return path
        rate = self.spec['learning_rate'] if learning_rate is None else learning_rate
        optimizer = torch.optim.AdamW([p for p in trained.parameters() if p.requires_grad],
                                     lr=rate, weight_decay=self.spec['weight_decay'])
        set_seed(stable_seed(seed, name))
        history, best, stale, start_epoch = [], -float('inf'), 0, 0
        last = directory / 'last_checkpoint.pt'
        if last.exists():
            saved = restore(last, trained, self.device)
            optimizer.load_state_dict(saved['optimizer'])
            history, best, stale, start_epoch = saved['history'], saved['best'], saved['stale'], saved['epoch'] + 1
            restore_rng(saved, self.device)
        future = cf is not None or (isinstance(model, ContextGRU) and model.base.future_steps > 0)
        for epoch in range(start_epoch, self.spec['epochs']):
            begun, losses = time.time(), []
            rng = np.random.default_rng(stable_seed('training_session_order', seed, epoch))
            sessions = rng.permutation(self.access.sessions('meta_train'))
            for sid in sessions:
                data = self.data(str(sid), 'training')
                for repeat in range(self.spec['episodes_per_session']):
                    episode_seed = stable_seed('train', seed, epoch, str(sid), repeat)
                    # Same context/query schedule across models, independent of architecture.
                    episode_rng = np.random.default_rng(episode_seed)
                    seconds = int(episode_rng.choice(self.spec['context_seconds']))
                    context, origins = self.episode(data, seconds, episode_seed, 'random', 'train',
                        self.spec['training_sample_step'], directory / 'indices' / f'e{epoch}_{sid}_{repeat}.npz',
                        self.spec['query_batch_size'])
                    trained.train()
                    model.base.eval()
                    # cuDNN needs training mode for input-gradient backward; recurrent dropout=0.
                    model.base.encoder.gru.train(cf is None)
                    optimizer.zero_grad(set_to_none=True)
                    x, y = data.query('train', origins, self.device)
                    if cf is None:
                        p = model.infer(self.reference, context)
                        if isinstance(model, ContextGRU):
                            prediction = model(x[:, :100], p)
                            if future and not dense_gru_outer:
                                # Same behavioral outer objective as Context-F; dense source head stays intact.
                                loss = self.spec['lambda_future'] * F.mse_loss(prediction[:, [32, 64]], y[:, [32, 64]])
                                loss = loss + .1 * F.mse_loss(prediction[:, 16:17], y[:, 16:17])
                            else:
                                loss = F.mse_loss(prediction, y if future else y[:, :1])
                        else:
                            z = model.encode(x[:, :100], p)[:, -1]
                            loss = F.mse_loss(model.base.velocity_decoder(z), y[:, 0])
                        loss = loss + self.spec['lambda_min'] * (p.alpha_o + p.alpha_e + p.a_e.square().mean())
                    else:
                        with torch.no_grad():
                            p = model.infer(self.reference, context)
                            zfull = model.encode(x, p)
                        gate, a, _ = self.infer_f(model, cf, context, p)
                        flow = cf.flow(model.base.dynamics, gate, a)
                        horizons = self.spec['future_steps']
                        z = zfull[:, 99]
                        predicted = predict_flow(flow, z, horizons)
                        truth_z = zfull[:, [99 + h for h in horizons]].detach()
                        predicted_y = model.base.velocity_decoder(predicted)
                        primary = [horizons.index(32), horizons.index(64)]
                        loss = self.spec['lambda_future'] * F.mse_loss(predicted_y[:, primary], y[:, [32, 64]])
                        loss = loss + .1 * F.mse_loss(predicted_y[:, :1], y[:, 16:17])
                        loss = loss + self.spec['lambda_flow'] * F.mse_loss(predicted, truth_z)
                        if teacher is not None:
                            oracle_a = torch.as_tensor(teacher[str(sid)], device=self.device)
                            loss = loss + self.spec['lambda_coef'] * F.mse_loss(a, oracle_a)
                        loss = loss + self.spec['lambda_min'] * (gate + a.square().mean())
                        weight = self.spec['lambda_stable'] if stable_weight is None else stable_weight
                        if weight:
                            epsilon = torch.randn_like(z) * self.spec['perturbation_sigma']
                            noisy = predict_flow(flow, z + epsilon, [16, 32])
                            sensitivity = (noisy - predicted[:, :2]).square().sum(-1)
                            loss = loss + weight * (sensitivity / epsilon.square().sum(-1)[:, None].clamp_min(1e-8)).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Nonfinite loss {name} seed{seed} epoch{epoch}')
                    loss.backward()
                    nn.utils.clip_grad_norm_([p for p in trained.parameters() if p.requires_grad], self.spec['gradient_clip'])
                    optimizer.step()
                    losses.append(float(loss.detach()))
            score, val_rows = self.validation(model, directory, seed, cf, future=future)
            history.append(dict(epoch=epoch, training_loss=float(np.mean(losses)), validation_r2=score,
                                elapsed_seconds=time.time() - begun))
            if score > best + 1e-6:
                best, stale = score, 0
                checkpoint(path, trained, epoch=epoch, validation_r2=score, seed=seed, name=name,
                           protocol=self.protocol, optimizer_learning_rate=rate,
                           train_sessions=self.access.sessions('meta_train'),
                           validation_sessions=self.access.sessions('meta_val'),
                           provenance_sha256=digest(self.root / 'provenance_audit.json'))
                write_csv(directory / 'best_validation.csv', val_rows)
            else:
                stale += 1
            write_json(directory / 'history.json', history)
            checkpoint(last, trained, optimizer=optimizer.state_dict(), epoch=epoch, history=history,
                       best=best, stale=stale, torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else [])
            print(f'{self.protocol} {name} seed={seed} epoch={epoch} val={score:.5f} best={best:.5f} stale={stale}', flush=True)
            if stale >= self.spec['patience']:
                break
        restore(path, trained, self.device)
        write_json(completed, dict(checkpoint_sha256=digest(path), best_validation_r2=best,
                                   trainable_parameters=trainable_count(trained), epochs=len(history),
                                   optimizer_learning_rate=rate))
        return path
