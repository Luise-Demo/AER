"""Resumable development-fold training without access to exposed meta-test labels."""
from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.reaching_phasec import (
    NeuralContext, SessionData, digest, read_json, write_json, write_csv,
    stable_seed, query_origins, save_episode,
)
from src.body.data.reaching_phasec1 import DevelopmentAccess
from src.body.models.reaching_context_adaptation import ContextOE, ContextGRU, freeze, predict_flow
from src.body.models.reaching_phasec1_gru import RestrictedContextGRU, objective_loss
from src.body.models.reaching_decoders import DirectGRUDecoder
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec import load_base, checkpoint, restore, restore_rng, physical_metrics


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class DevelopmentExperiment:
    def __init__(self, config: dict, fold: str, device: torch.device) -> None:
        self.config, self.spec, self.device = copy.deepcopy(config), config['phaseC1'], device
        self.root = Path(config['outputs']['phaseC1_root']).resolve()
        self.old = Path(self.spec['old_phaseC_root']).resolve()
        self.fold = fold
        self.output = self.root / fold
        self.output.mkdir(parents=True, exist_ok=True)
        self.audit = read_json(self.old / 'provenance_audit.json')
        self.access = DevelopmentAccess(self.root, fold)
        self.config['outputs']['phaseC_root'] = str(self.root)
        self.cache: dict[str, SessionData] = {}
        with np.load(self.old / 'phaseC_reference_context.npz', allow_pickle=False) as saved:
            self.reference = NeuralContext(tuple(torch.as_tensor(saved[k], device=device)
                for k in sorted(saved.files) if k.startswith('chunk_')), saved['intervals'], 32.)

    def data(self, session: str, purpose: str) -> SessionData:
        self.access.check(session, purpose)
        if session not in self.cache:
            # The full 23-session development pool fits well within audited host RAM.
            # Retaining decoded arrays avoids repeated cache decompression each epoch.
            if len(self.cache) >= 24:
                self.cache.pop(next(iter(self.cache)))
            self.cache[session] = SessionData(self.config, session, self.audit)
        return self.cache[session]

    def base(self, seed: int, kind: str) -> nn.Module:
        return load_base(self.audit, self.config, seed, kind, self.device)

    def model(self, arm: dict, seed: int) -> nn.Module:
        architecture = tuple(arm.get(key) for key in ('family', 'base', 'path', 'dof', 'small_backbone'))
        set_seed(stable_seed('phaseC1_initialization', self.fold, seed, architecture))
        base = self.base(seed, arm['base'])
        if arm.get('small_backbone'):
            small = read_json(self.root / 'SMALL_BACKBONE_SELECTION.json')
            base = DirectGRUDecoder(96, small['projection_dim'], small['hidden_dim'],
                                   future_steps=0 if arm['base'] == 'gru_current' else 96).to(self.device)
            directory = self.root / 'small_source' / arm['base'] / f'seed{seed}'
            record = read_json(directory / 'completed.json')
            path = directory / 'best_checkpoint.pt'
            if digest(path) != record['checkpoint_sha256']:
                raise RuntimeError('Small source checkpoint changed')
            restore(path, base, self.device)
            freeze(base)
        if arm['family'] == 'gru':
            return RestrictedContextGRU(base, self.audit['normalization'], arm['dof'],
                arm.get('path', 'full'), self.spec['context_width'],
                self.spec['context_head_width']).to(self.device)
        if arm['family'] in ('old_oe', 'frozen_m6', 'target_stat'):
            model = ContextOE(base, self.audit['normalization'], rank=4, width=32, hidden=32,
                use_o=arm['family'] != 'frozen_m6', use_e=arm['family'] == 'old_oe',
                gates=arm['family'] == 'old_oe').to(self.device)
            return freeze(model) if arm['family'] != 'old_oe' else model
        raise ValueError(f'Unsupported model family: {arm}')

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
    def predict(self, data: SessionData, split: str, origins: np.ndarray,
                model: nn.Module, context: NeuralContext, horizons: list[int],
                *, parameters=None, identity: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
        model.eval()
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        p = model.infer(self.reference, context) if parameters is None else parameters
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        detail = dict(alpha_o=float(p.alpha_o), alpha_e=float(p.alpha_e),
                      coefficients=p.a_e.cpu().tolist(),
                      context_inference_seconds=time.perf_counter() - start)
        pred, truth = [], []
        for begin in range(0, len(origins), self.spec['evaluation_batch_size']):
            x, y = data.query(split, origins[begin:begin + self.spec['evaluation_batch_size']], self.device)
            if isinstance(model, ContextGRU):
                value = model(x[:, :100], p)[:, horizons]
            else:
                z = model.encode(x[:, :100], p)[:, -1]
                states = z[:, None].expand(-1, len(horizons), -1) if identity else predict_flow(
                    model.base.dynamics, z, horizons)
                value = model.base.velocity_decoder(states)
            pred.append(value.cpu().numpy()); truth.append(y[:, horizons].cpu().numpy())
        return np.concatenate(truth), np.concatenate(pred), detail

    @torch.no_grad()
    def validation(self, model: nn.Module, arm: dict, seed: int, directory: Path):
        # All future objective variants share the same checkpoint selection metric.
        horizons = [0] if arm['base'] in ('m6', 'gru_current') else [32, 64]
        if arm.get('objective') == 'cross_horizon':
            horizons = [16, 32]
        rows = []
        for sid in self.access.sessions('validation'):
            data = self.data(sid, 'checkpoint_selection')
            for seconds in self.spec['train_context_seconds']:
                context, origins = self.episode(data, seconds,
                    stable_seed('phaseC1_validation', self.fold, sid, seconds), 'first', 'validation',
                    self.spec['validation_sample_step'], directory / 'validation_indices' / f'{sid}_{seconds}.npz')
                y, pred, _ = self.predict(data, 'validation', origins, model, context, horizons)
                for i, h in enumerate(horizons):
                    rows.append(dict(session_id=sid, context_seconds=seconds, horizon_ms=4*h,
                        **physical_metrics(y[:, i], pred[:, i], self.audit)))
        return float(np.mean([r['mean_r2'] for r in rows])), rows

    def fit(self, model: nn.Module, arm: dict, seed: int) -> Path:
        if self.device.type != 'cuda':
            raise RuntimeError('Formal context-adapter training requires CUDA')
        directory = self.output / 'models' / arm['id'] / f'seed{seed}'
        directory.mkdir(parents=True, exist_ok=True)
        best_path, completed = directory / 'best_checkpoint.pt', directory / 'completed.json'
        if completed.exists():
            record = read_json(completed)
            if record['checkpoint_sha256'] != digest(best_path) or record['arm'] != arm:
                raise RuntimeError(f'Completed model changed: {directory}')
            restore(best_path, model, self.device)
            return best_path
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=self.spec['learning_rate'],
                                      weight_decay=self.spec['weight_decay'])
        architecture = tuple(arm.get(key) for key in ('family', 'base', 'path', 'dof', 'small_backbone'))
        set_seed(stable_seed('phaseC1_training', self.fold, seed, architecture))
        history, best, stale, start_epoch = [], -float('inf'), 0, 0
        last = directory / 'last_checkpoint.pt'
        if last.exists():
            saved = restore(last, model, self.device)
            if saved['arm'] != arm:
                raise RuntimeError('Resumed model specification changed')
            optimizer.load_state_dict(saved['optimizer'])
            history, best, stale = saved['history'], saved['best'], saved['stale']
            start_epoch = saved['epoch'] + 1
            restore_rng(saved, self.device)
        base_state = {key: value.detach().clone() for key, value in model.base.state_dict().items()}
        for epoch in range(start_epoch, self.spec['epochs']):
            start, losses = time.perf_counter(), []
            order = np.random.default_rng(stable_seed('phaseC1_order', self.fold, seed, epoch))
            for sid in order.permutation(self.access.sessions('train')):
                sid = str(sid)
                data = self.data(sid, 'training')
                for repeat in range(self.spec['episodes_per_session']):
                    episode_seed = stable_seed('phaseC1_episode', self.fold, seed, epoch, sid, repeat)
                    seconds = int(np.random.default_rng(episode_seed).choice(self.spec['train_context_seconds']))
                    context, origins = self.episode(data, seconds, episode_seed, 'random', 'train',
                        self.spec['training_sample_step'], directory / 'indices' / f'e{epoch}_{sid}_{repeat}.npz',
                        self.spec['query_batch_size'])
                    model.train(); model.base.eval(); model.base.encoder.gru.train(True)
                    optimizer.zero_grad(set_to_none=True)
                    x, y = data.query('train', origins, self.device)
                    p = model.infer(self.reference, context)
                    if isinstance(model, ContextGRU):
                        loss = objective_loss(model(x[:, :100], p), y, arm['objective'])
                    else:
                        z = model.encode(x[:, :100], p)[:, -1]
                        loss = F.mse_loss(model.base.velocity_decoder(z), y[:, 0])
                    coefficients = p.a_e.square().mean() if p.a_e.numel() else loss.new_zeros(())
                    loss = loss + self.spec['lambda_min'] * (p.alpha_o + p.alpha_e + coefficients)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'{arm["id"]}: nonfinite loss')
                    loss.backward()
                    if any(p.grad is not None for p in model.base.parameters()):
                        raise AssertionError('Frozen source received gradients')
                    nn.utils.clip_grad_norm_(trainable, self.spec['gradient_clip'])
                    optimizer.step(); losses.append(float(loss.detach()))
            score, rows = self.validation(model, arm, seed, directory)
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite development validation score')
            history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), validation_r2=score,
                                seconds=time.perf_counter() - start))
            if score > best + 1e-6:
                best, stale = score, 0
                checkpoint(best_path, model, arm=arm, seed=seed, fold_id=self.fold, epoch=epoch,
                    validation_r2=score, train_sessions=self.access.sessions('train'),
                    validation_sessions=self.access.sessions('validation'),
                    fold_test_sessions_excluded=self.access.sessions('fold_test'),
                    source_audit_sha256=digest(self.old / 'provenance_audit.json'))
                write_csv(directory / 'best_validation.csv', rows)
            else:
                stale += 1
            write_json(directory / 'history.json', history)
            checkpoint(last, model, arm=arm, optimizer=optimizer.state_dict(), epoch=epoch,
                history=history, best=best, stale=stale, torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all())
            print(f'{self.fold} {arm["id"]} seed={seed} epoch={epoch} val={score:.5f} '
                  f'best={best:.5f} stale={stale}', flush=True)
            if stale >= self.spec['patience']:
                break
        if not all(torch.equal(value, model.base.state_dict()[key]) for key, value in base_state.items()):
            raise AssertionError('Source parameters changed during adaptation')
        restore(best_path, model, self.device)
        write_json(completed, dict(status='completed', at=timestamp(), arm=arm, seed=seed,
            checkpoint_sha256=digest(best_path), best_validation_r2=best, epochs=len(history),
            offline_training_seconds=sum(r['seconds'] for r in history), source_frozen=True,
            frozen_backbone_parameters=sum(p.numel() for p in model.base.parameters()),
            shared_adapter_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            target_output_coefficients=getattr(model, 'nominal_dof', 6),
            current_active_coefficients=getattr(model, 'nominal_dof', 6),
            future_active_coefficients=0 if arm['base'] == 'gru_current' else getattr(model, 'nominal_dof', 6),
            empirical_neural_moment_values=192,
            fold_manifest_sha256=digest(self.root / 'phaseC1_development_folds.csv'),
            trainer_sha256=digest(Path(__file__))))
        return best_path

    @torch.no_grad()
    def evaluate(self, model: nn.Module, arm: dict, seed: int, *, role: str = 'fold_test') -> list[dict]:
        if self.device.type != 'cuda':
            raise RuntimeError('Formal evaluations require CUDA')
        purpose = 'architecture_selection' if role == 'fold_test' else 'retrospective_evaluation'
        horizons = [0] if arm['base'] == 'gru_current' else [0, 16, 32, 48, 64, 96]
        output = self.output / 'evaluations' / arm['id'] / f'seed{seed}'
        output.mkdir(parents=True, exist_ok=True)
        checkpoint_path = self.output / 'models' / arm['id'] / f'seed{seed}' / 'best_checkpoint.pt'
        model_hash = digest(checkpoint_path) if checkpoint_path.exists() else next(
            r['checkpoint_sha256'] for r in self.audit['models'] if r['model'] == 'M6' and r['seed'] == seed)
        rows = []
        for sid in self.access.sessions(role):
            data = self.data(sid, purpose)
            for seconds in [self.spec['primary_context_seconds']] + self.spec['secondary_context_seconds']:
                for style in self.spec['evaluation_context_styles']:
                    repeats = 1 if style == 'first' else self.spec['evaluation_random_repeats']
                    for repeat in range(repeats):
                        label = f'{sid}_{seconds}_{style}_{repeat}'
                        record_path = output / f'{label}.json'
                        path = output / f'{label}.npz'
                        if record_path.exists():
                            record = read_json(record_path)
                            if digest(path) != record['prediction_sha256'] or record['model_checkpoint_sha256'] != model_hash:
                                raise RuntimeError(f'Saved prediction changed: {path}')
                            rows.extend(record['rows']); continue
                        context, origins = self.episode(data, seconds,
                            stable_seed('phaseC1_evaluation', self.fold, sid, seconds, style, repeat),
                            style, 'test', self.spec['evaluation_sample_step'],
                            output / 'indices' / f'{label}.npz')
                        truth, predicted, details = self.predict(data, 'test', origins, model, context, horizons)
                        if not np.isfinite(predicted).all():
                            raise FloatingPointError(f'Nonfinite predictions: {path}')
                        local = [dict(fold_id=self.fold, session_id=sid, seed=seed, method=arm['id'],
                            family=arm['family'], context_seconds=seconds, context_style=style, repeat=repeat,
                            horizon_ms=4*h, evaluation_scope='development' if role == 'fold_test'
                                else self.spec['retrospective_label'],
                            **physical_metrics(truth[:, i], predicted[:, i], self.audit))
                            for i, h in enumerate(horizons)]
                        with path.open('xb') as handle:
                            np.savez_compressed(handle, truth=truth, predictions=predicted,
                                query_origins=origins, horizons_ms=np.asarray(horizons)*4,
                                context_intervals=context.intervals)
                        write_json(record_path, dict(rows=local, inference=details,
                            prediction_sha256=digest(path), model_checkpoint_sha256=model_hash,
                            indices_sha256=digest(output / 'indices' / f'{label}.npz'), at=timestamp()))
                        rows.extend(local)
        write_csv(output / 'metrics.csv', rows)
        return rows
