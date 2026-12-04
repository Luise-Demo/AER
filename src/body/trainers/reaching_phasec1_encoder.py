"""Current-only E search with fixed source identity control and resumable fits."""
from __future__ import annotations

import copy
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed, query_origins, save_episode
from src.body.models.reaching_phasec1_encoder import ContextEncoderAdapter
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec import checkpoint, restore, restore_rng, physical_metrics
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment, timestamp


def encoder_plan(spec: dict, priority: list[str]) -> list[dict]:
    if set(priority) != {'E1', 'E2', 'E3', 'E4', 'E5', 'E6'} or len(priority) != 6:
        raise ValueError('All six locations must be retained')
    return [dict(id=f'e_v2_{location}_r{rank}_d{budget}_o{int(use_o)}', family='encoder',
                 base='m6', objective='current', location=location, rank=rank, dof=budget, use_o=use_o)
            for location in priority for rank in spec['ranks']
            for budget in spec['budgets'] for use_o in spec['observation_settings']]


class EncoderExperiment(DevelopmentExperiment):
    def __init__(self, config: dict, fold: str, device: torch.device) -> None:
        super().__init__(config, fold, device)
        self.encoder_spec = copy.deepcopy(config['phaseC1_partB'])
        self.output = self.output / 'partB'
        self.output.mkdir(parents=True, exist_ok=True)
        self.identity_raw = None
        self.identity_origins = None

    def model(self, arm: dict, seed: int) -> nn.Module:
        if arm['family'] != 'encoder':
            return super().model(arm, seed)
        set_seed(stable_seed('phaseC1_E_initialization', self.fold, seed,
                            arm['location'], arm['rank'], arm['dof'], arm['use_o']))
        return ContextEncoderAdapter(self.base(seed, 'm6'), self.audit['normalization'],
            arm['location'], arm['rank'], arm['dof'], arm['use_o'],
            self.encoder_spec['context_width'], self.encoder_spec['context_head_width']).to(self.device)

    def identity_queries(self) -> torch.Tensor:
        source = self.spec['source_session']
        self.access.check(source, 'source_training')
        if self.identity_raw is None:
            data = self.data(source, 'source_training')
            candidates = query_origins(len(data.aligned['train'].spikes), self.reference.intervals,
                                       step=self.spec['training_sample_step'])
            seed = stable_seed('phaseC1_E_source_identity', self.fold)
            rng = np.random.default_rng(seed)
            self.identity_origins = np.sort(rng.choice(candidates,
                min(len(candidates), self.encoder_spec['source_identity_queries']), replace=False))
            if not len(self.identity_origins):
                raise ValueError('No source windows disjoint from reference raw support')
            path = self.output / 'source_identity_indices.npz'
            save_episode(path, self.reference, self.identity_origins, 'train', source)
            x, _ = data.query('train', self.identity_origins, self.device)
            self.identity_raw = x[:, :100].detach()
        return self.identity_raw

    def fit(self, model: ContextEncoderAdapter, arm: dict, seed: int) -> Path:
        if self.device.type != 'cuda':
            raise RuntimeError('Formal E-adapter fitting requires CUDA')
        if arm['objective'] != 'current' or self.encoder_spec['selection_horizon_ms'] != 0:
            raise ValueError('E selection must remain current-only')
        if self.encoder_spec['moment_weight'] or self.encoder_spec['temporal_weight']:
            raise ValueError('Auxiliary representation losses require separate registered ablations')
        directory = self.output / 'models' / arm['id'] / f'seed{seed}'
        directory.mkdir(parents=True, exist_ok=True)
        best_path, completed = directory / 'best_checkpoint.pt', directory / 'completed.json'
        contract = dict(arm=arm, seed=seed, fold=self.fold, phaseC1=self.spec, partB=self.encoder_spec,
            trainer_sha256=digest(Path(__file__)), model_sha256=digest(Path('src/body/models/reaching_phasec1_encoder.py')),
            fold_manifest_sha256=digest(self.root / 'phaseC1_development_folds.csv'))
        if completed.exists():
            record = read_json(completed)
            if record['checkpoint_sha256'] != digest(best_path) or record['contract'] != contract:
                raise RuntimeError(f'Completed E model contract changed: {directory}')
            restore(best_path, model, self.device)
            return best_path
        trainable = [p for p in model.parameters() if p.requires_grad]
        audit_path = directory / 'initial_modulation_audit.json'
        if audit_path.exists():
            initial_audit = read_json(audit_path)
        else:
            initial_audit = model.modulation_audit()
            if initial_audit['independent_E_direction_count'] != model.count:
                raise RuntimeError('Initial E basis has redundant coefficient directions')
            write_json(audit_path, initial_audit)
        optimizer = torch.optim.AdamW(trainable, lr=self.spec['learning_rate'], weight_decay=self.spec['weight_decay'])
        set_seed(stable_seed('phaseC1_E_training', self.fold, seed, arm['id']))
        history, best, stale, start_epoch = [], -float('inf'), 0, 0
        last = directory / 'last_checkpoint.pt'
        if last.exists():
            saved = restore(last, model, self.device)
            if saved['contract'] != contract:
                raise RuntimeError('Resumed E model contract changed')
            optimizer.load_state_dict(saved['optimizer'])
            history, best, stale = saved['history'], saved['best'], saved['stale']
            start_epoch = saved['epoch'] + 1
            restore_rng(saved, self.device)
        base_state = {key: value.detach().clone() for key, value in model.base.state_dict().items()}
        source_raw = self.identity_queries()
        with torch.no_grad():
            source_state = model.base.encoder(model.normalize_source(source_raw))[:, -1].detach()
        for epoch in range(start_epoch, self.spec['epochs']):
            start, losses, identities = time.perf_counter(), [], []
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
                    z = model.encode(x[:, :100], p)[:, -1]
                    current_loss = F.mse_loss(model.base.velocity_decoder(z), y[:, 0])
                    source_p = model.infer(self.reference, self.reference)
                    identity_loss = F.mse_loss(model.encode(source_raw, source_p)[:, -1], source_state)
                    loss = current_loss + self.encoder_spec['source_identity_weight'] * identity_loss
                    loss = loss + self.spec['lambda_min'] * model.minimal_loss(p)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'{arm["id"]}: nonfinite current/identity loss')
                    loss.backward()
                    if any(p.grad is not None for p in model.base.parameters()):
                        raise AssertionError('Frozen E0/F0/D0 received gradients')
                    norm = nn.utils.clip_grad_norm_(trainable, self.spec['gradient_clip'])
                    if not torch.isfinite(norm):
                        raise FloatingPointError(f'{arm["id"]}: nonfinite gradient norm')
                    optimizer.step()
                    losses.append(float(loss.detach())); identities.append(float(identity_loss.detach()))
            score, rows = self.validation(model, arm, seed, directory)
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite E current validation score')
            history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)),
                identity_loss=float(np.mean(identities)), validation_r2=score,
                last_gradient_norm=float(norm), seconds=time.perf_counter() - start))
            if score > best + 1e-6:
                best, stale = score, 0
                checkpoint(best_path, model, contract=contract, arm=arm, seed=seed, fold_id=self.fold,
                    epoch=epoch, validation_r2=score, train_sessions=self.access.sessions('train'),
                    validation_sessions=self.access.sessions('validation'),
                    fold_test_sessions_excluded=self.access.sessions('fold_test'),
                    source_identity_indices_sha256=digest(self.output / 'source_identity_indices.npz'))
                write_csv(directory / 'best_validation.csv', rows)
            else:
                stale += 1
            write_json(directory / 'history.json', history)
            checkpoint(last, model, contract=contract, optimizer=optimizer.state_dict(), epoch=epoch,
                history=history, best=best, stale=stale, torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all())
            print(f'{self.fold} {arm["id"]} seed={seed} epoch={epoch} current_val={score:.5f} '
                  f'best={best:.5f} stale={stale}', flush=True)
            if stale >= self.spec['patience']:
                break
        if not all(torch.equal(value, model.base.state_dict()[key]) for key, value in base_state.items()):
            raise AssertionError('Source parameters changed during E fitting')
        restore(best_path, model, self.device)
        write_json(completed, dict(status='completed', at=timestamp(), contract=contract, arm=arm, seed=seed,
            checkpoint_sha256=digest(best_path), best_validation_r2=best, epochs=len(history),
            offline_training_seconds=sum(r['seconds'] for r in history), source_frozen=True,
            F_adaptation_disabled=True, D_frozen=True, current_only_selection=True,
            source_identity_indices_sha256=digest(self.output / 'source_identity_indices.npz'),
            initial_modulation_audit=initial_audit, final_modulation_audit=model.modulation_audit()))
        return best_path

    @torch.no_grad()
    def evaluate_current(self, model: nn.Module, arm: dict, seed: int) -> list[dict]:
        if self.device.type != 'cuda':
            raise RuntimeError('Formal E evaluation requires CUDA')
        output = self.output / 'evaluations_current' / arm['id'] / f'seed{seed}'
        output.mkdir(parents=True, exist_ok=True)
        checkpoint_path = self.output / 'models' / arm['id'] / f'seed{seed}' / 'best_checkpoint.pt'
        model_hash, rows = digest(checkpoint_path), []
        for sid in self.access.sessions('fold_test'):
            data = self.data(sid, 'architecture_selection')
            for seconds in [self.spec['primary_context_seconds']] + self.spec['secondary_context_seconds']:
                for style in self.spec['evaluation_context_styles']:
                    repeats = 1 if style == 'first' else self.spec['evaluation_random_repeats']
                    for repeat in range(repeats):
                        label = f'{sid}_{seconds}_{style}_{repeat}'
                        marker, path = output / f'{label}.json', output / f'{label}.npz'
                        if marker.exists():
                            record = read_json(marker)
                            if digest(path) != record['prediction_sha256'] or record['model_checkpoint_sha256'] != model_hash:
                                raise RuntimeError(f'Changed current prediction: {path}')
                            rows.extend(record['rows']); continue
                        context, origins = self.episode(data, seconds,
                            stable_seed('phaseC1_evaluation', self.fold, sid, seconds, style, repeat),
                            style, 'test', self.spec['evaluation_sample_step'], output / 'indices' / f'{label}.npz')
                        truth, predicted, detail = self.predict(data, 'test', origins, model, context, [0])
                        if not np.isfinite(predicted).all():
                            raise FloatingPointError(f'Nonfinite current predictions: {path}')
                        local = [dict(fold_id=self.fold, session_id=sid, seed=seed, method=arm['id'], family='encoder',
                            location=arm['location'], rank=arm['rank'], dof=arm['dof'], use_o=arm['use_o'],
                            context_seconds=seconds, context_style=style, repeat=repeat, horizon_ms=0,
                            evaluation_scope='development', **physical_metrics(truth[:, 0], predicted[:, 0], self.audit))]
                        with path.open('xb') as handle:
                            np.savez_compressed(handle, truth=truth, predictions=predicted, query_origins=origins,
                                horizons_ms=np.array([0]), context_intervals=context.intervals)
                        write_json(marker, dict(rows=local, inference=detail, prediction_sha256=digest(path),
                            model_checkpoint_sha256=model_hash, indices_sha256=digest(output / 'indices' / f'{label}.npz'),
                            at=timestamp(), future_scores_not_used=True))
                        rows.extend(local)
        write_csv(output / 'metrics.csv', rows)
        return rows
