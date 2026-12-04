"""Validation-only AER training with separately recorded parameter penalties."""
from __future__ import annotations

import copy
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.models.reaching_phasec2_aer import AmortizedEncoderAdapter
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec import checkpoint, restore, restore_rng
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def aer_arm(source: str, location: str, rank: int, budget: int = 6) -> dict:
    if source not in ('m3', 'm6'):
        raise ValueError('Initial AER screen uses the two audited formal sources')
    return dict(id=f'{source}_{location}_r{rank}_d{budget}_o1', family='aer', base=source,
                objective='current', location=location, rank=rank, dof=budget, use_o=True)


def base_screen_plan() -> list[dict]:
    return [aer_arm(source, location, rank) for source in ('m3', 'm6')
            for location in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4')
            for rank in ([0] if location == 'AER0' else [2, 4, 8])]


class AERExperiment(EncoderExperiment):
    def __init__(self, config: dict, fold: str, device: torch.device) -> None:
        super().__init__(config, fold, device)
        if self.root != Path(config['outputs']['phaseC2_root']).resolve():
            raise RuntimeError('AER must use the isolated C.2 root')
        review = self.root / 'PART_A_REVIEW.md'
        if not review.exists():
            raise RuntimeError('Actual Part A scientific/visual review is required before AER')
        verify_hashes(read_json(self.root / 'PART_A_REPORT_COMPLETED.json')['artifact_hashes'])
        self.aer_spec = copy.deepcopy(config['phaseC2_partB'])
        self.output = self.root / fold / 'partB'
        self.output.mkdir(parents=True, exist_ok=True)
        files = [Path(__file__).resolve(), Path('src/body/models/reaching_phasec2_aer.py').resolve(),
                 review, self.root / 'AER_EXECUTION_PROTOCOL.md', self.root / 'PHASEC2_PROVENANCE_AUDIT.json',
                 Path('configs/reaching/phaseC2_part_b.yaml').resolve()]
        self.aer_dependencies = {str(p): digest(p) for p in files}

    def model(self, arm: dict, seed: int) -> nn.Module:
        base = self.base(seed, arm['base'])
        set_seed(stable_seed('phaseC2_AER_initialization', self.fold, seed, arm['location'], arm['rank'], arm['dof'],
                            arm.get('code_mode', 'single'), arm.get('channel_kind', 'none')))
        if arm['location'] not in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'):
            stage = read_json(self.root / 'AER_BASE_SCREEN_SELECTION.json')
            if stage['status'] != 'locked':
                raise RuntimeError('Complete the base screen before building extended models')
            if arm['location'] in ('AER5', 'AER6') and not stage['combination_eligible'][arm['location']]:
                raise RuntimeError('This combination failed the registered development gate')
            from src.body.models.reaching_phasec2_aer_extended import build_extended_aer
            return build_extended_aer(base, self.audit['normalization'], arm,
                self.config['phaseC2']['context_width'], self.config['phaseC2']['context_head_width'],
                self.aer_spec['fullhyper_head_width']).to(self.device)
        return AmortizedEncoderAdapter(base, self.audit['normalization'], arm['location'],
            arm['rank'], arm['dof'], self.config['phaseC2']['context_width'],
            self.config['phaseC2']['context_head_width']).to(self.device)

    @torch.no_grad()
    def validation(self, model, arm, seed, directory):
        return super().validation(model, {**arm, 'base': 'm6'}, seed, directory)

    @torch.no_grad()
    def predict(self, data, split, origins, model, context, horizons, *, parameters=None, identity=False):
        if horizons != [0]:
            raise ValueError('AER selection and current factorial never call F')
        return super().predict(data, split, origins, model, context, horizons,
                               parameters=parameters, identity=True)

    def fit(self, model: AmortizedEncoderAdapter, arm: dict, seed: int) -> Path:
        if self.device.type != 'cuda' or arm['objective'] != 'current':
            raise RuntimeError('Formal AER fitting requires CUDA and current-only loss')
        directory = self.output / 'models' / arm['id'] / f'seed{seed}'
        directory.mkdir(parents=True, exist_ok=True)
        best_path, last, marker = (directory / name for name in ('best_checkpoint.pt', 'last_checkpoint.pt', 'completed.json'))
        dependencies = dict(self.aer_dependencies)
        if arm['location'] not in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'):
            for path in (Path('src/body/models/reaching_phasec2_aer_extended.py').resolve(),
                         self.root / 'AER_BASE_SCREEN_SELECTION.json'):
                dependencies[str(path)] = digest(path)
        contract = dict(arm=arm, seed=seed, fold=self.fold, phaseC1=self.spec, aer=self.aer_spec,
            dependencies=dependencies, fold_sha256=digest(self.root / 'phaseC2_development_folds.csv'))
        if marker.exists():
            record = read_json(marker)
            if record['contract'] != contract or digest(best_path) != record['checkpoint_sha256']:
                raise RuntimeError('Completed AER contract changed')
            restore(best_path, model, self.device)
            return best_path
        parameters = [p for p in model.parameters() if p.requires_grad]
        audit_path = directory / 'initial_modulation_audit.json'
        initial = read_json(audit_path) if audit_path.exists() else model.modulation_audit()
        if arm['location'] != 'FullHyper' and initial['independent_E_direction_count'] != model.count:
            raise RuntimeError('Initial AER has redundant context-code directions')
        if not audit_path.exists():
            write_json(audit_path, initial)
        optimizer = torch.optim.AdamW(parameters, lr=self.spec['learning_rate'], weight_decay=self.spec['weight_decay'])
        set_seed(stable_seed('phaseC2_AER_training', self.fold, seed, arm['id']))
        history, best, stale, start_epoch = [], -float('inf'), 0, 0
        if last.exists():
            saved = restore(last, model, self.device)
            if saved['contract'] != contract:
                raise RuntimeError('Resumed AER contract changed')
            optimizer.load_state_dict(saved['optimizer'])
            history, best, stale = saved['history'], saved['best'], saved['stale']
            start_epoch = saved['epoch'] + 1
            restore_rng(saved, self.device)
        frozen = {k: v.detach().clone() for k, v in model.base.state_dict().items()}
        for epoch in range(start_epoch, self.spec['epochs']):
            started, totals = time.perf_counter(), []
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
                    current = F.mse_loss(model.base.velocity_decoder(z), y[:, 0])
                    identity = model.parameter_penalty(model.infer(self.reference, self.reference))
                    trust = model.parameter_penalty(p)
                    diagonal, mixing = model.channel_penalties(p)
                    identity_weight = self.aer_spec['fullhyper_source_identity_weight' if arm['location'] == 'FullHyper'
                                                    else 'source_identity_weight']
                    trust_weight = self.aer_spec['fullhyper_trust_weight' if arm['location'] == 'FullHyper'
                                                 else 'target_trust_weight']
                    loss = (current + identity_weight * identity
                        + trust_weight * trust
                        + self.aer_spec['channel_diagonal_weight'] * diagonal
                        + self.aer_spec['channel_mixing_weight'] * mixing)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Nonfinite AER objective: {arm["id"]}')
                    loss.backward()
                    if any(p.grad is not None for p in model.base.parameters()):
                        raise AssertionError('Frozen source E0/F0/D0 received gradients')
                    norm = nn.utils.clip_grad_norm_(parameters, self.spec['gradient_clip'])
                    if not torch.isfinite(norm):
                        raise FloatingPointError('Nonfinite AER gradient norm')
                    optimizer.step()
                    totals.append([float(v.detach()) for v in (loss, current, identity, trust, diagonal, mixing)])
            score, rows = self.validation(model, arm, seed, directory)
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite AER current validation')
            mean = np.mean(totals, axis=0)
            history.append(dict(epoch=epoch, **dict(zip(('loss', 'current_loss', 'source_identity_loss',
                'target_trust_loss', 'channel_diagonal_energy', 'channel_mixing_energy'), mean.tolist())),
                validation_r2=score, last_gradient_norm=float(norm), seconds=time.perf_counter()-started))
            if score > best + 1e-6:
                best, stale = score, 0
                checkpoint(best_path, model, contract=contract, arm=arm, seed=seed, fold_id=self.fold,
                    epoch=epoch, validation_r2=score, current_only=True, at=timestamp())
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
        assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in frozen.items())
        restore(best_path, model, self.device)
        write_json(marker, dict(status='completed', at=timestamp(), contract=contract, arm=arm, seed=seed,
            checkpoint_sha256=digest(best_path), best_validation_r2=best, epochs=len(history),
            offline_training_seconds=sum(r['seconds'] for r in history), source_frozen=True,
            F_adaptation_disabled=True, D_frozen=True, current_only_selection=True,
            initial_modulation_audit=initial, final_modulation_audit=model.modulation_audit()))
        return best_path

    def evaluate_current(self, model, arm, seed):
        lock = read_json(self.root / 'AER_SELECTION.json')
        if lock['status'] != 'locked' or lock['selection_horizon_ms'] != 0:
            raise RuntimeError('No fold-test evaluation before the actual AER current-only lock')
        return super().evaluate_current(model, arm, seed)
