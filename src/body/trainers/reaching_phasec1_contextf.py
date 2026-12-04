"""Sequential Context-F with frozen E, new callable bases, and paired evaluations."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

import copy
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.models.reaching_context_adaptation import freeze, predict_flow
from src.body.models.reaching_phasec1_flow import (
    ContextFlowAdapter, track_horizons, selection_horizons, behavior_loss,
    neural_flow_features, normalized_function_loss,
)
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec import checkpoint, restore, restore_rng, physical_metrics
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import FlowBasisExperiment, verify_hashes
from src.body.trainers.reaching_phasec_basis import load_basis


def training_context_seed(fold: str, sid: str, seconds: int, repeat: int) -> int:
    return stable_seed('phaseC1_F_context', fold, sid, seconds, repeat)


def training_schedule(fold: str, seed: int, epoch: int, sid: str, repeat: int) -> tuple[int, int]:
    rng = np.random.default_rng(stable_seed('phaseC1_F_episode_schedule', fold, seed, epoch, sid, repeat))
    return int(rng.choice([30, 60])), int(rng.integers(3))


class FlowAdaptationExperiment(FlowBasisExperiment):
    def __init__(self, config: dict, fold: str, seed: int, track: str,
                 device: torch.device) -> None:
        super().__init__(config, fold, seed, track, device)
        marker = read_json(self.output / 'BASIS_CONSTRUCTION_COMPLETED.json')
        if marker['contract'] != self.contract:
            raise RuntimeError('Frozen basis construction contract differs')
        verify_hashes(marker['artifact_hashes'])
        self.k_lock_path = self.root / f'F_BASIS_{track.upper()}_SELECTION.json'
        selected = read_json(self.k_lock_path)
        if selected['status'] != 'locked' or selected['old_meta_test_used']:
            raise RuntimeError('Validation-only K lock is required')
        verify_hashes(selected['artifact_hashes'])
        self.rank = selected['selected_K']
        self.basis = freeze(load_basis(self.output, self.rank, device))
        self.teacher_coefficients = read_json(self.output / f'teacher_coefficients_K{self.rank}.json')
        with np.load(self.output / 'function_bank.npz', allow_pickle=False) as saved:
            self.bank = torch.as_tensor(saved['states'], device=device)
            self.function_scale = torch.as_tensor(saved['function_scale'], device=device, dtype=torch.float32)
            self.targets = {str(sid): torch.as_tensor(values, device=device) for sid, values
                            in zip(saved['oracle_sessions'], saved['corrections'])}
        if set(self.targets) != set(self.access.sessions('train')):
            raise PermissionError('Function matching targets must contain train sessions only')
        dependencies = [self.output / f'basis_K{self.rank}.pt', self.k_lock_path,
                        self.output / 'function_bank.npz', Path(__file__).resolve()]
        self.adaptation_contract = dict(construction=self.contract, K=self.rank,
                                        hashes={str(p): digest(p) for p in dependencies})
        self.reference_chunks, self.reference_diagnostics = self.reference_state()

    @torch.no_grad()
    def reference_state(self) -> tuple[list[torch.Tensor], torch.Tensor]:
        p = self.encoder.infer(self.reference, self.reference)
        chunks = [v.detach() for v in self.encoder.context_latents(self.reference, p)]
        diagnostics = neural_flow_features(chunks, self.encoder.base.dynamics,
            self.encoder.base.velocity_decoder, self.track, self.flow_spec['diagnostic_stride'])
        return chunks, diagnostics

    @torch.no_grad()
    def case(self, sid: str, purpose: str, split: str, seconds: int, context_seed: int,
             style: str, label: str, *, evaluation: bool = False) -> dict:
        self.access.check(sid, purpose)
        directory = self.output / ('evaluation_cases' if evaluation else 'adaptation_cases')
        directory.mkdir(parents=True, exist_ok=True)
        path, metadata = directory / f'{label}.pt', directory / f'{label}.json'
        horizons = [0, 16, 32, 48, 64, 96] if evaluation else self.horizons
        expected = dict(adaptation=self.adaptation_contract, session=sid, purpose=purpose,
                        split=split, seconds=seconds, seed=context_seed, style=style,
                        horizons_ms=[4*h for h in horizons], evaluation=evaluation)
        if metadata.exists():
            record = read_json(metadata)
            if record['expected'] != expected or record['sha256'] != digest(path):
                raise RuntimeError('Frozen-E case cache changed')
            return load_checkpoint(path, map_location=self.device, weights_only=False)
        data = self.data(sid, purpose)
        step = (self.spec['evaluation_sample_step'] if evaluation else
                self.spec['training_sample_step'] if split == 'train' else self.spec['validation_sample_step'])
        count = self.spec['query_batch_size'] if split == 'train' else None
        context, origins = self.episode(data, seconds, context_seed, style, split, step,
                                       directory / 'indices' / f'{label}.npz', count)
        torch.cuda.synchronize()
        started = time.perf_counter()
        p = self.encoder.infer(self.reference, context)
        chunks = [v.detach() for v in self.encoder.context_latents(context, p)]
        diagnostics = neural_flow_features(chunks, self.encoder.base.dynamics,
            self.encoder.base.velocity_decoder, self.track, self.flow_spec['diagnostic_stride'])
        torch.cuda.synchronize()
        seconds_inference = time.perf_counter()-started
        states, truth = [], []
        for start in range(0, len(origins), self.spec['evaluation_batch_size']):
            x, y = data.query(split, origins[start:start+self.spec['evaluation_batch_size']], self.device)
            states.append(self.encoder.encode(x[:, :100], p)[:, -1])
            truth.append(y[:, horizons])
        result = dict(session_id=sid, z=torch.cat(states), y=torch.cat(truth),
            chunks=chunks, cx=p.cx.detach(), diagnostic_delta=(diagnostics-self.reference_diagnostics).detach(),
            query_origins=origins, context_intervals=context.intervals, horizons=horizons,
            context_seconds=seconds, context_style=style, context_seed=context_seed,
            E_context_and_F_diagnostic_seconds=seconds_inference,
            alpha_o=float(p.alpha_o), alpha_e=float(p.alpha_e), E_coefficients=p.a_e.cpu().tolist())
        if not all(torch.isfinite(result[key]).all() for key in ('z', 'y', 'cx', 'diagnostic_delta')):
            raise FloatingPointError('Nonfinite adapted-state case')
        torch.save(result, path)
        write_json(metadata, dict(expected=expected, sha256=digest(path), at=timestamp()))
        return result

    def training_cases(self) -> dict[tuple[str, int, int], dict]:
        return {(sid, seconds, repeat): self.case(sid, 'training', 'train', seconds,
                    training_context_seed(self.fold, sid, seconds, repeat), 'random',
                    f'{sid}_{seconds}_random_{repeat}_train')
                for sid in self.access.sessions('train') for seconds in (30, 60)
                for repeat in range(self.flow_spec['cached_context_repeats'])}

    def validation_cases(self) -> list[dict]:
        return [self.case(sid, 'checkpoint_selection', 'validation', seconds,
                    stable_seed('phaseC1_validation', self.fold, sid, seconds), 'first',
                    f'{sid}_{seconds}_first_validation')
                for sid in self.access.sessions('validation') for seconds in (30, 60)]

    @torch.no_grad()
    def predict_case(self, model: ContextFlowAdapter, case: dict, horizons: list[int]) -> tuple[torch.Tensor, dict]:
        model.eval()
        torch.cuda.synchronize()
        started = time.perf_counter()
        gate, a = model.infer(case, self.reference_chunks)
        torch.cuda.synchronize()
        detail = dict(alpha_F=float(gate), F_coefficients=a.cpu().tolist(),
                      F_head_and_latent_context_seconds=time.perf_counter()-started)
        values = []
        for start in range(0, len(case['z']), self.spec['evaluation_batch_size']):
            z = case['z'][start:start+self.spec['evaluation_batch_size']]
            values.append(self.encoder.base.velocity_decoder(predict_flow(
                model.flow(self.encoder.base.dynamics, gate, a), z, horizons)))
        return torch.cat(values), detail

    @torch.no_grad()
    def validate_flow(self, model: ContextFlowAdapter, cases: list[dict]) -> tuple[float, list[dict]]:
        selected = selection_horizons(self.track)
        rows = []
        for case in cases:
            predicted, _ = self.predict_case(model, case, selected)
            for i, h in enumerate(selected):
                index = self.horizons.index(h)
                rows.append(dict(session_id=case['session_id'], context_seconds=case['context_seconds'],
                    horizon_ms=4*h, **physical_metrics(case['y'][:, index].cpu().numpy(),
                                                      predicted[:, i].cpu().numpy(), self.audit)))
        score = float(np.mean([r['mean_r2'] for r in rows]))
        if not np.isfinite(score):
            raise FloatingPointError('Nonfinite Context-F validation')
        return score, rows

    def fit_flow(self, kind: str, train: dict | None = None,
                 validation: list[dict] | None = None) -> ContextFlowAdapter:
        directory = self.output / 'models' / kind
        directory.mkdir(parents=True, exist_ok=True)
        path, last, marker = directory / 'best_checkpoint.pt', directory / 'last_checkpoint.pt', directory / 'completed.json'
        set_seed(stable_seed('phaseC1_CF_initialization', self.fold, self.seed, self.rank))
        model = ContextFlowAdapter(copy.deepcopy(self.basis), self.track, kind,
            self.flow_spec['context_width'], self.flow_spec['context_head_width']).to(self.device)
        contract = dict(adaptation=self.adaptation_contract, kind=kind)
        if marker.exists():
            old = read_json(marker)
            if old['contract'] != contract or old['checkpoint_sha256'] != digest(path):
                raise RuntimeError('Completed Context-F changed')
            restore(path, model, self.device)
            return model.eval()
        train = self.training_cases() if train is None else train
        validation = self.validation_cases() if validation is None else validation
        with torch.no_grad():
            model.diagnostic_scale.copy_(torch.stack([v['diagnostic_delta'] for v in train.values()])
                                         .square().mean(0).sqrt().clamp_min(.05))
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=self.spec['learning_rate'], weight_decay=self.spec['weight_decay'])
        best, stale, history, start_epoch = -float('inf'), 0, [], 0
        if last.exists():
            saved = restore(last, model, self.device)
            if saved['contract'] != contract:
                raise RuntimeError('Resumed Context-F changed')
            optimizer.load_state_dict(saved['optimizer'])
            best, stale, history, start_epoch = saved['best'], saved['stale'], saved['history'], saved['epoch']+1
            restore_rng(saved, self.device)
        frozen = {k: v.clone() for k, v in self.encoder.state_dict().items()}
        basis_state = {k: v.clone() for k, v in model.basis.state_dict().items()}
        for epoch in range(start_epoch, self.spec['epochs']):
            started, losses, matches, errors = time.perf_counter(), [], [], []
            rng = np.random.default_rng(stable_seed('phaseC1_F_training_order', self.fold, self.seed, epoch))
            for sid in rng.permutation(self.access.sessions('train')):
                sid = str(sid)
                for repeat in range(self.spec['episodes_per_session']):
                    seconds, context_repeat = training_schedule(self.fold, self.seed, epoch, sid, repeat)
                    case = train[sid, seconds, context_repeat]
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    gate, a = model.infer(case, self.reference_chunks)
                    predicted = self.encoder.base.velocity_decoder(predict_flow(
                        model.flow(self.encoder.base.dynamics, gate, a), case['z'], self.horizons))
                    indices = np.random.default_rng(stable_seed('phaseC1_F_function_bank_batch', self.fold,
                        self.seed, epoch, sid, repeat)).choice(len(self.bank),
                        min(len(self.bank), self.flow_spec['bank_matching_batch']), replace=False)
                    index = torch.as_tensor(indices, device=self.device)
                    matching = normalized_function_loss(model.basis, gate, a, self.bank[index],
                                                        self.targets[sid][index], self.function_scale)
                    loss = behavior_loss(predicted, case['y'], self.track) + self.flow_spec['function_matching_weight']*matching
                    loss = loss + self.flow_spec['coefficient_penalty'] * a.square().mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Nonfinite Context-F {kind} training loss')
                    loss.backward()
                    norm = nn.utils.clip_grad_norm_(parameters, self.spec['gradient_clip'])
                    if not torch.isfinite(norm):
                        raise FloatingPointError('Nonfinite Context-F gradients')
                    if any(p.grad is not None for p in self.encoder.parameters()):
                        raise AssertionError('Frozen E/F0/D0 received gradients')
                    optimizer.step()
                    losses.append(float(loss.detach())); matches.append(float(matching.detach()))
                    teacher = torch.as_tensor(self.teacher_coefficients[sid], device=self.device)
                    errors.append(float((a.detach()-teacher).square().mean().sqrt()))
            score, rows = self.validate_flow(model, validation)
            history.append(dict(epoch=epoch, loss=float(np.mean(losses)), function_loss=float(np.mean(matches)),
                coefficient_rmse_diagnostic=float(np.mean(errors)), validation_r2=score, seconds=time.perf_counter()-started))
            if score > best+1e-6:
                best, stale = score, 0
                checkpoint(path, model, contract=contract, epoch=epoch, validation_r2=score, at=timestamp())
                write_csv(directory / 'best_validation.csv', rows)
            else:
                stale += 1
            checkpoint(last, model, contract=contract, epoch=epoch, history=history, best=best, stale=stale,
                optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            write_json(directory / 'history.json', history)
            print(f'{self.fold} {self.track} seed={self.seed} CF={kind} epoch={epoch} val={score:.5f} '
                  f'best={best:.5f} stale={stale}', flush=True)
            if stale >= self.spec['patience']:
                break
        if not all(torch.equal(v, self.encoder.state_dict()[k]) for k, v in frozen.items()):
            raise AssertionError('Frozen encoder or source changed')
        if not all(torch.equal(v, model.basis.state_dict()[k]) for k, v in basis_state.items()):
            raise AssertionError('Frozen callable basis changed')
        restore(path, model, self.device)
        write_json(marker, dict(status='completed', at=timestamp(), contract=contract,
            checkpoint_sha256=digest(path), best_validation_r2=best, epochs=len(history),
            offline_seconds=sum(r['seconds'] for r in history), E_and_basis_frozen=True,
            learned_F_parameters=sum(p.numel() for p in parameters),
            callable_basis_parameters=sum(v.numel() for v in model.basis.buffers()),
            target_specific_F_outputs=0 if kind == 'shared' else self.rank+int(kind == 'gate'),
            current_active_F_outputs=0, function_matching_primary=True, coefficient_loss_used=False))
        return model.eval()

    @torch.no_grad()
    def evaluate_flows(self, models: dict[str, ContextFlowAdapter], *, role: str = 'fold_test') -> list[dict]:
        scope = 'development' if role == 'fold_test' else self.spec['retrospective_label']
        purpose = 'architecture_selection' if role == 'fold_test' else 'retrospective_evaluation'
        directory = self.output / ('evaluations' if role == 'fold_test' else 'retrospective')
        directory.mkdir(parents=True, exist_ok=True)
        model_hashes = {kind: digest(self.output / 'models' / kind / 'best_checkpoint.pt') for kind in models}
        model_hashes['E'] = digest(self.e_checkpoint)
        rows = []
        horizons = [0, 16, 32, 48, 64, 96]
        for sid in self.access.sessions(role):
            for seconds in (60, 30):
                for style in ('first', 'random'):
                    for repeat in range(1 if style == 'first' else 3):
                        label = f'{sid}_{seconds}_{style}_{repeat}'
                        path, metadata = directory / f'{label}.npz', directory / f'{label}.json'
                        if metadata.exists():
                            record = read_json(metadata)
                            if record['model_hashes'] != model_hashes or record['sha256'] != digest(path):
                                raise RuntimeError('Saved flow evaluation changed')
                            rows.extend(record['rows']); continue
                        case = self.case(sid, purpose, 'test', seconds,
                            stable_seed('phaseC1_evaluation', self.fold, sid, seconds, style, repeat),
                            style, label, evaluation=True)
                        predictions = {}
                        details = {}
                        identity, f0 = [], []
                        for start in range(0, len(case['z']), self.spec['evaluation_batch_size']):
                            z = case['z'][start:start+self.spec['evaluation_batch_size']]
                            identity.append(self.encoder.base.velocity_decoder(z)[:, None].expand(-1, len(horizons), -1))
                            f0.append(self.encoder.base.velocity_decoder(predict_flow(self.encoder.base.dynamics, z, horizons)))
                        predictions['identity'] = torch.cat(identity)
                        predictions['F0'] = torch.cat(f0)
                        for kind, model in models.items():
                            predictions[kind], details[kind] = self.predict_case(model, case, horizons)
                        for prediction in predictions.values():
                            if not torch.isfinite(prediction).all():
                                raise FloatingPointError('Nonfinite future rollout')
                            torch.testing.assert_close(prediction[:, 0], predictions['identity'][:, 0], rtol=1e-6, atol=1e-6)
                        if role == 'fold_test':
                            old = self.root / self.fold / 'partB' / 'evaluations_current' / self.e_arm['id'] / f'seed{self.seed}' / f'{label}.npz'
                            with np.load(old, allow_pickle=False) as value:
                                np.testing.assert_array_equal(value['query_origins'], case['query_origins'])
                                np.testing.assert_array_equal(value['context_intervals'], case['context_intervals'])
                                np.testing.assert_allclose(value['truth'][:, 0], case['y'][:, 0].cpu().numpy(), rtol=0, atol=0)
                                np.testing.assert_allclose(value['predictions'][:, 0], predictions['identity'][:, 0].cpu().numpy(), rtol=1e-6, atol=1e-6)
                        truth = case['y'].cpu().numpy()
                        local = []
                        for kind, prediction in predictions.items():
                            for i, h in enumerate(horizons):
                                local.append(dict(fold_id=self.fold, track=self.track, seed=self.seed, session_id=sid,
                                    method=f'E_v2_{kind}', K=self.rank, context_seconds=seconds, context_style=style,
                                    repeat=repeat, horizon_ms=4*h, evaluation_scope=scope,
                                    adaptation_horizon_used=h in self.horizons,
                                    **physical_metrics(truth[:, i], prediction[:, i].cpu().numpy(), self.audit)))
                        np.savez_compressed(path, truth=truth, query_origins=case['query_origins'],
                            context_intervals=case['context_intervals'], horizons_ms=np.asarray(horizons)*4,
                            **{f'predictions_{k}': v.cpu().numpy() for k, v in predictions.items()})
                        write_json(metadata, dict(sha256=digest(path), model_hashes=model_hashes, rows=local,
                            inference=details, at=timestamp(), E_context_and_F_diagnostic_seconds=case['E_context_and_F_diagnostic_seconds'],
                            E_current_matches_PartB=role == 'fold_test', pure_F_same_E_context_state_D=True))
                        rows.extend(local)
        write_csv(directory / 'metrics.csv', rows)
        return rows
