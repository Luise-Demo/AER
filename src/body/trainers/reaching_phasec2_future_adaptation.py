"""Paired neural-only Shared/Context future adaptation after new callable bases."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

import copy
from pathlib import Path
import time
import numpy as np
import torch

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.models.reaching_context_adaptation import FunctionBasis, freeze
from src.body.models.reaching_phasec1_flow import behavior_loss, selection_horizons
from src.body.models.reaching_phasec2_future import AffineHeadBasis, NeuralFutureController
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec import checkpoint, restore, restore_rng, physical_metrics
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1_contextf import training_context_seed, training_schedule
from src.body.trainers.reaching_phasec2_future_basis import FutureBasisExperiment


class FutureAdaptationExperiment(FutureBasisExperiment):
    def __init__(self, config: dict, fold: str, seed: int, branch: str, track: str,
                 device: torch.device) -> None:
        super().__init__(config, fold, seed, branch, track, device)
        construction = read_json(self.output / 'BASIS_CONSTRUCTION_COMPLETED.json')
        assert construction['status'] == 'completed' and construction['contract'] == self.contract
        verify_hashes(construction['artifact_hashes'])
        self.k_lock_path = self.root / 'F_BASIS_MAIN_SELECTION.json'
        k_lock = read_json(self.k_lock_path)
        assert k_lock['status'] == 'locked' and k_lock['common_between_F_and_direct'] and not k_lock['cross_scores_used']
        verify_hashes(k_lock['artifact_hashes'])
        self.rank = k_lock['selected_K']
        path = self.output / f'basis_K{self.rank}.pt'
        saved = load_checkpoint(path, map_location=device, weights_only=False)
        state = saved['model_state']
        basis_class = FunctionBasis if branch == 'm6' else AffineHeadBasis
        self.basis = freeze(basis_class(state['mean'], state['basis']))
        self.teacher_coefficients = read_json(self.output / f'teacher_coefficients_K{self.rank}.json')
        bank_path = self.output / 'function_bank.npz'
        with np.load(bank_path, allow_pickle=False) as data:
            self.bank = torch.as_tensor(data['states'], device=device)
            self.function_scale = torch.as_tensor(data['function_scale'], device=device, dtype=torch.float32)
            self.targets = {str(sid): torch.as_tensor(value, device=device) for sid, value in zip(data['oracle_sessions'], data['corrections'])}
        assert set(self.targets) == set(self.access.sessions('train'))
        paths = [path, bank_path, self.k_lock_path, Path(__file__).resolve()]
        self.adaptation_contract = dict(construction=self.contract, K=self.rank,
            dependencies={str(path): digest(path) for path in paths}, controller='Cx_plus_relative_Cz_no_F_diagnostics')
        with torch.no_grad():
            p = self.encoder.infer(self.reference, self.reference)
            self.reference_chunks = [value.detach() for value in self.encoder.context_latents(self.reference, p)]

    @torch.no_grad()
    def case(self, sid: str, purpose: str, split: str, seconds: int, context_seed: int,
             style: str, label: str, *, evaluation: bool = False) -> dict:
        self.access.check(sid, purpose)
        directory = self.output / ('evaluation_cases' if evaluation else 'adaptation_cases')
        directory.mkdir(parents=True, exist_ok=True)
        path, marker = directory / f'{label}.pt', directory / f'{label}.json'
        horizons = [0, 16, 32, 48, 64, 96] if evaluation else self.horizons
        expected = dict(adaptation=self.adaptation_contract, session=sid, purpose=purpose, split=split,
            seconds=seconds, seed=context_seed, style=style, horizons=horizons, evaluation=evaluation)
        if marker.exists():
            record = read_json(marker)
            assert record['expected'] == expected and record['sha256'] == digest(path)
            return load_checkpoint(path, map_location=self.device, weights_only=False)
        case_started = time.perf_counter()
        data = self.data(sid, purpose)
        step = self.spec['evaluation_sample_step'] if evaluation else self.spec[
            'training_sample_step' if split == 'train' else 'validation_sample_step']
        context, origins = self.episode(data, seconds, context_seed, style, split, step,
            directory / 'indices' / f'{label}.npz', self.spec['query_batch_size'] if split == 'train' else None)
        torch.cuda.synchronize(); started = time.perf_counter()
        p = self.encoder.infer(self.reference, context)
        chunks = [value.detach() for value in self.encoder.context_latents(context, p)]
        torch.cuda.synchronize(); context_time = time.perf_counter()-started
        states, truth = [], []
        for start in range(0, len(origins), self.spec['evaluation_batch_size']):
            raw, y = data.query(split, origins[start:start+self.spec['evaluation_batch_size']], self.device)
            states.append(self.encoder.encode(raw[:, :100], p)[:, -1])
            truth.append(y[:, horizons])
        result = dict(session_id=sid, z=torch.cat(states), y=torch.cat(truth), chunks=chunks, cx=p.cx.detach(),
            query_origins=origins, context_intervals=context.intervals, horizons=horizons,
            context_seconds=seconds, context_style=style, context_seed=context_seed,
            E_inference_and_adapted_context_encoding_seconds=context_time,
            alpha_o=float(p.alpha_o), E_coefficients=p.a_e.cpu().tolist(), F_context_diagnostics_used=False)
        assert all(torch.isfinite(result[key]).all() for key in ('z', 'y', 'cx'))
        torch.save(result, path)
        write_json(marker, dict(expected=expected, sha256=digest(path), at=timestamp(),
            case_creation_wall_seconds=time.perf_counter()-case_started,
            creation_scope='new case including context/query encoding and serialization; excludes model construction'))
        return result

    def training_cases(self) -> dict:
        return {(sid, seconds, repeat): self.case(sid, 'training', 'train', seconds,
            training_context_seed(self.fold, sid, seconds, repeat), 'random', f'{sid}_{seconds}_random_{repeat}_train')
            for sid in self.access.sessions('train') for seconds in (30, 60)
            for repeat in range(self.flow_spec['cached_context_repeats'])}

    def validation_cases(self) -> list[dict]:
        return [self.case(sid, 'checkpoint_selection', 'validation', seconds,
            stable_seed('phaseC1_validation', self.fold, sid, seconds), 'first', f'{sid}_{seconds}_first_validation')
            for sid in self.access.sessions('validation') for seconds in (30, 60)]

    @torch.no_grad()
    def predict_case(self, model: NeuralFutureController, case: dict, horizons: list[int]) -> tuple[torch.Tensor, dict]:
        model.eval()
        torch.cuda.synchronize(); started = time.perf_counter()
        gate, coefficients = model.infer(case, self.reference_chunks)
        torch.cuda.synchronize()
        detail = dict(gate=float(gate), coefficients=coefficients.cpu().tolist(),
                      future_controller_inference_seconds=time.perf_counter()-started)
        values = []
        for start in range(0, len(case['z']), self.spec['evaluation_batch_size']):
            values.append(self.basis_prediction(model.basis, case['z'][start:start+self.spec['evaluation_batch_size']],
                                                coefficients, horizons, gate))
        return torch.cat(values), detail

    @torch.no_grad()
    def validate_controller(self, model: NeuralFutureController, cases: list[dict]) -> tuple[float, list[dict]]:
        horizons = selection_horizons(self.track)
        rows = []
        for case in cases:
            prediction, _ = self.predict_case(model, case, horizons)
            for i, horizon in enumerate(horizons):
                rows.append(dict(session_id=case['session_id'], context_seconds=case['context_seconds'], horizon_ms=4*horizon,
                    **physical_metrics(case['y'][:, self.horizons.index(horizon)].cpu().numpy(), prediction[:, i].cpu().numpy(), self.audit)))
        score = float(np.mean([row['mean_r2'] for row in rows]))
        if not np.isfinite(score):
            raise FloatingPointError('Nonfinite future controller validation')
        return score, rows

    def fit_controller(self, kind: str, train: dict | None = None, validation: list[dict] | None = None) -> NeuralFutureController:
        if kind == 'gate' and (self.branch != 'm6' or self.track != 'main'):
            raise ValueError('The gate ablation is registered only for main-track M6')
        directory = self.output / 'models' / kind
        directory.mkdir(parents=True, exist_ok=True)
        path, last, marker = (directory / name for name in ('best_checkpoint.pt', 'last_checkpoint.pt', 'completed.json'))
        set_seed(stable_seed('phaseC2_future_head', self.fold, self.seed, self.rank))
        model = NeuralFutureController(copy.deepcopy(self.basis), kind, self.flow_spec['context_width'],
                                       self.flow_spec['context_head_width']).to(self.device)
        contract = dict(adaptation=self.adaptation_contract, kind=kind)
        if marker.exists():
            old = read_json(marker)
            assert old['contract'] == contract and old['checkpoint_sha256'] == digest(path)
            restore(path, model, self.device)
            return model.eval()
        train = self.training_cases() if train is None else train
        validation = self.validation_cases() if validation is None else validation
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=self.spec['learning_rate'], weight_decay=self.spec['weight_decay'])
        best, stale, history, start_epoch = -float('inf'), 0, [], 0
        if last.exists():
            old = restore(last, model, self.device)
            assert old['contract'] == contract
            optimizer.load_state_dict(old['optimizer'])
            best, stale, history, start_epoch = old['best'], old['stale'], old['history'], old['epoch']+1
            restore_rng(old, self.device)
        frozen = {k: v.clone() for k, v in self.encoder.state_dict().items()}
        basis_state = {k: v.clone() for k, v in model.basis.state_dict().items()}
        for epoch in range(start_epoch, self.spec['epochs']):
            started, totals = time.perf_counter(), []
            order = np.random.default_rng(stable_seed('phaseC1_F_training_order', self.fold, self.seed, epoch))
            for sid in order.permutation(self.access.sessions('train')):
                sid = str(sid)
                for repeat in range(self.spec['episodes_per_session']):
                    seconds, draw = training_schedule(self.fold, self.seed, epoch, sid, repeat)
                    case = train[sid, seconds, draw]
                    model.train(); optimizer.zero_grad(set_to_none=True)
                    gate, coefficients = model.infer(case, self.reference_chunks)
                    prediction = self.basis_prediction(model.basis, case['z'], coefficients, self.horizons, gate)
                    indices = np.random.default_rng(stable_seed('phaseC1_F_function_bank_batch', self.fold, self.seed, epoch, sid, repeat)).choice(
                        len(self.bank), min(len(self.bank), self.flow_spec['bank_matching_batch']), replace=False)
                    index = torch.as_tensor(indices, device=self.device)
                    function = gate*self.basis_function(model.basis, self.bank[index], coefficients)
                    matching = (function-self.targets[sid][index]).square().mean()/self.function_scale.square().clamp_min(1e-8)
                    behavior = behavior_loss(prediction, case['y'], self.track)
                    loss = behavior+self.flow_spec['function_matching_weight']*matching+self.flow_spec['coefficient_penalty']*coefficients.square().mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Future controller loss diverged')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(parameters, self.spec['gradient_clip'])
                    assert torch.isfinite(norm) and all(p.grad is None for p in self.encoder.parameters())
                    optimizer.step()
                    teacher = torch.as_tensor(self.teacher_coefficients[sid], device=self.device)
                    totals.append([float(loss.detach()), float(behavior.detach()), float(matching.detach()),
                                   float((coefficients.detach()-teacher).square().mean().sqrt())])
            score, rows = self.validate_controller(model, validation)
            means = np.mean(totals, axis=0)
            history.append(dict(epoch=epoch, loss=float(means[0]), behavior_loss=float(means[1]),
                normalized_function_loss=float(means[2]), coefficient_rmse_diagnostic=float(means[3]),
                validation_r2=score, seconds=time.perf_counter()-started))
            if score > best+1e-6:
                best, stale = score, 0
                checkpoint(path, model, contract=contract, epoch=epoch, validation_r2=score)
                write_csv(directory / 'best_validation.csv', rows)
            else:
                stale += 1
            checkpoint(last, model, contract=contract, epoch=epoch, history=history, best=best, stale=stale,
                optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            write_json(directory / 'history.json', history)
            print(f'{self.fold} {self.branch}/{self.track} seed={self.seed} {kind} epoch={epoch} val={score:.5f} best={best:.5f}', flush=True)
            if stale >= self.spec['patience']:
                break
        assert all(torch.equal(value, self.encoder.state_dict()[key]) for key, value in frozen.items())
        assert all(torch.equal(value, model.basis.state_dict()[key]) for key, value in basis_state.items())
        restore(path, model, self.device)
        write_json(marker, dict(status='completed', at=timestamp(), contract=contract, checkpoint_sha256=digest(path),
            best_validation_r2=best, epochs=len(history), offline_seconds=sum(r['seconds'] for r in history),
            learned_future_parameters=sum(p.numel() for p in parameters), callable_basis_values=sum(v.numel() for v in model.basis.buffers()),
            target_specific_future_outputs=0 if kind == 'shared' else self.rank+int(kind == 'gate'),
            current_active_future_outputs=0, function_matching_primary=True, coefficient_teacher_loss_used=False,
            source_AER_and_basis_frozen=True, F_derived_context_diagnostics_used=False))
        return model.eval()

    @torch.no_grad()
    def evaluate(self, models: dict[str, NeuralFutureController], *, role: str = 'fold_test',
                 seconds_values: tuple[int, ...] = (60, 30), styles: tuple[str, ...] = ('first', 'random')) -> list[dict]:
        lock_path = self.root / ('FUTURE_MODEL_LOCK.json' if role == 'fold_test' else 'PHASEC2_FINAL_MODEL_LOCK.json')
        lock = read_json(lock_path)
        assert lock['status'] == 'locked'
        if role != 'fold_test' and self.fold != 'fold3':
            raise PermissionError('Retrospective uses only final-fold models')
        scope = 'development' if role == 'fold_test' else self.spec['retrospective_label']
        purpose = 'architecture_selection' if role == 'fold_test' else 'retrospective_evaluation'
        directory = self.output / ('evaluations' if role == 'fold_test' else 'retrospective')
        directory.mkdir(parents=True, exist_ok=True)
        model_hashes = {kind: digest(self.output / 'models' / kind / 'best_checkpoint.pt') for kind in models}
        for kind, checksum in model_hashes.items():
            path = self.output / 'models' / kind / 'best_checkpoint.pt'
            assert lock['checkpoint_hashes'][str(path)] == checksum
        model_hashes['AER'] = digest(self.e_checkpoint)
        horizons, rows = [0, 16, 32, 48, 64, 96], []
        mapping = ({'identity': 'm6_aer_identity', 'source': 'm6_aer_F0', 'shared': 'm6_aer_sharedF',
                    'context': 'm6_aer_contextF', 'gate': 'm6_aer_gatedF'} if self.branch == 'm6' else
                   {'source': 'ldf_aer_fixed', 'shared': 'ldf_aer_sharedHead', 'context': 'ldf_aer_contextHead'})
        for sid in self.access.sessions(role):
            for seconds in seconds_values:
                for style in styles:
                    for repeat in range(1 if style == 'first' else 3):
                        label = f'{sid}_{seconds}_{style}_{repeat}'
                        path, marker = directory / f'{label}.npz', directory / f'{label}.json'
                        if marker.exists():
                            record = read_json(marker)
                            assert record['model_hashes'] == model_hashes and record['sha256'] == digest(path)
                            rows.extend(record['rows']); continue
                        case = self.case(sid, purpose, 'test', seconds,
                            stable_seed('phaseC1_evaluation', self.fold, sid, seconds, style, repeat), style, label, evaluation=True)
                        parts, identity = [], []
                        for start in range(0, len(case['z']), self.spec['evaluation_batch_size']):
                            z = case['z'][start:start+self.spec['evaluation_batch_size']]
                            parts.append(self.source_prediction(z, horizons))
                            identity.append(self.encoder.base.velocity_decoder(z)[:, None].expand(-1, len(horizons), -1))
                        predictions, detail = {'source': torch.cat(parts)}, {}
                        current = torch.cat(identity)
                        if self.branch == 'm6':
                            predictions['identity'] = current
                        for kind, model in models.items():
                            predictions[kind], detail[kind] = self.predict_case(model, case, horizons)
                        local, arrays = [], dict(truth=case['y'].cpu().numpy(), query_origins=case['query_origins'],
                            context_intervals=case['context_intervals'], horizons_ms=np.asarray(horizons)*4)
                        for kind, prediction in predictions.items():
                            assert torch.isfinite(prediction).all()
                            torch.testing.assert_close(prediction[:, 0], current[:, 0], rtol=0, atol=0)
                            key = 'prediction_'+kind
                            arrays[key] = prediction.cpu().numpy()
                            future_outputs = 0 if kind in ('identity', 'source', 'shared') else self.rank+int(kind == 'gate')
                            for i, horizon in enumerate(horizons):
                                local.append(dict(fold_id=self.fold, session_id=sid, seed=self.seed, branch=self.branch, track=self.track,
                                    method=mapping[kind], K=self.rank, context_seconds=seconds, context_style=style, repeat=repeat,
                                    horizon_ms=horizon*4, evaluation_scope=scope, prediction_file=str(path), prediction_key=key,
                                    AER_method=self.e_arm['id'], AER_outputs=self.e_arm['dof'], extra_future_outputs=future_outputs,
                                    current_active_outputs=self.e_arm['dof'], future_active_outputs=self.e_arm['dof']+future_outputs,
                                    **physical_metrics(arrays['truth'][:, i], arrays[key][:, i], self.audit)))
                        with path.open('xb') as handle:
                            np.savez_compressed(handle, **arrays)
                        write_json(marker, dict(at=timestamp(), rows=local, model_hashes=model_hashes, sha256=digest(path),
                            future_controller_inference=detail, selection_lock_sha256=digest(lock_path),
                            case_sha256=digest(self.output / 'evaluation_cases' / f'{label}.pt'),
                            h0_preserved_bitwise=True, source_and_AER_frozen=True))
                        rows.extend(local)
        return rows
