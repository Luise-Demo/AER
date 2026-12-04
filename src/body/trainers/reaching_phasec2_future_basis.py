"""New behavior-only F/direct-head oracles and callable bases on frozen AER states."""
from __future__ import annotations

import copy
from pathlib import Path
import time
import numpy as np
import torch

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed, query_origins, save_episode
from src.body.models.reaching_context_adaptation import FunctionBasis, freeze, predict_flow
from src.body.models.reaching_phasec1_flow import behavior_loss, track_horizons
from src.body.models.reaching_phasec2_future import AffineHeadOracle, AffineHeadBasis
from src.body.trainers.reaching_phasec import checkpoint, restore, restore_rng, physical_metrics
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment, timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_aer import AERExperiment
from src.body.trainers.reaching_phasec2_ldf_adapter import LDFAdapterExperiment, selected_ldf_arm
from src.body.trainers.reaching_phasec2_ldf_source import require_future_selection


class FutureBasisExperiment(DevelopmentExperiment):
    def __init__(self, config: dict, fold: str, seed: int, branch: str, track: str,
                 device: torch.device) -> None:
        root, selection = require_future_selection(config)
        if device.type != 'cuda' or branch not in ('m6', 'ldf') or track not in ('main', 'cross'):
            raise ValueError('Formal future construction requires CUDA and a registered branch/track')
        super().__init__(config, fold, device)
        assert self.root == root
        self.seed, self.branch, self.track = seed, branch, track
        self.horizons = track_horizons(track)
        self.flow_spec = copy.deepcopy(config['phaseC1_partC'])
        assert self.flow_spec['teacher_state_weight'] == 0
        source = AERExperiment(config, fold, device) if branch == 'm6' else LDFAdapterExperiment(config, fold, device)
        self.e_arm = selection['selected_arms']['m6'] if branch == 'm6' else selected_ldf_arm(selection)
        self.e_checkpoint = source.output / 'models' / self.e_arm['id'] / f'seed{seed}/best_checkpoint.pt'
        if branch == 'm6':
            assert selection['checkpoint_hashes'][str(self.e_checkpoint)] == digest(self.e_checkpoint)
        else:
            assert read_json(self.e_checkpoint.parent / 'completed.json')['checkpoint_sha256'] == digest(self.e_checkpoint)
        self.encoder = source.model(self.e_arm, seed)
        restore(self.e_checkpoint, self.encoder, device)
        freeze(self.encoder)
        self.output = root / fold / 'partC' / f'{branch}_future' / track / f'seed{seed}'
        self.output.mkdir(parents=True, exist_ok=True)
        paths = [Path(__file__).resolve(), Path('src/body/models/reaching_phasec2_future.py').resolve(),
                 self.e_checkpoint, root / 'AER_SELECTION.json', root / 'PART_C_PROTOCOL_LOCK.json']
        self.ranks = [2, 4, 8]
        if track == 'cross' or seed != 0:
            k_path = root / 'F_BASIS_MAIN_SELECTION.json'
            selected = read_json(k_path)
            assert selected['status'] == 'locked' and not selected['cross_scores_used']
            verify_hashes(selected['artifact_hashes'])
            self.ranks = [selected['selected_K']]
            paths.append(k_path)
        self.contract = dict(fold=fold, seed=seed, branch=branch, track=track, horizons=self.horizons,
            flow_spec=self.flow_spec, phaseC1=self.spec, teacher_loss_used=False, basis_ranks=self.ranks,
            dependencies={str(path): digest(path) for path in paths})
        path = self.output / 'construction_contract.json'
        if path.exists():
            assert read_json(path) == self.contract
        else:
            write_json(path, self.contract)

    @torch.no_grad()
    def oracle_arrays(self, sid: str, purpose: str) -> dict:
        if purpose not in ('basis', 'checkpoint_selection'):
            raise PermissionError('Oracle labels are restricted to train/validation session roles')
        data = self.data(sid, purpose)
        directory = self.output / 'oracle_cache' / sid
        directory.mkdir(parents=True, exist_ok=True)
        seed = stable_seed('phaseC1_F_canonical', self.fold, sid)
        context = data.context(60, seed, 'random').to(self.device)
        p = self.encoder.infer(self.reference, context)
        result = {}
        splits = ('train', 'validation', 'test') if purpose == 'checkpoint_selection' else ('train', 'validation')
        for split in splits:
            path, marker = directory / f'{split}.npz', directory / f'{split}.json'
            expected = dict(contract=self.contract, session=sid, purpose=purpose, split=split)
            if marker.exists():
                record = read_json(marker)
                assert record['expected'] == expected and record['sha256'] == digest(path)
            else:
                cache_started = time.perf_counter()
                maximum = self.flow_spec['oracle_max_train_queries' if split == 'train' else 'oracle_max_validation_queries']
                _, origins = self.episode(data, 60, seed, 'random', split, self.flow_spec['oracle_sample_step'],
                                           directory / f'{split}_indices.npz', maximum)
                states, truth = [], []
                for start in range(0, len(origins), self.spec['evaluation_batch_size']):
                    raw, y = data.query(split, origins[start:start+self.spec['evaluation_batch_size']], self.device)
                    states.append(self.encoder.encode(raw[:, :100], p)[:, -1].cpu().numpy())
                    truth.append(y[:, self.horizons].cpu().numpy())
                with path.open('xb') as handle:
                    np.savez_compressed(handle, z=np.concatenate(states), y=np.concatenate(truth),
                                        origins=origins, context_intervals=context.intervals)
                write_json(marker, dict(expected=expected, sha256=digest(path), at=timestamp(),
                    future_neural_teacher_extracted=False, state_cache_creation_seconds=time.perf_counter()-cache_started,
                    creation_scope='query extraction/encoding/serialization; shared canonical context inference excluded'))
            with np.load(path, allow_pickle=False) as saved:
                result[split] = {key: torch.as_tensor(saved[key], device=self.device) for key in ('z', 'y')}
        return result

    def new_oracle(self):
        return (copy.deepcopy(self.encoder.base.dynamics).requires_grad_(True) if self.branch == 'm6' else
                AffineHeadOracle().to(self.device))

    def oracle_prediction(self, oracle, z: torch.Tensor) -> torch.Tensor:
        if self.branch == 'm6':
            return self.encoder.base.velocity_decoder(predict_flow(oracle, z, self.horizons))
        return oracle(self.encoder.base, z, self.horizons)

    def oracle_function(self, oracle, z: torch.Tensor) -> torch.Tensor:
        if self.branch == 'm6':
            return oracle(z)-self.encoder.base.dynamics(z)
        return self.encoder.base.velocity_correction(z, self.horizons, oracle.correction)

    def basis_function(self, basis, z: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        return basis(z, coefficients) if self.branch == 'm6' else basis.velocity(
            self.encoder.base, z, self.horizons, coefficients)

    def basis_prediction(self, basis, z: torch.Tensor, coefficients: torch.Tensor,
                         horizons: list[int], gate: torch.Tensor | float = 1.) -> torch.Tensor:
        if self.branch == 'm6':
            tensor = basis.mean+torch.einsum('k,kij->ij', coefficients, basis.basis)
            flow = lambda state: self.encoder.base.dynamics(state)+gate*(state@tensor[:-1]+tensor[-1])
            return self.decode_flow(flow, z, horizons)
        return self.encoder.base.future(z, horizons, gate*basis.tensor(coefficients))

    def decode_flow(self, flow, z: torch.Tensor, horizons: list[int]) -> torch.Tensor:
        predictions = {0: self.encoder.base.velocity_decoder(z)} if 0 in horizons else {}
        positive = [h for h in horizons if h > 0]
        if positive:
            value = self.encoder.base.velocity_decoder(predict_flow(flow, z, positive))
            predictions.update({h: value[:, i] for i, h in enumerate(positive)})
        return torch.stack([predictions[h] for h in horizons], 1)

    def source_prediction(self, z: torch.Tensor, horizons: list[int]) -> torch.Tensor:
        if self.branch == 'm6':
            return self.decode_flow(self.encoder.base.dynamics, z, horizons)
        return self.encoder.base.future(z, horizons)

    def fit_oracle(self, sid: str, arrays: dict):
        directory = self.output / 'oracles' / sid
        directory.mkdir(parents=True, exist_ok=True)
        path, last, marker = (directory / name for name in ('best_checkpoint.pt', 'last_checkpoint.pt', 'completed.json'))
        oracle = self.new_oracle()
        contract = dict(construction=self.contract, session=sid, arrays={split: digest(
            self.output / 'oracle_cache' / sid / f'{split}.npz') for split in ('train', 'validation')})
        if marker.exists():
            saved = read_json(marker)
            assert saved['contract'] == contract and saved['checkpoint_sha256'] == digest(path)
            restore(path, oracle, self.device)
            return freeze(oracle)
        optimizer = torch.optim.AdamW(oracle.parameters(), lr=self.spec['learning_rate'], weight_decay=self.spec['weight_decay'])
        with torch.no_grad():
            best = float(behavior_loss(self.oracle_prediction(oracle, arrays['validation']['z']), arrays['validation']['y'], self.track))
        history, stale, start_epoch = [], 0, 0
        if not np.isfinite(best):
            raise FloatingPointError('Nonfinite unadapted future oracle validation')
        if last.exists():
            saved = restore(last, oracle, self.device)
            assert saved['contract'] == contract
            optimizer.load_state_dict(saved['optimizer'])
            history, best, stale, start_epoch = saved['history'], saved['best'], saved['stale'], saved['epoch']+1
            restore_rng(saved, self.device)
        else:
            checkpoint(path, oracle, contract=contract, epoch=-1, validation_loss=best, initialization='unchanged_source_future')
        for epoch in range(start_epoch, self.flow_spec['oracle_epochs']):
            started, losses = time.perf_counter(), []
            order = np.random.default_rng(stable_seed('phaseC2_future_oracle', self.fold, self.seed, sid, epoch)).permutation(len(arrays['train']['z']))
            oracle.train()
            for start in range(0, len(order), self.spec['query_batch_size']):
                index = torch.as_tensor(order[start:start+self.spec['query_batch_size']], device=self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = behavior_loss(self.oracle_prediction(oracle, arrays['train']['z'][index]), arrays['train']['y'][index], self.track)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Future oracle loss diverged')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(oracle.parameters(), self.spec['gradient_clip'])
                assert torch.isfinite(norm) and all(p.grad is None for p in self.encoder.parameters())
                optimizer.step(); losses.append(float(loss.detach()))
            oracle.eval()
            with torch.no_grad():
                value = float(behavior_loss(self.oracle_prediction(oracle, arrays['validation']['z']), arrays['validation']['y'], self.track))
            if not np.isfinite(value):
                raise FloatingPointError('Future oracle validation diverged')
            history.append(dict(epoch=epoch, training_behavior_loss=float(np.mean(losses)), validation_behavior_loss=value,
                                latent_teacher_loss_used=False, seconds=time.perf_counter()-started))
            if value < best-1e-7:
                best, stale = value, 0
                checkpoint(path, oracle, contract=contract, epoch=epoch, validation_loss=best)
            else:
                stale += 1
            checkpoint(last, oracle, contract=contract, epoch=epoch, history=history, best=best, stale=stale,
                optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            write_json(directory / 'history.json', history)
            if epoch % 5 == 0 or stale >= self.flow_spec['oracle_patience']:
                print(f'{self.fold} {self.branch}/{self.track} seed={self.seed} oracle={sid} epoch={epoch} val={value:.6f}', flush=True)
            if stale >= self.flow_spec['oracle_patience']:
                break
        restore(path, oracle, self.device)
        write_json(marker, dict(status='completed', at=timestamp(), contract=contract, checkpoint_sha256=digest(path),
            best_validation_loss=best, epochs=len(history), offline_seconds=sum(r['seconds'] for r in history),
            oracle_parameters=sum(p.numel() for p in oracle.parameters()), source_encoder_frozen=True))
        return freeze(oracle)

    @torch.no_grad()
    def source_bank(self) -> tuple[torch.Tensor, np.ndarray]:
        data = self.data(self.spec['source_session'], 'basis')
        available = query_origins(len(data.aligned['train'].spikes), self.reference.intervals,
                                  step=self.flow_spec['oracle_sample_step'])
        origins = np.sort(np.random.default_rng(stable_seed('phaseC1_F_source_bank', self.fold, self.seed)).choice(
            available, self.flow_spec['bank_states_per_session'], replace=False))
        save_episode(self.output / 'source_bank_indices.npz', self.reference, origins, 'train', data.session)
        p = self.encoder.infer(self.reference, self.reference)
        raw, _ = data.query('train', origins, self.device)
        return self.encoder.encode(raw[:, :100], p)[:, -1], origins

    @torch.no_grad()
    def project_oracle(self, basis, oracle, bank: torch.Tensor) -> torch.Tensor:
        zero = bank.new_zeros(basis.rank)
        mean = self.basis_function(basis, bank, zero)
        columns = torch.stack([(self.basis_function(basis, bank, unit)-mean).flatten()
                                for unit in torch.eye(basis.rank, device=self.device)], 1)
        target = (self.oracle_function(oracle, bank)-mean).flatten()
        gram = columns.double().T@columns.double()+self.flow_spec['basis_ridge']*torch.eye(basis.rank, device=self.device, dtype=torch.double)
        return torch.linalg.solve(gram, columns.double().T@target.double()).float()

    def construct(self) -> dict:
        marker = self.output / 'BASIS_CONSTRUCTION_COMPLETED.json'
        if marker.exists():
            record = read_json(marker)
            assert record['contract'] == self.contract
            verify_hashes(record['artifact_hashes'])
            return record
        started = time.perf_counter()
        oracles, states, sessions, origins = {}, [], [], []
        count = self.flow_spec['bank_states_per_session']
        for sid in self.access.sessions('train'):
            arrays = self.oracle_arrays(sid, 'basis')
            oracles[sid] = self.fit_oracle(sid, arrays)
            index = np.random.default_rng(stable_seed('phaseC1_F_state_bank', self.fold, self.seed, sid)).choice(len(arrays['train']['z']), count, replace=False)
            states.append(arrays['train']['z'][index]); sessions.extend([sid]*count)
            with np.load(self.output / 'oracle_cache' / sid / 'train.npz', allow_pickle=False) as saved:
                origins.extend(saved['origins'][index].tolist())
        basis_started = time.perf_counter()
        source, source_origins = self.source_bank()
        states.append(source); sessions.extend([self.spec['source_session']]*count); origins.extend(source_origins.tolist())
        bank = torch.cat(states)
        with torch.no_grad():
            functions = torch.stack([self.oracle_function(oracle, bank) for oracle in oracles.values()])
            singular = torch.linalg.svdvals((functions-functions.mean(0)).double().flatten(1))
            energy = singular.square()
            rank90 = int((energy.cumsum(0)/energy.sum().clamp_min(1e-30) < .9).sum()+1) if float(energy.sum()) > 1e-30 else 0
            scale = functions.square().mean().sqrt().clamp_min(self.flow_spec['function_scale_floor'])
        bank_path = self.output / 'function_bank.npz'
        if bank_path.exists():
            with np.load(bank_path, allow_pickle=False) as saved:
                np.testing.assert_allclose(saved['states'], bank.cpu().numpy(), rtol=0, atol=0)
                np.testing.assert_allclose(saved['corrections'], functions.cpu().numpy(), rtol=0, atol=0)
        else:
            with bank_path.open('xb') as handle:
                np.savez_compressed(handle, states=bank.cpu().numpy(), state_sessions=np.asarray(sessions), state_origins=np.asarray(origins),
                    oracle_sessions=np.asarray(list(oracles)), corrections=functions.cpu().numpy(), function_scale=float(scale),
                    singular_values=singular.cpu().numpy())
        bases, details = {}, {}
        for rank in self.ranks:
            with torch.no_grad():
                if self.branch == 'm6':
                    basis, _, info = FunctionBasis.fit(bank, functions, rank, self.flow_spec['basis_ridge'])
                else:
                    basis, _, info = AffineHeadBasis.fit(self.encoder.base, bank,
                        torch.stack([oracle.correction for oracle in oracles.values()]), self.horizons, rank)
                coefficients = {sid: self.project_oracle(basis, oracle, bank).cpu().tolist() for sid, oracle in oracles.items()}
            bases[rank], details[rank] = freeze(basis), info
            checkpoint(self.output / f'basis_K{rank}.pt', basis, contract=self.contract, rank=rank, info=info,
                bank_sha256=digest(bank_path), function_rank90=rank90, old_basis_used=False)
            write_json(self.output / f'teacher_coefficients_K{rank}.json', coefficients)
        basis_seconds = time.perf_counter()-basis_started
        rows, reconstruction_seconds = [], 0.
        for sid in self.access.sessions('validation'):
            arrays = self.oracle_arrays(sid, 'checkpoint_selection')
            oracle = self.fit_oracle(sid, arrays)
            reconstruction_started = time.perf_counter()
            with torch.no_grad():
                z, truth = arrays['test']['z'], arrays['test']['y']
                source_prediction = self.source_prediction(z, self.horizons)
                oracle_prediction = self.oracle_prediction(oracle, z)
                target_function = self.oracle_function(oracle, z)
                for rank, basis in bases.items():
                    coefficients = self.project_oracle(basis, oracle, bank)
                    prediction = self.basis_prediction(basis, z, coefficients, self.horizons)
                    function_rmse = float((self.basis_function(basis, z, coefficients)-target_function).square().mean().sqrt())
                    path = self.output / 'reconstruction' / f'{sid}_K{rank}.npz'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.exists():
                        with np.load(path, allow_pickle=False) as saved:
                            np.testing.assert_allclose(saved['predictions'], prediction.cpu().numpy(), rtol=0, atol=0)
                    else:
                        with path.open('xb') as handle:
                            np.savez_compressed(handle, truth=truth.cpu().numpy(), predictions=prediction.cpu().numpy(),
                                source_predictions=source_prediction.cpu().numpy(), oracle_predictions=oracle_prediction.cpu().numpy(),
                                coefficients=coefficients.cpu().numpy(), horizons_ms=np.asarray(self.horizons)*4)
                    for i, horizon in enumerate(self.horizons):
                        y = truth[:, i].cpu().numpy()
                        source_r2 = physical_metrics(y, source_prediction[:, i].cpu().numpy(), self.audit)['mean_r2']
                        oracle_r2 = physical_metrics(y, oracle_prediction[:, i].cpu().numpy(), self.audit)['mean_r2']
                        current_r2 = physical_metrics(y, prediction[:, i].cpu().numpy(), self.audit)['mean_r2']
                        if not np.isfinite([source_r2, oracle_r2, current_r2, function_rmse]).all():
                            raise FloatingPointError('Nonfinite future callable reconstruction')
                        denominator = oracle_r2-source_r2
                        rows.append(dict(fold_id=self.fold, seed=self.seed, branch=self.branch, track=self.track, session_id=sid,
                            K=rank, horizon_ms=horizon*4, source_r2=source_r2, oracle_r2=oracle_r2, reconstructed_r2=current_r2,
                            recovery_denominator=denominator, recovery=(current_r2-source_r2)/denominator
                                if denominator > self.flow_spec['recovery_denominator_min'] else None,
                            held_validation_function_rmse=function_rmse, held_validation_oracle_rms=float(target_function.square().mean().sqrt()),
                            function_rank90=rank90, prediction_file=str(path), selection_scope='development_validation', **details[rank]))
            reconstruction_seconds += time.perf_counter()-reconstruction_started
        table = self.output / 'basis_reconstruction.csv'
        write_csv(table, rows)
        artifacts = [bank_path, table, self.output / 'construction_contract.json']
        artifacts.extend(self.output.glob('basis_K*.pt')); artifacts.extend(self.output.glob('teacher_coefficients_K*.json'))
        artifacts.extend((self.output / 'oracles').glob('*/best_checkpoint.pt')); artifacts.extend((self.output / 'reconstruction').glob('*.npz'))
        record = dict(status='completed', at=timestamp(), contract=self.contract, function_rank90=rank90,
            function_scale=float(scale), construction_wall_seconds=time.perf_counter()-started,
            basis_build_seconds=basis_seconds, held_validation_reconstruction_seconds=reconstruction_seconds,
            oracle_fit_cumulative_seconds=sum(read_json(path)['offline_seconds'] for path in (self.output / 'oracles').glob('*/completed.json')),
            oracle_state_cache_creation_seconds=sum(read_json(path)['state_cache_creation_seconds']
                for path in (self.output / 'oracle_cache').glob('*/*.json')),
            construction_wall_scope='final invocation; oracle histories preserve cumulative training across resume',
            basis_oracle_sessions=list(oracles), selection_oracle_sessions=self.access.sessions('validation'),
            artifact_hashes={str(path): digest(path) for path in artifacts}, old_meta_test_used=False, old_basis_used=False,
            teacher_state_loss_used=False)
        write_json(marker, record)
        print(f'C2 basis complete {self.fold}/{self.branch}/{self.track}/seed{self.seed}, rank90={rank90}', flush=True)
        return record
