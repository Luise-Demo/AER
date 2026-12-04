"""Rebuild callable F corrections only after the immutable current-only E lock."""
from __future__ import annotations

import copy
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed, query_origins, save_episode
from src.body.models.reaching_context_adaptation import FunctionBasis, freeze, predict_flow
from src.body.models.reaching_phasec1_flow import track_horizons, selection_horizons, oracle_loss
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec import checkpoint, restore, restore_rng, physical_metrics
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment
from src.body.trainers.reaching_phasec_basis import fit_coefficients


def verify_hashes(hashes: dict[str, str]) -> None:
    for filename, expected in hashes.items():
        if digest(Path(filename)) != expected:
            raise RuntimeError(f'Frozen artifact changed: {filename}')


def require_e_lock(root: Path) -> dict:
    lock = read_json(root / 'E_ADAPTER_V2_SELECTION.json')
    if (lock['status'] != 'locked' or lock['selection_horizon_ms'] != 0
            or lock['old_meta_test_used'] or lock['Loco_used'] or lock['D_adapter_in_primary']
            or not lock['decoder_diagnostics_completed_before_lock']):
        raise RuntimeError('A completed current-only E lock is required')
    if not (root / 'PART_B_REVIEW.md').exists():
        raise RuntimeError('Review Part B evidence before constructing F')
    verify_hashes(lock['artifact_hashes'])
    verify_hashes(lock['checkpoint_hashes'])
    for path in (root / 'canonical_encoder_latents').glob('*/validation.json'):
        if not read_json(path)['ok']:
            raise RuntimeError(f'Invalid representation bundle: {path}')
    return lock


class FlowBasisExperiment(EncoderExperiment):
    def __init__(self, config: dict, fold: str, seed: int, track: str,
                 device: torch.device) -> None:
        if device.type != 'cuda':
            raise RuntimeError('Formal F construction requires CUDA')
        super().__init__(config, fold, device)
        self.flow_spec = copy.deepcopy(config['phaseC1_partC'])
        self.seed, self.track = seed, track
        self.horizons = track_horizons(track)
        self.e_lock = require_e_lock(self.root)
        self.e_arm = self.e_lock['selected_arm']
        self.e_checkpoint = self.output / 'models' / self.e_arm['id'] / f'seed{seed}/best_checkpoint.pt'
        if self.e_lock['checkpoint_hashes'][str(self.e_checkpoint)] != digest(self.e_checkpoint):
            raise RuntimeError('Selected E checkpoint changed')
        self.encoder = self.model(self.e_arm, seed)
        restore(self.e_checkpoint, self.encoder, device)
        freeze(self.encoder)
        self.output = self.root / fold / 'partC' / track / f'seed{seed}'
        self.output.mkdir(parents=True, exist_ok=True)
        files = [Path(__file__).resolve(), Path('src/body/models/reaching_phasec1_flow.py').resolve(),
                 self.root / 'E_ADAPTER_V2_SELECTION.json', self.root / 'PART_B_REVIEW.md',
                 self.root / 'PART_C_EXECUTION_PROTOCOL.md', self.e_checkpoint]
        self.contract = dict(fold=fold, seed=seed, track=track, horizons_ms=[4*h for h in self.horizons],
            flow_spec=self.flow_spec, phaseC1=self.spec, dependencies={str(p): digest(p) for p in files})
        contract_path = self.output / 'construction_contract.json'
        if contract_path.exists() and read_json(contract_path) != self.contract:
            raise RuntimeError('F construction contract changed')
        if not contract_path.exists():
            write_json(contract_path, self.contract)

    @torch.no_grad()
    def oracle_arrays(self, sid: str, purpose: str) -> dict[str, dict[str, torch.Tensor]]:
        if purpose not in ('basis', 'checkpoint_selection'):
            raise PermissionError('F oracle arrays are train/basis or validation-selection only')
        data = self.data(sid, purpose)
        directory = self.output / 'oracle_cache' / sid
        directory.mkdir(parents=True, exist_ok=True)
        context_seed = stable_seed('phaseC1_F_canonical', self.fold, sid)
        context = data.context(60, context_seed, 'random').to(self.device)
        p = self.encoder.infer(self.reference, context)
        result = {}
        splits = ('train', 'validation', 'test') if purpose == 'checkpoint_selection' else ('train', 'validation')
        for split in splits:
            path, metadata = directory / f'{split}.npz', directory / f'{split}.json'
            expected = dict(contract=self.contract, session=sid, purpose=purpose, split=split)
            if metadata.exists():
                old = read_json(metadata)
                if old['expected'] != expected or old['sha256'] != digest(path):
                    raise RuntimeError('F oracle cache changed')
            else:
                maximum = (self.flow_spec['oracle_max_train_queries'] if split == 'train'
                           else self.flow_spec['oracle_max_validation_queries'])
                _, origins = self.episode(data, 60, context_seed, 'random', split,
                    self.flow_spec['oracle_sample_step'], directory / f'{split}_indices.npz', maximum)
                values = {key: [] for key in ('z', 'teacher', 'y')}
                for start in range(0, len(origins), self.spec['evaluation_batch_size']):
                    x, y = data.query(split, origins[start:start+self.spec['evaluation_batch_size']], self.device)
                    values['z'].append(self.encoder.encode(x[:, :100], p)[:, -1].cpu().numpy())
                    teacher = torch.stack([self.encoder.encode(x[:, h:h+100], p)[:, -1]
                                           for h in self.horizons], 1)
                    values['teacher'].append(teacher.cpu().numpy())
                    values['y'].append(y[:, self.horizons].cpu().numpy())
                with path.open('wb') as handle:
                    np.savez_compressed(handle, origins=origins, context_intervals=context.intervals,
                                        **{k: np.concatenate(v) for k, v in values.items()})
                write_json(metadata, dict(expected=expected, sha256=digest(path), at=timestamp()))
            with np.load(path, allow_pickle=False) as saved:
                result[split] = {k: torch.as_tensor(saved[k], device=self.device)
                                 for k in ('z', 'teacher', 'y')}
        return result

    def fit_oracle(self, sid: str, arrays: dict) -> nn.Module:
        directory = self.output / 'oracles' / sid
        directory.mkdir(parents=True, exist_ok=True)
        path, last, marker = directory / 'best_checkpoint.pt', directory / 'last_checkpoint.pt', directory / 'completed.json'
        flow = copy.deepcopy(self.encoder.base.dynamics).requires_grad_(True)
        contract = dict(construction=self.contract, session=sid,
            arrays={split: digest(self.output / 'oracle_cache' / sid / f'{split}.npz')
                    for split in ('train', 'validation')})
        if marker.exists():
            record = read_json(marker)
            if record['contract'] != contract or record['checkpoint_sha256'] != digest(path):
                raise RuntimeError('F oracle contract changed')
            restore(path, flow, self.device)
            return freeze(flow)
        optimizer = torch.optim.AdamW(flow.parameters(), lr=self.spec['learning_rate'],
                                       weight_decay=self.spec['weight_decay'])
        start_epoch, stale, history = 0, 0, []
        with torch.no_grad():
            best = float(oracle_loss(flow, self.encoder.base.velocity_decoder, arrays['validation'],
                                     self.track, self.flow_spec['teacher_state_weight']))
        if not np.isfinite(best):
            raise FloatingPointError('F0 initialization is nonfinite')
        if last.exists():
            saved = restore(last, flow, self.device)
            if saved['contract'] != contract:
                raise RuntimeError('Resumed F oracle contract changed')
            optimizer.load_state_dict(saved['optimizer'])
            best, stale, history, start_epoch = saved['best'], saved['stale'], saved['history'], saved['epoch']+1
            restore_rng(saved, self.device)
        else:
            checkpoint(path, flow, contract=contract, epoch=-1, validation_loss=best,
                       initialization='unchanged_F0', at=timestamp())
        for epoch in range(start_epoch, self.flow_spec['oracle_epochs']):
            started, losses = time.perf_counter(), []
            ix = np.random.default_rng(stable_seed('phaseC1_F_oracle', self.fold, self.seed, sid, epoch)).permutation(len(arrays['train']['z']))
            flow.train()
            for start in range(0, len(ix), self.spec['query_batch_size']):
                indices = torch.as_tensor(ix[start:start+self.spec['query_batch_size']], device=self.device)
                batch = {k: v[indices] for k, v in arrays['train'].items()}
                optimizer.zero_grad(set_to_none=True)
                loss = oracle_loss(flow, self.encoder.base.velocity_decoder, batch,
                                   self.track, self.flow_spec['teacher_state_weight'])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'F oracle diverged: {sid}')
                loss.backward()
                if any(p.grad is not None for p in self.encoder.parameters()):
                    raise AssertionError('Frozen E/F0/D0 received gradients')
                norm = nn.utils.clip_grad_norm_(flow.parameters(), self.spec['gradient_clip'])
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite oracle gradient')
                optimizer.step(); losses.append(float(loss.detach()))
            flow.eval()
            with torch.no_grad():
                value = float(oracle_loss(flow, self.encoder.base.velocity_decoder, arrays['validation'],
                                         self.track, self.flow_spec['teacher_state_weight']))
            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite oracle validation')
            history.append(dict(epoch=epoch, training_loss=float(np.mean(losses)),
                                validation_loss=value, seconds=time.perf_counter()-started))
            if value < best - 1e-7:
                best, stale = value, 0
                checkpoint(path, flow, contract=contract, epoch=epoch, validation_loss=best, at=timestamp())
            else:
                stale += 1
            checkpoint(last, flow, contract=contract, epoch=epoch, history=history, best=best, stale=stale,
                       optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            write_json(directory / 'history.json', history)
            if epoch % 5 == 0 or stale >= self.flow_spec['oracle_patience']:
                print(f'{self.fold} {self.track} seed={self.seed} oracle={sid} epoch={epoch} '
                      f'val={value:.6f} best={best:.6f} stale={stale}', flush=True)
            if stale >= self.flow_spec['oracle_patience']:
                break
        restore(path, flow, self.device)
        write_json(marker, dict(status='completed', contract=contract, checkpoint_sha256=digest(path),
            best_validation_loss=best, offline_seconds=sum(r['seconds'] for r in history),
            epochs=len(history), at=timestamp()))
        return freeze(flow)

    @torch.no_grad()
    def source_bank(self) -> tuple[torch.Tensor, np.ndarray]:
        data = self.data(self.spec['source_session'], 'basis')
        available = query_origins(len(data.aligned['train'].spikes), self.reference.intervals,
                                  step=self.flow_spec['oracle_sample_step'])
        origins = np.sort(np.random.default_rng(stable_seed('phaseC1_F_source_bank', self.fold, self.seed)).choice(
            available, self.flow_spec['bank_states_per_session'], replace=False))
        save_episode(self.output / 'source_bank_indices.npz', self.reference, origins, 'train', data.session)
        p = self.encoder.infer(self.reference, self.reference)
        x, _ = data.query('train', origins, self.device)
        return self.encoder.encode(x[:, :100], p)[:, -1], origins

    def construct(self) -> dict:
        marker = self.output / 'BASIS_CONSTRUCTION_COMPLETED.json'
        if marker.exists():
            record = read_json(marker)
            if record['contract'] != self.contract:
                raise RuntimeError('Completed basis contract changed')
            verify_hashes(record['artifact_hashes'])
            return record
        started = time.perf_counter()
        flows, banks, bank_sessions, bank_origins = {}, [], [], []
        count = self.flow_spec['bank_states_per_session']
        for sid in self.access.sessions('train'):
            arrays = self.oracle_arrays(sid, 'basis')
            flows[sid] = self.fit_oracle(sid, arrays)
            indices = np.random.default_rng(stable_seed('phaseC1_F_state_bank', self.fold, self.seed, sid)).choice(
                len(arrays['train']['z']), count, replace=False)
            banks.append(arrays['train']['z'][indices]); bank_sessions.extend([sid]*count)
            with np.load(self.output / 'oracle_cache' / sid / 'train.npz') as saved:
                bank_origins.extend(saved['origins'][indices].tolist())
        source, origins = self.source_bank()
        banks.append(source); bank_sessions.extend([self.spec['source_session']]*count)
        bank_origins.extend(origins.tolist())
        bank = torch.cat(banks)
        with torch.no_grad():
            base_values = self.encoder.base.dynamics(bank)
            corrections = torch.stack([flow(bank)-base_values for flow in flows.values()])
            singular = torch.linalg.svdvals((corrections-corrections.mean(0)).double().flatten(1))
            energy = singular.square(); cumulative = energy.cumsum(0) / energy.sum().clamp_min(1e-30)
            rank90 = int((cumulative < .9).sum()+1) if float(energy.sum()) > 1e-30 else 0
            scale = corrections.square().mean().sqrt().clamp_min(self.flow_spec['function_scale_floor'])
        path = self.output / 'function_bank.npz'
        with path.open('wb') as handle:
            np.savez_compressed(handle, states=bank.cpu().numpy(), state_sessions=np.asarray(bank_sessions),
                state_origins=np.asarray(bank_origins), oracle_sessions=np.asarray(list(flows)),
                corrections=corrections.cpu().numpy(), function_scale=float(scale), singular_values=singular.cpu().numpy())
        bases, info = {}, {}
        for k in self.flow_spec['ranks']:
            with torch.no_grad():
                basis, _, details = FunctionBasis.fit(bank, corrections, k, self.flow_spec['basis_ridge'])
                coefficients = {sid: fit_coefficients(basis, flow, self.encoder.base.dynamics, bank).cpu().tolist()
                                for sid, flow in flows.items()}
            bases[k], info[k] = basis, details
            checkpoint(self.output / f'basis_K{k}.pt', basis, contract=self.contract, rank=k, info=details,
                bank_sha256=digest(path), oracle_sessions=list(flows), state_sessions=sorted(set(bank_sessions)),
                function_rank90=rank90, old_basis_used=False, at=timestamp())
            write_json(self.output / f'teacher_coefficients_K{k}.json', coefficients)
        rows = []
        for sid in self.access.sessions('validation'):
            arrays = self.oracle_arrays(sid, 'checkpoint_selection')
            oracle = self.fit_oracle(sid, arrays)
            with torch.no_grad():
                z, truth = arrays['test']['z'], arrays['test']['y']
                base_pred = self.encoder.base.velocity_decoder(predict_flow(self.encoder.base.dynamics, z, self.horizons))
                oracle_pred = self.encoder.base.velocity_decoder(predict_flow(oracle, z, self.horizons))
                held_correction = oracle(z)-self.encoder.base.dynamics(z)
                for k, basis in bases.items():
                    a = fit_coefficients(basis, oracle, self.encoder.base.dynamics, bank)
                    predicted = self.encoder.base.velocity_decoder(predict_flow(
                        lambda value: self.encoder.base.dynamics(value)+basis(value, a), z, self.horizons))
                    rmse = float((basis(z, a)-held_correction).square().mean().sqrt())
                    target_rms = float(held_correction.square().mean().sqrt())
                    prediction_path = self.output / 'reconstruction' / f'{sid}_K{k}.npz'
                    prediction_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(prediction_path, truth=truth.cpu().numpy(), predictions=predicted.cpu().numpy(),
                        f0_predictions=base_pred.cpu().numpy(), oracle_predictions=oracle_pred.cpu().numpy(),
                        horizons_ms=np.asarray(self.horizons)*4, coefficients=a.cpu().numpy())
                    for i, h in enumerate(self.horizons):
                        y = truth[:, i].cpu().numpy()
                        b = physical_metrics(y, base_pred[:, i].cpu().numpy(), self.audit)['mean_r2']
                        o = physical_metrics(y, oracle_pred[:, i].cpu().numpy(), self.audit)['mean_r2']
                        actual = physical_metrics(y, predicted[:, i].cpu().numpy(), self.audit)['mean_r2']
                        if not np.isfinite([b, o, actual, rmse]).all():
                            raise FloatingPointError('Nonfinite callable reconstruction')
                        denominator = o-b
                        rows.append(dict(fold_id=self.fold, track=self.track, seed=self.seed, session_id=sid,
                            K=k, horizon_ms=4*h, source_r2=b, oracle_r2=o, reconstructed_r2=actual,
                            recovery_denominator=denominator, recovery=(actual-b)/denominator
                                if denominator > self.flow_spec['recovery_denominator_min'] else None,
                            held_validation_function_rmse=rmse, held_validation_oracle_rms=target_rms,
                            function_rank90=rank90, prediction_file=str(prediction_path),
                            selection_eligible=h in selection_horizons(self.track), **info[k]))
        write_csv(self.output / 'F_basis_reconstruction.csv', rows)
        artifacts = [path, self.output / 'F_basis_reconstruction.csv', self.output / 'construction_contract.json']
        artifacts += list(self.output.glob('basis_K*.pt')) + list(self.output.glob('teacher_coefficients_K*.json'))
        artifacts += list((self.output / 'oracles').glob('*/best_checkpoint.pt'))
        artifacts += list((self.output / 'reconstruction').glob('*.npz'))
        record = dict(status='completed', contract=self.contract, at=timestamp(),
            artifact_hashes={str(p): digest(p) for p in artifacts}, function_rank90=rank90,
            construction_wall_seconds=time.perf_counter()-started, function_scale=float(scale),
            basis_oracle_sessions=list(flows), selection_oracle_sessions=self.access.sessions('validation'),
            old_meta_test_used=False, old_basis_used=False)
        write_json(marker, record)
        print(f'BASIS COMPLETE {self.fold} {self.track} seed={self.seed} rank90={rank90}', flush=True)
        return record


def select_rank(rows: list[dict], track: str, tolerance: float) -> tuple[int, dict[int, float]]:
    selected_horizons = {4*h for h in selection_horizons(track)}
    relevant = [r for r in rows if r['track'] == track and int(r['seed']) == 0
                and int(r['horizon_ms']) in selected_horizons]
    scores = {}
    expected_sessions = None
    for k in (2, 4, 8):
        groups = {}
        for row in relevant:
            if int(row['K']) == k:
                groups.setdefault((row['fold_id'], row['session_id']), []).append(float(row['reconstructed_r2']))
        if not groups or any(len(v) != len(selected_horizons) for v in groups.values()):
            raise ValueError('K selection needs complete horizon/session cells')
        if expected_sessions is None:
            expected_sessions = set(groups)
        if set(groups) != expected_sessions:
            raise ValueError('Unpaired K selection sessions')
        scores[k] = float(np.mean([np.mean(v) for v in groups.values()]))
    if not np.isfinite(list(scores.values())).all():
        raise ValueError('Nonfinite K score')
    return min(k for k, value in scores.items() if max(scores.values())-value <= tolerance), scores
