"""New no-F source training, guarded by the actual current-only AER selection."""
from __future__ import annotations

import copy
from src.body.utils import artifact_json as json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.body.data.odoherty_reaching import CausalWindowDataset, load_config
from src.body.data.reaching_phasec import SessionData, digest, read_json, write_json
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.models.reaching_phasec2_future import LatentDirectFutureSource
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_dynamics import _arm_dynamics, evaluate_current_only
from src.body.trainers.reaching_phasec import checkpoint, restore, restore_rng
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


SOURCE_CONFIG = Path('outputs/reaching/dynamics_controls/indy_20160411_02/M1/resolved_config.yaml')


def verify_resolved_future_config(config: dict, root: Path) -> None:
    resolved = root / 'resolved_part_c_config.json'
    protocol = read_json(root / 'PART_C_PROTOCOL_LOCK.json')
    if protocol['artifact_hashes'].get(str(resolved)) != digest(resolved):
        raise PermissionError('Resolved future configuration is not the locked artifact')
    normalized = json.loads(json.dumps(config, default=str))
    if normalized != read_json(resolved):
        raise PermissionError('Future configuration differs from the complete locked configuration, including inherited settings')


def require_future_selection(config: dict) -> tuple[Path, dict]:
    root = Path(config['outputs']['phaseC2_root']).resolve()
    protocol = read_json(root / 'PART_C_PROTOCOL_LOCK.json')
    assert protocol['status'] == 'locked'
    verify_hashes(protocol['artifact_hashes'])
    path = root / 'AER_SELECTION.json'
    if not path.exists():
        raise PermissionError('Formal PartC must wait for the completed current-only AER selection')
    verify_resolved_future_config(config, root)
    lock = read_json(path)
    if lock['status'] != 'locked' or lock['selection_horizon_ms'] != 0 or lock['fold_test_scores_used']:
        raise PermissionError('Invalid AER prerequisite for future experiments')
    verify_hashes(lock['artifact_hashes'])
    return root, lock


def initial_ldf(source_config: dict, seed: int, device: torch.device) -> tuple[LatentDirectFutureSource, dict]:
    set_seed(seed, bool(source_config['training'].get('deterministic', True)))
    spec = source_config['latent_model']
    original = LatentVelocityModel(96, projection_dim=spec['projection_dim'], hidden_dim=spec['hidden_dim'],
        latent_dim=spec['latent_dim'], num_layers=spec['num_layers'], dropout=spec['dropout'],
        dynamics=_arm_dynamics(source_config, 'm6_nonlinear_future', spec['latent_dim']))
    model = LatentDirectFutureSource(original, future_steps=96)
    for name, value in original.encoder.state_dict().items():
        assert torch.equal(value, model.encoder.state_dict()[name])
    for name, value in original.velocity_decoder.state_dict().items():
        assert torch.equal(value, model.velocity_decoder.state_dict()[name])
    assert sum(p.numel() for p in original.parameters()) == 33314
    assert sum(p.numel() for p in model.parameters()) == 35506
    return model.to(device), dict(seed=seed, initial_encoder_and_D0_equal_reconstructed_M6=True,
        pretrained_encoder_weights_copied=False, LDF_parameters=35506, M6_parameters=33314,
        source_loader_generator_seed=seed, dense_future_heads=96, current_head=1)


def fit_source(config: dict, seed: int, device: torch.device) -> Path:
    root, _ = require_future_selection(config)
    if device.type != 'cuda':
        raise RuntimeError('Formal LDF source fitting requires CUDA')
    source_config, _ = load_config(SOURCE_CONFIG)
    for name in ('latent_model', 'dynamics_defaults'):
        assert config[name] == source_config[name], f'Source {name} differs from audited formal M6'
    arm = source_config['ablation_arms']['m6_nonlinear_future']
    assert arm['train_rollout_steps'] == 96 and arm['lambda_future_velocity'] == 1
    directory = root / 'ldf_source' / f'seed{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    files = [SOURCE_CONFIG.resolve(), Path(__file__).resolve(),
             Path('src/body/models/reaching_phasec2_future.py').resolve(), root / 'PART_C_PROTOCOL_LOCK.json',
             root / 'AER_SELECTION.json', root / 'PHASEC2_PROVENANCE_AUDIT.json']
    contract = dict(seed=seed, source_session=config['phaseC1']['source_session'],
        source_model=source_config['latent_model'], future_horizons_ms=list(range(4, 385, 4)),
        current_weight=1., future_weight=1., explicit_F=False, latent_teacher_loss=False,
        selection_metric='validation_current_native_support',
        dependencies={str(path): digest(path) for path in files})
    path, last, marker = (directory / name for name in ('best_checkpoint.pt', 'last_checkpoint.pt', 'completed.json'))
    if marker.exists():
        record = read_json(marker)
        assert record['contract'] == contract and record['checkpoint_sha256'] == digest(path)
        return path
    local = copy.deepcopy(config)
    local['outputs']['phaseC_root'] = str(root)
    audit = read_json(Path(config['phaseC1']['old_phaseC_root']) / 'provenance_audit.json')
    data = SessionData(local, contract['source_session'], audit)
    spec = source_config['latent_model']
    dataset = CausalWindowDataset(data.aligned['train'], sequence_steps=100, future_steps=96,
                                  sample_step=spec['training_sample_stride'])
    index_path = directory / 'source_training_origins.npz'
    if index_path.exists():
        with np.load(index_path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['centers'], dataset.centers)
    else:
        with index_path.open('xb') as handle:
            np.savez_compressed(handle, centers=dataset.centers, source_session=np.asarray(data.session),
                                input_history_bins=np.asarray(100), future_steps=np.asarray(96))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=spec['batch_size'], shuffle=True, generator=generator,
                        num_workers=spec['num_workers'], pin_memory=True)
    model, initial = initial_ldf(source_config, seed, device)
    initial_path = directory / 'initial_checkpoint.pt'
    if not initial_path.exists():
        checkpoint(initial_path, model, initialization=initial, contract=contract, at=timestamp())
        write_json(directory / 'initial_pairing.json', initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec['learning_rate'], weight_decay=spec['weight_decay'])
    history, best, stale, start_epoch = [], -float('inf'), 0, 0
    if last.exists():
        saved = restore(last, model, device)
        assert saved['contract'] == contract
        optimizer.load_state_dict(saved['optimizer'])
        history, best, stale, start_epoch = saved['history'], saved['best'], saved['stale'], saved['epoch']+1
        generator.set_state(saved['loader_generator_state'].cpu())
        restore_rng(saved, device)
    for epoch in range(start_epoch, spec['epochs']):
        started, components = time.perf_counter(), []
        model.train()
        for batch in loader:
            raw, truth = batch['x'].to(device), batch['velocity'].to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(raw, current_index=99)
            current = F.mse_loss(output['current_velocity'], truth[:, 0])
            future = F.mse_loss(output['future_velocity'], truth[:, 1:])
            loss = current+future
            if not torch.isfinite(loss):
                raise FloatingPointError('LDF source loss diverged')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), spec['gradient_clip'])
            if not torch.isfinite(norm):
                raise FloatingPointError('LDF source gradient diverged')
            optimizer.step()
            components.append([float(current.detach()), float(future.detach())])
        validation = evaluate_current_only(model, data.aligned['validation'], data.stats, source_config, device)
        score = float(validation['mean_r2'])
        if not np.isfinite(score):
            raise FloatingPointError('Nonfinite LDF source current validation')
        means = np.mean(components, axis=0)
        history.append(dict(epoch=epoch+1, current_loss=float(means[0]), future_behavior_loss=float(means[1]),
            latent_teacher_loss_used=False, validation_current=validation, seconds=time.perf_counter()-started))
        metadata = dict(contract=contract, seed=seed, epoch=epoch, normalization=data.stats.to_json(), behavior_lag_ms=50.,
                        source_family='LDF', current_validation_r2=score)
        if score > best+1e-6:
            best, stale = score, 0
            checkpoint(path, model, **metadata)
        else:
            stale += 1
        checkpoint(last, model, **metadata, history=history, best=best, stale=stale,
            optimizer=optimizer.state_dict(), loader_generator_state=generator.get_state(),
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
        write_json(directory / 'history.json', history)
        print(f'LDF source seed={seed} epoch={epoch+1} current_val={score:.5f} best={best:.5f} stale={stale}', flush=True)
        if stale >= spec['patience']:
            break
    restore(path, model, device)
    write_json(marker, dict(status='completed', at=timestamp(), contract=contract, checkpoint_sha256=digest(path),
        best_current_validation_r2=best, epochs=len(history), offline_seconds=sum(r['seconds'] for r in history),
        initialization=initial, source_training_origins_sha256=digest(index_path),
        normalization=data.stats.to_json(), no_F=True, future_neural_inputs_used=False))
    return path
