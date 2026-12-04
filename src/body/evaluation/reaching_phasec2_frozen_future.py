"""New C.2 frozen-path predictions and prespecified duration sensitivity."""
from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import torch

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.models.reaching_context_adaptation import freeze, predict_flow
from src.body.trainers.reaching_phasec import restore, physical_metrics
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_e1 import MatchedE1Experiment, e1_arm
from src.body.trainers.reaching_phasec2_aer import AERExperiment
from src.body.trainers.reaching_phasec2_ldf_adapter import LDFAdapterExperiment, selected_ldf_arm
from src.body.trainers.reaching_phasec2_ldf_source import require_future_selection


@torch.no_grad()
def predict_frozen_paths(exp, model, data, context, origins: np.ndarray,
                         horizons: list[int], branch: str) -> tuple[dict, dict]:
    model.eval()
    torch.cuda.synchronize(); started = time.perf_counter()
    parameters = model.infer(exp.reference, context)
    torch.cuda.synchronize()
    detail = dict(context_inference_seconds=time.perf_counter()-started)
    truth, identity, source = [], [], []
    positive = [h for h in horizons if h > 0]
    for start in range(0, len(origins), exp.spec['evaluation_batch_size']):
        raw, y = data.query('test', origins[start:start+exp.spec['evaluation_batch_size']], exp.device)
        z = model.encode(raw[:, :100], parameters)[:, -1]
        current = model.base.velocity_decoder(z)
        value = current[:, None].expand(-1, len(horizons), -1)
        identity.append(value.cpu().numpy())
        if branch == 'm6':
            predictions = {0: current}
            if positive:
                future = model.base.velocity_decoder(predict_flow(model.base.dynamics, z, positive))
                predictions.update({h: future[:, i] for i, h in enumerate(positive)})
            value = torch.stack([predictions[h] for h in horizons], 1)
        elif branch == 'ldf':
            value = model.base.future(z, horizons)
        torch.testing.assert_close(value[:, 0], current, rtol=0, atol=0)
        source.append(value.cpu().numpy()); truth.append(y[:, horizons].cpu().numpy())
    arrays = dict(truth=np.concatenate(truth), prediction_identity=np.concatenate(identity),
                  prediction_source=np.concatenate(source), horizons_ms=np.asarray(horizons)*4,
                  query_origins=origins, context_intervals=context.intervals)
    assert all(np.isfinite(arrays[key]).all() for key in ('truth', 'prediction_identity', 'prediction_source'))
    return arrays, detail


def run(config: dict, *, role: str = 'fold_test', sensitivity: bool = False) -> list[dict]:
    root, selection = require_future_selection(config)
    if not torch.cuda.is_available():
        raise RuntimeError('Formal frozen-path predictions require CUDA')
    device = torch.device('cuda')
    lock_path = root / ('FUTURE_MODEL_LOCK.json' if role == 'fold_test' else 'PHASEC2_FINAL_MODEL_LOCK.json')
    lock = read_json(lock_path)
    assert lock['status'] == 'locked'
    verify_hashes(lock['artifact_hashes']); verify_hashes(lock['checkpoint_hashes'])
    if role not in ('fold_test', 'retrospective_reserved'):
        raise ValueError('Unregistered evaluation role')
    folds = ('fold1', 'fold2', 'fold3') if role == 'fold_test' else ('fold3',)
    seconds_values, styles = ((5, 15, 120), ('first',)) if sensitivity else ((60, 30), ('first', 'random'))
    scope = 'development' if role == 'fold_test' else config['phaseC1']['retrospective_label']
    purpose = 'architecture_selection' if role == 'fold_test' else 'retrospective_evaluation'
    tag = ('duration_sensitivity' if sensitivity else 'frozen_future')+('' if role == 'fold_test' else '_retrospective')
    rows, hashes = [], {}
    for fold in folds:
        for family in ('e1', 'aer', 'ldf'):
            exp = (MatchedE1Experiment if family == 'e1' else AERExperiment if family == 'aer' else LDFAdapterExperiment)(config, fold, device)
            arms = ([e1_arm(branch) for branch in ('m3', 'm6')] if family == 'e1' else
                    list(selection['selected_arms'].values()) if family == 'aer' else [selected_ldf_arm(selection)])
            # Retrospective includes the preregistered 24-output current control.
            if role != 'fold_test' and family == 'aer':
                arms += list(selection['high_capacity_arms'].values())
            for arm in arms:
                branch = arm['base']
                for seed in (0, 1, 2):
                    checkpoint = exp.output / 'models' / arm['id'] / f'seed{seed}/best_checkpoint.pt'
                    completed = read_json(checkpoint.parent / 'completed.json')
                    assert digest(checkpoint) == completed['checkpoint_sha256']
                    if role != 'fold_test':
                        assert lock['checkpoint_hashes'][str(checkpoint)] == digest(checkpoint)
                    model = exp.model(arm, seed)
                    restore(checkpoint, model, device); freeze(model)
                    output = root / fold / 'partC' / tag / arm['id'] / f'seed{seed}'
                    output.mkdir(parents=True, exist_ok=True)
                    contract = dict(checkpoint_sha256=digest(checkpoint), lock_sha256=digest(lock_path),
                        implementation_sha256=digest(Path(__file__)), role=role, sensitivity=sensitivity)
                    for sid in exp.access.sessions(role):
                        data = exp.data(sid, purpose)
                        for seconds in seconds_values:
                            for style in styles:
                                for repeat in range(1 if style == 'first' else 3):
                                    label = f'{sid}_{seconds}_{style}_{repeat}'
                                    path, marker = output / f'{label}.npz', output / f'{label}.json'
                                    if marker.exists():
                                        saved = read_json(marker)
                                        assert saved['contract'] == contract and saved['sha256'] == digest(path)
                                        rows.extend(saved['rows']); hashes[str(path)] = digest(path)
                                        continue
                                    context, origins = exp.episode(data, seconds,
                                        stable_seed('phaseC1_evaluation', fold, sid, seconds, style, repeat), style,
                                        'test', exp.spec['evaluation_sample_step'], output / 'indices' / f'{label}.npz')
                                    is_upper = arm['dof'] == 24
                                    needs_future = (family, branch) in (('e1', 'm6'), ('aer', 'm3')) and not is_upper
                                    horizons = [0, 16, 32, 48, 64, 96] if needs_future else [0]
                                    arrays, timing = predict_frozen_paths(exp, model, data, context, origins, horizons, branch)
                                    entries = [(arm['id'], 'prediction_source', [0])]
                                    if not is_upper:
                                        if family == 'e1' and branch == 'm6':
                                            entries += [('m6_e1_identity', 'prediction_identity', horizons), ('m6_e1_F0', 'prediction_source', horizons)]
                                        if family == 'aer' and branch == 'm3':
                                            entries += [('m3_aer_identity', 'prediction_identity', horizons)]
                                    local = []
                                    for method, key, selected_horizons in entries:
                                        for horizon in selected_horizons:
                                            i = horizons.index(horizon)
                                            local.append(dict(fold_id=fold, session_id=sid, seed=seed, method=method,
                                                branch=branch, track='main', horizon_ms=4*horizon, context_seconds=seconds,
                                                context_style=style, repeat=repeat, evaluation_scope=scope,
                                                context_duration_outside_training=sensitivity, current_adapter=arm['id'],
                                                target_specific_outputs=arm['dof'], future_extra_outputs=0,
                                                prediction_file=str(path), prediction_key=key,
                                                **physical_metrics(arrays['truth'][:, i], arrays[key][:, i], exp.audit)))
                                    with path.open('xb') as handle:
                                        np.savez_compressed(handle, **arrays)
                                    write_json(marker, dict(at=timestamp(), contract=contract, rows=local,
                                        sha256=digest(path), inference=timing, h0_preserved_bitwise=True,
                                        new_phaseC2_predictions=True, historical_predictions_reused=False))
                                    rows.extend(local); hashes[str(path)] = digest(path)
                    del model
            del exp
            torch.cuda.empty_cache()
    table = root / (tag+'_runs.csv')
    write_csv(table, rows)
    hashes[str(table)] = digest(table)
    write_json(root / (tag.upper()+'_COMPLETED.json'), dict(status='completed', at=timestamp(),
        artifact_hashes=hashes, rows=len(rows), selection_lock_sha256=digest(lock_path),
        independent_audit_pending=True, refitting=False))
    return rows
