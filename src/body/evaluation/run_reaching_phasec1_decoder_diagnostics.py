"""Frozen E, context D and supervised target-D diagnostics before final E lock."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.models.reaching_context_adaptation import freeze, moments
from src.body.models.reaching_phasec1_readout import ContextReadoutCorrection, fit_target_ridge, predict_target_ridge
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec import checkpoint, restore, restore_rng, physical_metrics
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment


@torch.no_grad()
def cached_states(exp: EncoderExperiment, encoder, model_hash: str, sid: str, seconds: int,
                  style: str, repeat: int, split: str, directory: Path,
                  *, purpose: str, sample: int | None = None, step: int = 1) -> dict:
    data = exp.data(sid, purpose)
    directory.mkdir(parents=True, exist_ok=True)
    marker, array = directory / 'cache.json', directory / 'states.npz'
    contract = dict(encoder_checkpoint_sha256=model_hash, session=sid, seconds=seconds, style=style,
                    repeat=repeat, split=split, sample=sample, query_step=step,
                    code_sha256=digest(Path(__file__)))
    if marker.exists():
        saved = read_json(marker)
        if saved['contract'] != contract or digest(array) != saved['arrays_sha256']:
            raise RuntimeError('Decoder-state cache contract changed')
        with np.load(array, allow_pickle=False) as arrays:
            result = {k: torch.as_tensor(arrays[k], device=exp.device) for k in ('state', 'truth', 'features')}
        return dict(**result, session_id=sid, context_seconds=seconds, cache_sha256=digest(marker))
    torch.cuda.synchronize()
    extraction_start = time.perf_counter()
    episode_seed = stable_seed('phaseC1_D_cache', exp.fold, sid, seconds, repeat) if style == 'random' else \
        stable_seed('phaseC1_evaluation', exp.fold, sid, seconds, 'first', 0)
    context, origins = exp.episode(data, seconds, episode_seed, style, split, step,
                                   directory / 'indices.npz', sample=sample)
    encoder.eval()
    p = encoder.infer(exp.reference, context)
    rm, rs = moments(exp.reference)
    features = torch.cat((p.cx, p.cz, encoder.calibration.explicit_stats(p.mean, p.std, rm, rs))).detach()
    states, truth = [], []
    for start in range(0, len(origins), exp.spec['evaluation_batch_size']):
        x, y = data.query(split, origins[start:start + exp.spec['evaluation_batch_size']], exp.device)
        states.append(encoder.encode(x[:, :100], p)[:, -1]); truth.append(y[:, 0])
    result = dict(state=torch.cat(states).detach(), truth=torch.cat(truth).detach(), features=features)
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise FloatingPointError('Nonfinite frozen-E diagnostic cache')
    with array.open('xb') as handle:
        np.savez_compressed(handle, **{k: v.cpu().numpy() for k, v in result.items()}, query_origins=origins)
    write_json(marker, dict(contract=contract, arrays_sha256=digest(array),
        indices_sha256=digest(directory / 'indices.npz'), at=timestamp(), E_frozen=True,
        extraction_seconds=time.perf_counter() - extraction_start,
        context_behavior_labels_used=False, target_labels_role='supervised_D_oracle_only'
        if purpose == 'development_diagnostic' and split == 'train' else purpose))
    return dict(**result, session_id=sid, context_seconds=seconds, cache_sha256=digest(marker))


@torch.no_grad()
def readout_validation(model: ContextReadoutCorrection, cases: list[dict], audit: dict) -> tuple[float, list[dict]]:
    model.eval()
    rows = []
    for case in cases:
        prediction = model(case['state'], model.coefficients(case['features']))
        rows.append(dict(session_id=case['session_id'], context_seconds=case['context_seconds'],
            **physical_metrics(case['truth'].cpu().numpy(), prediction.cpu().numpy(), audit)))
    return float(np.mean([r['mean_r2'] for r in rows])), rows


def fit_readout(exp: EncoderExperiment, encoder, arm: dict, seed: int, directory: Path,
                model_hash: str) -> ContextReadoutCorrection:
    set_seed(stable_seed('phaseC1_D_initialization', exp.fold, seed, arm['id']))
    model = ContextReadoutCorrection(encoder.base.velocity_decoder).to(exp.device)
    contract = dict(E_checkpoint_sha256=model_hash, arm=arm, seed=seed, fold=exp.fold,
        trainer_sha256=digest(Path(__file__)), model_sha256=digest(Path('src/body/models/reaching_phasec1_readout.py')),
        protocol_sha256=digest(exp.root / 'PART_B_DIAGNOSTIC_PROTOCOL.md'), training_config=exp.spec)
    best_path, completed = directory / 'best_checkpoint.pt', directory / 'completed.json'
    if completed.exists():
        record = read_json(completed)
        if record['contract'] != contract or digest(best_path) != record['checkpoint_sha256']:
            raise RuntimeError('Completed context D contract changed')
        restore(best_path, model, exp.device)
        return freeze(model)
    train, validation = [], []
    for sid in exp.access.sessions('train'):
        for seconds in (30, 60):
            for repeat in range(3):
                train.append(cached_states(exp, encoder, model_hash, sid, seconds, 'random', repeat, 'train',
                    directory / 'cache' / f'{sid}_{seconds}_random{repeat}_train', purpose='training', sample=192, step=4))
    for sid in exp.access.sessions('validation'):
        for seconds in (30, 60):
            validation.append(cached_states(exp, encoder, model_hash, sid, seconds, 'first', 0, 'validation',
                directory / 'cache' / f'{sid}_{seconds}_first_validation', purpose='checkpoint_selection', step=8))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=exp.spec['learning_rate'], weight_decay=exp.spec['weight_decay'])
    last, history, best, stale, start_epoch = directory / 'last_checkpoint.pt', [], -float('inf'), 0, 0
    if last.exists():
        saved = restore(last, model, exp.device)
        if saved['contract'] != contract:
            raise RuntimeError('Resumed context D contract changed')
        optimizer.load_state_dict(saved['optimizer']); restore_rng(saved, exp.device)
        history, best, stale, start_epoch = saved['history'], saved['best'], saved['stale'], saved['epoch'] + 1
    source = {k: v.clone() for k, v in model.decoder.state_dict().items()}
    for epoch in range(start_epoch, exp.spec['epochs']):
        start, losses = time.perf_counter(), []
        rng = np.random.default_rng(stable_seed('phaseC1_D_order', exp.fold, seed, epoch))
        model.train(); model.decoder.eval()
        for index in rng.permutation(len(train)):
            case = train[index]
            optimizer.zero_grad(set_to_none=True)
            a = model.coefficients(case['features'])
            loss = F.mse_loss(model(case['state'], a), case['truth']) + .0001 * a.square().mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite context D diagnostic loss/gradient')
            optimizer.step(); losses.append(float(loss.detach()))
        score, rows = readout_validation(model, validation, exp.audit)
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), validation_r2=score,
                            seconds=time.perf_counter() - start))
        if score > best + 1e-6:
            best, stale = score, 0
            checkpoint(best_path, model, contract=contract, epoch=epoch, validation_r2=score)
            write_csv(directory / 'best_validation.csv', rows)
        else:
            stale += 1
        write_json(directory / 'history.json', history)
        checkpoint(last, model, contract=contract, epoch=epoch, history=history, best=best, stale=stale,
            optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
        if stale >= exp.spec['patience']:
            break
    if not all(torch.equal(v, model.decoder.state_dict()[k]) for k, v in source.items()) or any(p.grad is not None for p in encoder.parameters()):
        raise AssertionError('Frozen E/D0 changed during context D diagnostic')
    restore(best_path, model, exp.device)
    write_json(completed, dict(status='completed', at=timestamp(), contract=contract,
        checkpoint_sha256=digest(best_path), best_validation_r2=best,
        offline_head_training_seconds=sum(r['seconds'] for r in history), epochs=len(history),
        current_coefficients=4, matrix_rank_bound=1,
        shared_adapter_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        E_frozen=True, D0_frozen=True, cache_hashes=[c['cache_sha256'] for c in train + validation]))
    print(f'Context D fitted: {exp.fold} {arm["id"]} seed={seed}', flush=True)
    return freeze(model)


@torch.no_grad()
def evaluate_readouts(exp: EncoderExperiment, encoder, readout, arm: dict, seed: int,
                      model_hash: str, directory: Path) -> list[dict]:
    rows = []
    for sid in exp.access.sessions('fold_test'):
        for seconds in (60, 30):
            local = directory / 'evaluation' / f'{sid}_{seconds}'
            cases = {}
            for split, sample, step in [('train', 8192, 4), ('validation', None, 8), ('test', None, 1)]:
                cases[split] = cached_states(exp, encoder, model_hash, sid, seconds, 'first', 0, split,
                    local / split, purpose='development_diagnostic', sample=sample, step=step)
            torch.cuda.synchronize()
            oracle_start = time.perf_counter()
            oracle = fit_target_ridge(cases['train']['state'], cases['train']['truth'],
                exp.encoder_spec['decoder_oracle_ridge'], role='target_train')
            torch.cuda.synchronize()
            oracle_seconds = time.perf_counter() - oracle_start
            target, val = cases['test'], cases['validation']
            torch.cuda.synchronize()
            inference_start = time.perf_counter()
            coefficients = readout.coefficients(target['features'])
            torch.cuda.synchronize()
            inference_seconds = time.perf_counter() - inference_start
            predictions = {
                'frozen_D0': encoder.base.velocity_decoder(target['state']),
                'context_D_rank1_four_coefficients': readout(target['state'], coefficients),
                'supervised_target_linear_D_oracle': predict_target_ridge(target['state'], oracle),
            }
            val_r2 = physical_metrics(val['truth'].cpu().numpy(), predict_target_ridge(val['state'], oracle).cpu().numpy(), exp.audit)['mean_r2']
            original = exp.output / 'evaluations_current' / arm['id'] / f'seed{seed}' / f'{sid}_{seconds}_first_0.npz'
            with np.load(original, allow_pickle=False) as saved:
                np.testing.assert_allclose(predictions['frozen_D0'].cpu().numpy(), saved['predictions'][:, 0], rtol=2e-5, atol=2e-6)
                np.testing.assert_array_equal(target['truth'].cpu().numpy(), saved['truth'][:, 0])
                with np.load(local / 'test' / 'states.npz', allow_pickle=False) as cache:
                    np.testing.assert_array_equal(cache['query_origins'], saved['query_origins'])
            for name, predicted in predictions.items():
                rows.append(dict(fold_id=exp.fold, session_id=sid, seed=seed, method=arm['id'], decoder=name,
                    context_seconds=seconds, context_style='first', horizon_ms=0, evaluation_scope='development_analysis_only',
                    target_supervised=name.startswith('supervised'), oracle_validation_r2=val_r2,
                    additional_context_coefficients=4 if name.startswith('context_D') else 0,
                    context_D_head_latency_seconds=inference_seconds, oracle_fit_seconds=oracle_seconds,
                    **physical_metrics(target['truth'].cpu().numpy(), predicted.cpu().numpy(), exp.audit)))
            arrays = dict(truth=target['truth'].cpu().numpy(), **{k: v.cpu().numpy() for k, v in predictions.items()},
                          **{f'oracle_{k}': v.cpu().numpy() for k, v in oracle.items()})
            path = local / 'predictions.npz'
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    for key, value in arrays.items():
                        np.testing.assert_array_equal(saved[key], value)
            else:
                with path.open('xb') as handle:
                    np.savez_compressed(handle, **arrays)
            write_json(local / 'evaluation.json', dict(E_checkpoint_sha256=model_hash,
                D_checkpoint_sha256=digest(directory / 'best_checkpoint.pt'), prediction_sha256=digest(path),
                cache_hashes={split: case['cache_sha256'] for split, case in cases.items()},
                target_train_only_oracle=True, fixed_ridge=exp.encoder_spec['decoder_oracle_ridge'],
                validation_used_for_oracle_selection=False, current_origins_match_primary_E=True))
            print(f'Decoder diagnosis: {exp.fold} {arm["id"]} seed={seed} {sid} {seconds}s', flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_part_b.yaml')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    root = Path(config['outputs']['phaseC1_root']).resolve()
    completed = read_json(root / 'PART_B_TRAINING_COMPLETED.json')
    if not torch.cuda.is_available():
        raise RuntimeError('Formal decoder fitting and predictions require CUDA')
    shortlist = read_json(root / 'PART_B_SHORTLIST.json')['arms']
    rows, hashes = [], {}
    for fold in ('fold1', 'fold2', 'fold3'):
        exp = EncoderExperiment(config, fold, torch.device('cuda'))
        for seed in (0, 1, 2):
            for arm in shortlist:
                path = exp.output / 'models' / arm['id'] / f'seed{seed}' / 'best_checkpoint.pt'
                expected = completed['checkpoint_hashes'][str(path)]
                if digest(path) != expected:
                    raise RuntimeError('Selected E checkpoint changed before D diagnostic')
                encoder = exp.model(arm, seed); restore(path, encoder, exp.device); freeze(encoder)
                directory = exp.output / 'decoder_diagnostics' / arm['id'] / f'seed{seed}'
                directory.mkdir(parents=True, exist_ok=True)
                readout = fit_readout(exp, encoder, arm, seed, directory, expected)
                rows.extend(evaluate_readouts(exp, encoder, readout, arm, seed, expected, directory))
                hashes[str(directory / 'best_checkpoint.pt')] = digest(directory / 'best_checkpoint.pt')
                hashes[str(directory / 'completed.json')] = digest(directory / 'completed.json')
                del encoder, readout
        del exp
        torch.cuda.empty_cache()
    write_csv(root / 'e_v2_decoder_diagnostic.csv', rows)
    write_json(root / 'PART_B_DECODER_DIAGNOSTICS_COMPLETED.json', dict(status='completed', at=timestamp(),
        artifact_hashes=hashes, table_sha256=digest(root / 'e_v2_decoder_diagnostic.csv'),
        E_selection_not_modified=True, D_adapter_not_added_to_primary=True))


if __name__ == '__main__':
    main()
