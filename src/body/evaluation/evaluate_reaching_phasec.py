"""One locked evaluation campaign with resumable, predeclared episode outputs."""
from __future__ import annotations
import copy
import datetime as dt
from src.body.utils import artifact_json as json
from pathlib import Path
import time

import numpy as np
import torch

from src.body.data.reaching_phasec import read_json, write_json, write_csv, digest, stable_seed
from src.body.models.reaching_context_adaptation import (
    ContextF, ConstantContextF, ContextGRU, FunctionBasis, freeze, match_gru_budget,
)
from src.body.trainers.reaching_phasec import Experiment, restore, physical_metrics, load_base
from src.body.trainers.reaching_phasec_contextf import load_oe, neural_tta, train_global_f_controls
from src.body.trainers.reaching_phasec_basis import load_basis


def make_arms(exp: Experiment, selection: dict, seed: int) -> list[dict]:
    rank, k = selection['selected_rank_E'], selection['selected_K']
    oe = freeze(load_oe(exp, rank, seed))
    cf = ContextF(load_basis(Path(selection['basis_roots'][str(seed)]), k, exp.device),
                   exp.spec['context_width'], exp.spec['hidden_width'], selection['selected_features']).to(exp.device)
    restore(exp.output / selection['primary_name'] / f'seed{seed}/best_checkpoint.pt', cf, exp.device)
    freeze(cf)
    frozen = freeze(exp.oe(seed, rank, False, False))
    m3 = copy.deepcopy(frozen)
    m3.base = load_base(exp.audit, exp.config, seed, 'm3', exp.device)
    target_stat = freeze(exp.oe(seed, rank, True, False, False))
    arms = [dict(name='Frozen M6', model=frozen), dict(name='Frozen M6 identity', model=frozen, identity=True),
            dict(name='Frozen M3', model=freeze(m3), identity=True),
            dict(name='Target-stat', model=target_stat), dict(name='Context-OE', model=oe),
            dict(name='Context-OE+F', model=oe, cf=cf),
            dict(name='Context-OE+F identity', model=oe, cf=cf, identity=True)]
    global_f = ConstantContextF(load_basis(Path(selection['basis_roots'][str(seed)]), k, exp.device)).to(exp.device)
    restore(exp.output / f'C3_global_F_control/seed{seed}/best_checkpoint.pt', global_f, exp.device)
    arms.append(dict(name='Global F correction (OE)', model=oe, cf=freeze(global_f)))
    for kind, label, name in [('gru_current', 'Context_GRU_current', 'Context-GRU-current'),
                              ('gru_future', 'Context_GRU_future_MH_dense', 'Context-GRU-future-MH-dense-[0:4:384ms]')]:
        budget = next(r for r in selection['parameter_budgets'] if r['seed'] == seed and r['model'] == label)
        base = load_base(exp.audit, exp.config, seed, kind, exp.device)
        model = ContextGRU(base, exp.audit['normalization'], rank + k + 3,
                            exp.spec['context_width'], budget['hidden_width']).to(exp.device)
        restore(exp.output / label / f'seed{seed}/best_checkpoint.pt', model, exp.device)
        arms.append(dict(name=name, model=freeze(model)))
        if kind == 'gru_future' and seed == 0:
            dense = copy.deepcopy(model)
            restore(exp.output / 'Context_GRU_future_dense_outer_control/seed0/best_checkpoint.pt', dense, exp.device)
            arms.append(dict(name='Context-GRU future dense outer loss control', model=freeze(dense)))
        frozen_gru = copy.deepcopy(model)
        with torch.no_grad():
            frozen_gru.head[-1].weight.zero_()
            frozen_gru.head[-1].bias.zero_()
            # Finite logit approximates zero well below single precision effects.
            frozen_gru.head[-1].bias[:2] = -100.
        arms.append(dict(name='Frozen ' + name.replace('Context-', ''), model=freeze(frozen_gru)))
    for steps in exp.spec['tta_steps']:
        arms.append(dict(name=f'Neural-only F-TTA {steps} steps', model=oe, cf=cf, tta_steps=steps))
    if seed == 0:
        for label, name in [('C1_O', 'Context-O'), ('C1_E', 'Context-E')]:
            arms.append(dict(name=name, model=freeze(load_oe(exp, rank, 0, label))))
        for spec in selection['ablations']:
            model = freeze(load_oe(exp, rank, 0, spec['label']))
            f = ContextF(load_basis(Path(spec['basis_root']), k, exp.device),
                         exp.spec['context_width'], exp.spec['hidden_width'], selection['selected_features'],
                         gates=spec['name'] != 'OEF_no_gates').to(exp.device)
            restore(exp.output / f"C3_{spec['name']}/seed0/best_checkpoint.pt", f, exp.device)
            arms.append(dict(name='Context-' + spec['name'], model=model, cf=freeze(f)))
        for features in ('none', 'gain', 'full'):
            f = ContextF(load_basis(Path(selection['basis_roots']['0']), k, exp.device),
                           exp.spec['context_width'], exp.spec['hidden_width'], features).to(exp.device)
            restore(exp.output / f'C3_OEF_K{k}_{features}/seed0/best_checkpoint.pt', f, exp.device)
            arms.append(dict(name=f'OEF diagnostics {features}', model=oe, cf=freeze(f)))
        for other_k in exp.spec['ranks_F']:
            if other_k == k:
                continue
            f = ContextF(load_basis(Path(selection['basis_roots']['0']), other_k, exp.device),
                           exp.spec['context_width'], exp.spec['hidden_width'], 'full').to(exp.device)
            restore(exp.output / f'C3_OEF_K{other_k}_full/seed0/best_checkpoint.pt', f, exp.device)
            arms.append(dict(name=f'OEF K{other_k}', model=oe, cf=freeze(f)))
        f = copy.deepcopy(cf)
        restore(exp.output / 'C3_no_stability/seed0/best_checkpoint.pt', f, exp.device)
        arms.append(dict(name='OEF no stability', model=oe, cf=freeze(f)))
        f = ContextF(FunctionBasis(torch.zeros(17, 16), torch.eye(272).reshape(272, 17, 16) * .004),
                       exp.spec['context_width'], exp.spec['hidden_width'], selection['selected_features']).to(exp.device)
        restore(exp.output / 'C3_full_affine_F/seed0/best_checkpoint.pt', f, exp.device)
        arms.append(dict(name='OEF full affine F', model=oe, cf=freeze(f)))
    return arms


def final_lock(exp: Experiment, selection: dict) -> dict:
    path = exp.output / 'FINAL_MODEL_LOCK.json'
    checkpoints = sorted(exp.output.rglob('best_checkpoint.pt'))
    checkpoints += sorted(exp.output.rglob('basis_K*.pt'))
    source_files = [Path('src/body/data/odoherty_reaching.py'),
                    Path('src/body/data/reaching_phasec.py'),
                    Path('src/body/models/reaching_decoders.py'),
                    Path('src/body/models/reaching_context_adaptation.py')]
    source_files += list(Path('src/body/trainers').glob('*reaching_phasec*.py'))
    source_files += list(Path('src/body/evaluation').glob('*reaching_phasec*.py'))
    artifacts = checkpoints + source_files + [exp.root / 'resolved_protocol.json',
                exp.output / 'C1_selection.json', exp.output / 'C3_selection.json',
                exp.root / 'phaseC_session_split.csv', exp.root / 'phaseC_session_split_time_stratified.csv',
                exp.root / 'phaseC_reference_context.npz', exp.root / 'provenance_audit.json',
                exp.root / 'CONSTANT_F_CONTROL_AMENDMENT.json']
    hashes = {str(p.resolve()): digest(p) for p in artifacts}
    if path.exists():
        lock = read_json(path)
        if any(not Path(p).exists() or digest(Path(p)) != value for p, value in lock['artifact_hashes'].items()):
            raise RuntimeError('Final evaluation lock changed; model/data/code may not be reselected after meta-test')
        if lock['selection'] != selection:
            raise RuntimeError('Selected model changed after final lock')
        return lock
    if not (exp.output / 'C3_selection.json').exists():
        raise RuntimeError('C3 and Context-GRU must finish before locking final evaluation')
    arms = {str(seed): [a['name'] for a in make_arms(exp, selection, seed)] for seed in exp.spec['seeds']}
    lock = dict(locked_at=dt.datetime.now(dt.timezone.utc).isoformat(), artifact_hashes=hashes,
                 arms=arms, selection=selection, protocols_separate=True,
                 contexts=exp.spec['context_seconds'], random_context_repeats=exp.spec['context_repeats'],
                 deployment_style='first', primary_contexts=exp.spec['primary_context_seconds'],
                 test_sessions=exp.access.sessions('meta_test'),
                 posthoc_oracles_after_main_predictions=True, historical_meta_test_exposure_disclosed=True)
    write_json(path, lock)
    return lock


def final_evaluation(exp: Experiment) -> None:
    selection = read_json(exp.output / 'C3_selection.json')
    train_global_f_controls(exp, selection)
    lock = final_lock(exp, selection)
    complete = exp.output / 'MAIN_PREDICTIONS_COMPLETED.json'
    if complete.exists():
        return
    all_rows, all_coefficients = [], []
    for seed in exp.spec['seeds']:
        exp.c0(seed, ['meta_test'], final=True)
        arms = make_arms(exp, selection, seed)
        for sid in exp.access.sessions('meta_test'):
            data = exp.data(sid, 'final_evaluation', final=True)
            for seconds in exp.spec['context_seconds']:
                for style in ('first', 'random'):
                    repeats = 1 if style == 'first' else exp.spec['context_repeats']
                    for repeat in range(repeats):
                        context_seed = stable_seed('final_context', sid, seconds, style, repeat)
                        directory = exp.output / 'final_episodes' / f'seed{seed}' / sid / f'{seconds}s_{style}_{repeat}'
                        context, origins = exp.episode(data, seconds, context_seed, style, 'test',
                                                       exp.spec['evaluation_sample_step'], directory / 'indices.npz')
                        for arm in arms:
                            name = arm['name']
                            tag = f"arm_{stable_seed(name):08x}"
                            destination = directory / f'{tag}.json'
                            if destination.exists():
                                saved = read_json(destination)
                                if saved['lock_sha256'] != digest(exp.output / 'FINAL_MODEL_LOCK.json'):
                                    raise RuntimeError('Episode belongs to a different final configuration')
                                if (digest(directory / f'{tag}_predictions.npz') != saved['predictions_sha256']
                                        or digest(directory / 'indices.npz') != saved['indices_sha256']):
                                    raise RuntimeError('Saved final predictions or episode indices changed')
                                all_rows.extend(saved['rows'])
                                all_coefficients.append(saved['coefficients'])
                                continue
                            started = time.perf_counter()
                            coeff = None
                            optimization_seconds = 0.
                            if 'tta_steps' in arm:
                                coeff = neural_tta(exp, arm['model'], arm['cf'], context, arm['tta_steps'])
                                if exp.device.type == 'cuda':
                                    torch.cuda.synchronize()
                                optimization_seconds = time.perf_counter() - started
                            y, pred, parameters = exp.predict(data, 'test', origins, arm['model'], context,
                                arm.get('cf'), identity=arm.get('identity', False), coefficients=coeff)
                            if exp.device.type == 'cuda':
                                torch.cuda.synchronize()
                            elapsed = time.perf_counter() - started
                            metadata = dict(protocol=exp.protocol, session_id=sid, seed=seed, method=name,
                                              context_seconds=seconds, context_style=style, context_repeat=repeat,
                                              analysis_only=False, query_split='test',
                                              tta_optimization_seconds=optimization_seconds,
                                              elapsed_inference_and_evaluation_seconds=elapsed)
                            rows = [dict(**metadata, horizon_steps=h, horizon_ms=h * 4,
                                           **physical_metrics(y[:, i], pred[:, i], exp.audit))
                                    for i, h in enumerate(parameters['horizons'])]
                            coefficient_row = dict(**metadata, **parameters)
                            np.savez_compressed(directory / f'{tag}_predictions.npz', origins=origins,
                                                 truth=y, predictions=pred, horizons=parameters['horizons'])
                            write_json(destination, dict(rows=rows, coefficients=coefficient_row,
                                predictions_sha256=digest(directory / f'{tag}_predictions.npz'),
                                indices_sha256=digest(directory / 'indices.npz'),
                                lock_sha256=digest(exp.output / 'FINAL_MODEL_LOCK.json')))
                            all_rows.extend(rows)
                            all_coefficients.append(coefficient_row)
                        print(f'Locked final predictions {exp.protocol} seed={seed} {sid} {seconds}s {style} repeat={repeat}', flush=True)
    write_csv(exp.output / 'phaseC_runs_long.csv', all_rows)
    write_json(exp.output / 'context_F_coefficients.json', all_coefficients)
    write_csv(exp.output / 'context_F_coefficients.csv', [
        {k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()}
        for row in all_coefficients])
    write_json(complete, dict(completed_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                              model_lock_sha256=digest(exp.output / 'FINAL_MODEL_LOCK.json'),
                              rows=len(all_rows), test_sessions=lock['test_sessions']))
