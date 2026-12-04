"""Ordered GPU campaign: knockout, restrictions, DOF, capacity and objectives."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.models.reaching_decoders import DirectGRUDecoder
from src.body.models.reaching_phasec1_gru import RestrictedContextGRU, knockout
from src.body.trainers.reaching_phasec import restore, physical_metrics
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment, timestamp


def model_plan() -> list[dict]:
    result = [dict(id='old_oe', family='old_oe', base='m6', objective='current', stage='restricted')]
    for kind in ('current', 'future'):
        objective = 'current' if kind == 'current' else 'phaseC_matched'
        for path in ('full', 'observation_only', 'projection_only'):
            output_count = 1 if path == 'observation_only' else 11
            result.append(dict(id=f'gru_{kind}_{path}_{output_count}', family='gru', base=f'gru_{kind}',
                               path=path, dof=11, objective=objective, stage='restricted'))
        result.append(dict(id=f'gru_{kind}_full_6', family='gru', base=f'gru_{kind}',
                           path='full', dof=6, objective=objective, stage='dof'))
        result.append(dict(id=f'small_gru_{kind}_full_11', family='gru', base=f'gru_{kind}',
                           path='full', dof=11, objective=objective, stage='capacity', small_backbone=True))
    for objective in ('current', 'h128', 'h256', 'h128_h256', 'h64_h128_h256', 'dense'):
        result.append(dict(id=f'gru_future_objective_{objective}', family='gru', base='gru_future',
                           path='full', dof=11, objective=objective, stage='objective'))
    return result


def historical_knockout(exp: DevelopmentExperiment) -> None:
    """Historical checkpoint dependence; use only the old development pool."""
    completed = exp.root / 'KNOCKOUT_COMPLETED.json'
    if completed.exists():
        record = read_json(completed)
        if digest(exp.root / 'context_gru_knockout.csv') != record['table_sha256']:
            raise RuntimeError('Historical knockout table changed')
        return
    out = exp.root / 'historical_knockout'
    out.mkdir(exist_ok=True)
    records = read_json(exp.root / 'context_gru_module_map.json')['records']
    sessions = [r['session_id'] for r in exp.access.rows if r['old_phaseC_role'] in
                ('source', 'meta_train', 'meta_val')]
    rows = []
    for record in records:
        seed = record['seed']
        kind = 'gru_current' if record['future_heads'] == 1 else 'gru_future'
        model = RestrictedContextGRU(exp.base(seed, kind), exp.audit['normalization'], 11).to(exp.device)
        path = Path(record['context_checkpoint'])
        if digest(path) != record['checkpoint_sha256']:
            raise RuntimeError('Historical checkpoint changed after implementation audit')
        restore(path, model, exp.device); model.eval()
        horizons = [0] if kind == 'gru_current' else [0, 16, 32, 64]
        for sid in sessions:
            data = exp.data(sid, 'historical_knockout')
            for seconds in exp.spec['train_context_seconds']:
                label = f'{kind}_seed{seed}_{sid}_{seconds}'
                marker = out / f'{label}.json'
                if marker.exists():
                    old = read_json(marker)
                    for filename, expected in old['prediction_hashes'].items():
                        if digest(Path(filename)) != expected:
                            raise RuntimeError('Historical knockout prediction changed')
                    rows.extend(old['rows']); continue
                context, origins = exp.episode(data, seconds,
                    stable_seed('phaseC1_historical_knockout', sid, seconds), 'first', 'test',
                    exp.spec['evaluation_sample_step'], out / 'indices' / f'{label}.npz')
                local, hashes = [], {}
                with torch.no_grad():
                    inferred = model.infer(exp.reference, context)
                    for condition in ('full', 'minus_observation', 'minus_projection', 'both_off'):
                        y, pred, _ = exp.predict(data, 'test', origins, model, context, horizons,
                                                parameters=knockout(inferred, condition))
                        target = out / f'{label}_{condition}.npz'
                        with target.open('xb') as handle:
                            np.savez_compressed(handle, truth=y, predictions=pred, query_origins=origins,
                                                horizons_ms=np.asarray(horizons)*4)
                        hashes[str(target)] = digest(target)
                        for i, h in enumerate(horizons):
                            local.append(dict(session_id=sid, seed=seed, backbone=kind, condition=condition,
                                context_seconds=seconds, context_style='first', horizon_ms=h*4,
                                evidence_scope='historical_trained_network_path_dependence_development_pool',
                                **physical_metrics(y[:, i], pred[:, i], exp.audit)))
                write_json(marker, dict(at=timestamp(), rows=local, prediction_hashes=hashes,
                    checkpoint_sha256=record['checkpoint_sha256'],
                    indices_sha256=digest(out / 'indices' / f'{label}.npz')))
                rows.extend(local)
            print(f'Historical knockout: {kind} seed={seed} {sid}', flush=True)
    write_csv(exp.root / 'context_gru_knockout.csv', rows)
    write_json(completed, dict(status='completed', at=timestamp(), rows=len(rows),
        sessions=sessions, table_sha256=digest(exp.root / 'context_gru_knockout.csv'),
        no_retraining=True, old_meta_test_used=False))


def small_sources(exp: DevelopmentExperiment) -> None:
    from src.body.trainers.reaching import fit_direct_gru
    from src.body.trainers.reaching_dynamics import fit_direct_future_gru
    selected_path = exp.root / 'SMALL_BACKBONE_SELECTION.json'
    target = sum(p.numel() for p in exp.base(0, 'm6').encoder.parameters())
    candidates = []
    for projection in exp.spec['small_backbone_projection_candidates']:
        for hidden in exp.spec['small_backbone_hidden_candidates']:
            m = DirectGRUDecoder(96, projection, hidden)
            count = sum(p.numel() for p in m.encoder.parameters())
            candidates.append(dict(projection_dim=projection, hidden_dim=hidden,
                encoder_parameters=count, absolute_error=abs(count-target)))
    best = min(candidates, key=lambda r: (r['absolute_error'], r['encoder_parameters'], r['hidden_dim']))
    selection = dict(**best, target_m6_encoder_parameters=target, candidates=candidates,
                     selection_rule='minimum absolute encoder parameter count error; no performance data',
                     future_heads_kept=97, total_future_base_not_matched=True)
    if selected_path.exists():
        if read_json(selected_path) != selection:
            raise RuntimeError('Parameter-only small-backbone selection changed')
    else:
        write_json(selected_path, selection)
    source = exp.data(exp.spec['source_session'], 'source_training')
    for seed in exp.spec['seeds']:
        for kind, function in (('gru_current', fit_direct_gru), ('gru_future', fit_direct_future_gru)):
            output = exp.root / 'small_source' / kind / f'seed{seed}'
            completed = output / 'completed.json'
            if completed.exists():
                if digest(output / 'best_checkpoint.pt') != read_json(completed)['checkpoint_sha256']:
                    raise RuntimeError('Small source checkpoint changed')
                continue
            if (output / 'last_checkpoint.pt').exists():
                raise RuntimeError('Interrupted original source trainer needs an explicit versioned recovery')
            config = copy.deepcopy(exp.config)
            for field in ('gru', 'latent_model'):
                config[field].update(projection_dim=best['projection_dim'], hidden_dim=best['hidden_dim'])
            begin = time.perf_counter()
            function(source.raw, source.stats, config, lag_ms=exp.audit['source_lag_ms'],
                     seed=seed, device=exp.device, output_dir=output)
            write_json(completed, dict(status='completed', at=timestamp(), seed=seed, kind=kind,
                checkpoint_sha256=digest(output / 'best_checkpoint.pt'),
                offline_source_training_seconds=time.perf_counter()-begin,
                source_session=source.session, source_only=True, backbone_selection=selection))


def train_stage(config: dict, device: torch.device, stage: str) -> None:
    root = Path(config['outputs']['phaseC1_root']).resolve()
    completed = root / f'PART_A_{stage.upper()}_COMPLETED.json'
    if completed.exists():
        record = read_json(completed)
        if digest(root / record['table']) != record['table_sha256']:
            raise RuntimeError('Completed stage table changed')
        if any(digest(Path(path)) != expected for path, expected in record['checkpoint_hashes'].items()):
            raise RuntimeError('Completed stage checkpoint changed')
        return
    arms = [r for r in model_plan() if r['stage'] == stage]
    rows, model_hashes = [], {}
    for fold in ('fold1', 'fold2', 'fold3'):
        exp = DevelopmentExperiment(config, fold, device)
        for seed in config['phaseC1']['seeds']:
            for arm in arms:
                model = exp.model(arm, seed)
                path = exp.fit(model, arm, seed)
                model_hashes[str(path)] = digest(path)
                rows.extend(exp.evaluate(model, arm, seed))
                del model
                print(f'Completed {stage}: {fold} {arm["id"]} seed={seed}', flush=True)
            if stage == 'restricted':
                for family in ('frozen_m6', 'target_stat'):
                    arm = dict(id=family, family=family, base='m6', objective='current')
                    model = exp.model(arm, seed)
                    rows.extend(exp.evaluate(model, arm, seed)); del model
    filename = {'restricted': 'context_gru_restricted_variants.csv', 'dof': 'gru_dof_ablation.csv',
                'capacity': 'gru_matched_backbone.csv', 'objective': 'gru_objective_ablation.csv'}[stage]
    # DOF table includes the identical already-trained 11-output references.
    if stage == 'dof':
        import csv
        with (root / 'context_gru_restricted_variants.csv').open() as handle:
            rows.extend(r for r in csv.DictReader(handle) if r['method'] in
                        ('gru_current_full_11', 'gru_future_full_11'))
    write_csv(root / filename, rows)
    write_json(completed, dict(status='completed', at=timestamp(), table=filename, rows=len(rows),
        table_sha256=digest(root / filename), checkpoint_hashes=model_hashes))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_encoder_adapter.yaml')
    parser.add_argument('--stage', choices=['all_training', 'knockout', 'restricted', 'dof',
                                          'small_source', 'capacity', 'objective'], default='all_training')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError('Formal Phase C.1 experiment requires an idle CUDA GPU')
    device = torch.device('cuda:0')
    root = Path(config['outputs']['phaseC1_root']).resolve()
    audit = read_json(root / 'context_gru_module_map.json')
    if audit['status'] != 'passed':
        raise RuntimeError('Implementation audit must precede new experiments')
    plan_path = root / 'PART_A_MODEL_PLAN.json'
    plan = dict(arms=model_plan(), seeds=config['phaseC1']['seeds'], folds=['fold1','fold2','fold3'],
                old_meta_test_used=False, device='cuda', purpose='development_model_selection')
    if plan_path.exists() and read_json(plan_path) != plan:
        raise RuntimeError('Part A model plan changed')
    write_json(plan_path, plan)
    stages = ['knockout', 'restricted', 'dof', 'small_source', 'capacity', 'objective'] if args.stage == 'all_training' else [args.stage]
    for stage in stages:
        write_json(root / 'campaign_progress.json', dict(stage=stage, status='running', at=timestamp()))
        if stage == 'knockout':
            historical_knockout(DevelopmentExperiment(config, 'fold3', device))
        elif stage == 'small_source':
            small_sources(DevelopmentExperiment(config, 'fold3', device))
        else:
            train_stage(config, device, stage)
    if args.stage == 'all_training':
        write_json(root / 'PART_A_TRAINING_COMPLETED.json', dict(status='completed', at=timestamp(),
            completed_stages=stages, diagnostics_and_advantage_report_still_required=True))
    write_json(root / 'campaign_progress.json', dict(stage=args.stage, status='completed', at=timestamp()))
    print('Part A training/evaluation stages completed; representation diagnostics and report are next.', flush=True)


if __name__ == '__main__':
    main()
