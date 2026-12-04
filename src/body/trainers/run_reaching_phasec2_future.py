"""Staged C.2 future fits; every evaluation follows immutable common model locks."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

import argparse
from pathlib import Path
import pandas as pd
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec2_future_selection import select_common_main_rank
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_ldf_source import fit_source, require_future_selection
from src.body.trainers.reaching_phasec2_ldf_adapter import LDFAdapterExperiment, selected_ldf_arm
from src.body.trainers.reaching_phasec2_future_basis import FutureBasisExperiment
from src.body.trainers.reaching_phasec2_future_adaptation import FutureAdaptationExperiment


FOLDS = ('fold1', 'fold2', 'fold3')
BRANCHES = ('m6', 'ldf')
SEEDS = (0, 1, 2)
TRACKS = ('main', 'cross')


def kinds(branch: str, track: str) -> tuple[str, ...]:
    return ('shared', 'context', 'gate') if (branch, track) == ('m6', 'main') else ('shared', 'context')


def select_rank(root: Path) -> dict:
    path = root / 'F_BASIS_MAIN_SELECTION.json'
    if path.exists():
        old = read_json(path)
        assert old['status'] == 'locked' and old['common_between_F_and_direct']
        verify_hashes(old['artifact_hashes'])
        return old
    rows, artifacts = [], {}
    for fold in FOLDS:
        for branch in BRANCHES:
            directory = root / fold / 'partC' / f'{branch}_future/main/seed0'
            marker = directory / 'BASIS_CONSTRUCTION_COMPLETED.json'
            completed = read_json(marker)
            assert completed['status'] == 'completed'
            verify_hashes(completed['artifact_hashes'])
            artifacts.update(completed['artifact_hashes'])
            artifacts[str(marker)] = digest(marker)
            local = pd.read_csv(directory / 'basis_reconstruction.csv')
            assert set(local.fold_id) == {fold} and set(local.branch) == {branch}
            rows.append(local)
    data = pd.concat(rows, ignore_index=True)
    decision = select_common_main_rank(data)
    table = root / 'future_common_K_validation.csv'
    write_csv(table, data.to_dict('records'))
    for item in (table, root / 'AER_SELECTION.json', root / 'PART_C_PROTOCOL_LOCK.json'):
        artifacts[str(item)] = digest(item)
    scope_path = root / 'ROLLING_SELECTION_SCOPE_AUDIT.json'
    scope = read_json(scope_path)
    artifacts[str(scope_path)] = digest(scope_path)
    record = dict(status='locked', at=timestamp(), **decision, artifact_hashes=artifacts,
        cross_fold_selection_scope=scope['scope'],
        global_selection_is_not_strict_nested_group_holdout=scope['global_selection_is_not_strict_nested_group_holdout'],
        cross_fold_validation_reuse=scope['cross_fold_validation_reuse'])
    write_json(path, record)
    print(f'Common future K locked: {decision["selected_K"]}', flush=True)
    return record


def train_sources(config: dict, root: Path, device: torch.device) -> None:
    checkpoints = {}
    for seed in SEEDS:
        path = fit_source(config, seed, device)
        checkpoints[str(path)] = digest(path)
        torch.cuda.empty_cache()
    write_json(root / 'LDF_SOURCE_COMPLETED.json', dict(status='completed', at=timestamp(),
        checkpoint_hashes=checkpoints, own_source_encoders=True, no_pretrained_encoder_copy=True))


def train_current(config: dict, root: Path, device: torch.device) -> None:
    _, selection = require_future_selection(config)
    arm, checkpoints, artifacts = selected_ldf_arm(selection), {}, {}
    for fold in FOLDS:
        exp = LDFAdapterExperiment(config, fold, device)
        for seed in SEEDS:
            from src.body.trainers.reaching_phasec2_future_gpu_contract import ldf_current_contract
            ldf_current_contract(exp, arm, seed)
            model = exp.model(arm, seed)
            path = exp.fit(model, arm, seed)
            checkpoints[str(path)] = digest(path)
            marker = path.parent / 'completed.json'
            artifacts[str(marker)] = digest(marker)
            write_json(root / 'LDF_CURRENT_PROGRESS.json', dict(at=timestamp(), completed_fits=len(checkpoints), total_fits=9))
            del model
        del exp
        torch.cuda.empty_cache()
    write_json(root / 'LDF_CURRENT_MODEL_LOCK.json', dict(status='locked', at=timestamp(), arm=arm,
        checkpoint_hashes=checkpoints, artifact_hashes=artifacts,
        architecture_selection='inherited_common_current_AER', future_scores_used=False))


def construct_bases(config: dict, root: Path, device: torch.device) -> None:
    current = read_json(root / 'LDF_CURRENT_MODEL_LOCK.json')
    assert current['status'] == 'locked'
    verify_hashes(current['checkpoint_hashes']); verify_hashes(current['artifact_hashes'])
    # Only primary seed0 reconstruction may select the common future budget.
    for fold in FOLDS:
        for branch in BRANCHES:
            exp = FutureBasisExperiment(config, fold, 0, branch, 'main', device)
            exp.construct()
            del exp
            torch.cuda.empty_cache()
    select_rank(root)
    completed = []
    for track in TRACKS:
        for fold in FOLDS:
            for seed in SEEDS:
                for branch in BRANCHES:
                    exp = FutureBasisExperiment(config, fold, seed, branch, track, device)
                    exp.construct()
                    completed.append(exp.output / 'BASIS_CONSTRUCTION_COMPLETED.json')
                    write_json(root / 'FUTURE_BASIS_PROGRESS.json', dict(at=timestamp(), completed=len(completed), total=36,
                        fold=fold, seed=seed, branch=branch, track=track))
                    del exp
                    torch.cuda.empty_cache()
    write_json(root / 'FUTURE_BASES_COMPLETED.json', dict(status='completed', at=timestamp(),
        artifact_hashes={str(path): digest(path) for path in completed},
        common_K_selection_sha256=digest(root / 'F_BASIS_MAIN_SELECTION.json')))
    basis_rows, reconstruction = [], []
    for marker in completed:
        record = read_json(marker)
        contract = record['contract']
        reconstruction.extend(pd.read_csv(marker.parent / 'basis_reconstruction.csv').to_dict('records'))
        for rank in contract['basis_ranks']:
            path = marker.parent / f'basis_K{rank}.pt'
            saved = load_checkpoint(path, map_location='cpu', weights_only=False)
            basis_rows.append(dict(fold_id=contract['fold'], seed=contract['seed'], branch=contract['branch'],
                track=contract['track'], K=rank, function_rank90=record['function_rank90'],
                function_scale=record['function_scale'], construction_wall_seconds=record['construction_wall_seconds'],
                checkpoint=str(path), checkpoint_sha256=digest(path), **saved['info']))
    write_csv(root / 'phaseC2_future_basis.csv', basis_rows)
    write_csv(root / 'phaseC2_future_reconstruction.csv', reconstruction)
    write_csv(root / 'm6_aer_F_basis.csv', [row for row in basis_rows if row['branch'] == 'm6'])
    write_csv(root / 'm6_aer_F_reconstruction.csv', [row for row in reconstruction if row['branch'] == 'm6'])


def train_adaptation(config: dict, root: Path, device: torch.device) -> dict:
    lock_path = root / 'FUTURE_MODEL_LOCK.json'
    if lock_path.exists():
        old = read_json(lock_path)
        assert old['status'] == 'locked'
        verify_hashes(old['artifact_hashes']); verify_hashes(old['checkpoint_hashes'])
        return old
    completed = read_json(root / 'FUTURE_BASES_COMPLETED.json')
    verify_hashes(completed['artifact_hashes'])
    checkpoints, artifacts = {}, {}
    for track in TRACKS:
        for fold in FOLDS:
            for seed in SEEDS:
                for branch in BRANCHES:
                    exp = FutureAdaptationExperiment(config, fold, seed, branch, track, device)
                    train, validation = exp.training_cases(), exp.validation_cases()
                    for kind in kinds(branch, track):
                        model = exp.fit_controller(kind, train, validation)
                        directory = exp.output / 'models' / kind
                        path = directory / 'best_checkpoint.pt'
                        checkpoints[str(path)] = digest(path)
                        for name in ('completed.json', 'best_validation.csv'):
                            item = directory / name
                            artifacts[str(item)] = digest(item)
                        write_json(root / 'FUTURE_ADAPTATION_PROGRESS.json', dict(at=timestamp(),
                            completed_fits=len(checkpoints), total_fits=81, fold=fold, seed=seed, branch=branch, track=track, kind=kind))
                        del model
                    del exp, train, validation
                    torch.cuda.empty_cache()
    assert len(checkpoints) == 81
    for name in ('AER_SELECTION.json', 'LDF_SOURCE_COMPLETED.json', 'LDF_CURRENT_MODEL_LOCK.json',
                 'F_BASIS_MAIN_SELECTION.json', 'FUTURE_BASES_COMPLETED.json', 'PART_C_PROTOCOL_LOCK.json'):
        path = root / name
        artifacts[str(path)] = digest(path)
    record = dict(status='locked', at=timestamp(), checkpoint_hashes=checkpoints, artifact_hashes=artifacts,
        no_own_fold_test_scores_used_for_selection=True,
        global_cross_fold_group_exclusion_claimed=False,
        selection_scope='pooled rolling validation; selection-conditional exploratory development results',
        all_primary_and_secondary_models_fixed=True, old_meta_test_used=False)
    write_json(lock_path, record)
    return record


def evaluate(config: dict, root: Path, device: torch.device) -> None:
    lock = read_json(root / 'FUTURE_MODEL_LOCK.json')
    assert lock['status'] == 'locked'
    verify_hashes(lock['artifact_hashes']); verify_hashes(lock['checkpoint_hashes'])
    from src.body.evaluation.reaching_phasec2_future_benchmark import run as benchmark
    benchmark(config)
    rows = []
    for track in TRACKS:
        for fold in FOLDS:
            for seed in SEEDS:
                for branch in BRANCHES:
                    exp = FutureAdaptationExperiment(config, fold, seed, branch, track, device)
                    models = {kind: exp.fit_controller(kind) for kind in kinds(branch, track)}
                    rows.extend(exp.evaluate(models))
                    write_csv(root / 'phaseC2_future_runs.csv', rows)
                    del exp, models
                    torch.cuda.empty_cache()
    mapping = dict(latent_direct_future_runs='ldf_aer', m6_aer_sharedF='m6_aer_sharedF',
                   m6_aer_contextF='m6_aer_contextF')
    for name, prefix in mapping.items():
        write_csv(root / (name+'.csv'), [row for row in rows if row['method'].startswith(prefix)])
    names = ['phaseC2_future_runs.csv']+[name+'.csv' for name in mapping]
    write_json(root / 'FUTURE_PREDICTIONS_COMPLETED.json', dict(status='completed', at=timestamp(),
        rows=len(rows), artifact_hashes={str(root/name): digest(root/name) for name in names},
        model_lock_sha256=digest(root / 'FUTURE_MODEL_LOCK.json'),
        full_phaseC2_completed=False, independent_audit_pending=True))
    from src.body.evaluation.reaching_phasec2_frozen_future import run as frozen_paths
    frozen_paths(config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('sources', 'current', 'bases', 'adaptation', 'evaluation', 'all'), required=True)
    args = parser.parse_args()
    config, _ = load_config('configs/reaching/phaseC2_part_c.yaml')
    root, _ = require_future_selection(config)
    # Sealing and actual CUDA contract checks must precede any real source fit.
    proof = read_json(root / 'FUTURE_CPU_VERIFICATION.json')
    assert proof['status'] == 'passed'
    verify_hashes(proof['artifact_hashes'])
    from src.body.trainers.reaching_phasec2_future_gpu_contract import gpu_contract
    gpu = gpu_contract(config, root / 'FUTURE_CPU_VERIFICATION.json')
    assert gpu['status'] == 'passed' and gpu['cpu_proof_sha256'] == digest(root / 'FUTURE_CPU_VERIFICATION.json')
    if not torch.cuda.is_available():
        raise RuntimeError('Formal future experiments require an allocated server GPU')
    device = torch.device('cuda')
    for stage, function in (('sources', train_sources), ('current', train_current), ('bases', construct_bases),
                            ('adaptation', train_adaptation), ('evaluation', evaluate)):
        if args.stage in (stage, 'all'):
            function(config, root, device)


if __name__ == '__main__':
    main()
