"""Prespecified duration sensitivity, complete design lock, and exposed late-session audit."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec2_frozen_future import run as frozen_paths
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_future_adaptation import FutureAdaptationExperiment
from src.body.trainers.run_reaching_phasec2_future import kinds


def evaluate_models(config: dict, *, retrospective: bool) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError('Final predictions require an allocated server GPU')
    root = Path(config['outputs']['phaseC2_root']).resolve()
    if retrospective:
        lock = read_json(root / 'PHASEC2_FINAL_MODEL_LOCK.json')
        assert lock['status'] == 'locked'
        verify_hashes(lock['artifact_hashes']); verify_hashes(lock['checkpoint_hashes'])
    else:
        audit = read_json(root / 'FUTURE_INDEPENDENT_VERIFICATION.json')
        assert audit['status'] == 'passed'
        verify_hashes(audit['artifact_hashes'])
    role = 'retrospective_reserved' if retrospective else 'fold_test'
    rows = frozen_paths(config, role=role, sensitivity=not retrospective)
    for fold in (('fold3',) if retrospective else ('fold1', 'fold2', 'fold3')):
        for seed in (0, 1, 2):
            for branch in ('m6', 'ldf'):
                exp = FutureAdaptationExperiment(config, fold, seed, branch, 'main', torch.device('cuda'))
                models = {kind: exp.fit_controller(kind) for kind in kinds(branch, 'main')}
                future = exp.evaluate(models, role=role,
                    seconds_values=(60, 30) if retrospective else (5, 15, 120),
                    styles=('first', 'random') if retrospective else ('first',))
                rows.extend(dict(row, context_duration_outside_training=not retrospective) for row in future)
                del exp, models
                torch.cuda.empty_cache()
    name = 'retrospective_old_metatest' if retrospective else 'phaseC2_context_duration_sensitivity'
    table = root / (name+'.csv')
    write_csv(table, rows)
    write_json(root / (name.upper()+'_COMPLETED.json'), dict(status='completed', at=timestamp(),
        table_sha256=digest(table), artifact_hashes={str(table): digest(table)}, rows=len(rows),
        source_checkpoint_refit=False, model_or_basis_selection=False, independent_audit_pending=True,
        previously_exposed=retrospective, confirmatory=False))


def lock_models(root: Path) -> None:
    path = root / 'PHASEC2_FINAL_MODEL_LOCK.json'
    if path.exists():
        record = read_json(path)
        assert record['status'] == 'locked'
        verify_hashes(record['artifact_hashes']); verify_hashes(record['checkpoint_hashes'])
    else:
        # These are actual completed analyses and reviews, not placeholder flags.
        required = ['PART_A_REPORT_COMPLETED.json', 'PART_A_REVIEW.md', 'PART_B_REPORT_COMPLETED.json',
            'PART_B_REVIEW.md', 'FUTURE_INDEPENDENT_VERIFICATION.json', 'FUTURE_STATISTICS_AND_FIGURES_COMPLETED.json',
            'PART_C_REVIEW.md', 'CONTEXT_DURATION_INDEPENDENT_VERIFICATION.json',
            'PHASEC2_CONTEXT_DURATION_SENSITIVITY_COMPLETED.json', 'FUTURE_COST_ACCOUNTING_COMPLETED.json',
            'PHASEC2_PROTOCOL_LOCK.json', 'PART_C_PROTOCOL_LOCK.json']
        artifacts, checkpoints = {}, {}
        for name in required:
            item = root / name
            if not item.exists():
                raise PermissionError(f'Complete the actual development analysis/review first: {name}')
            artifacts[str(item)] = digest(item)
            if item.suffix == '.json':
                saved = read_json(item)
                if 'artifact_hashes' in saved:
                    verify_hashes(saved['artifact_hashes'])
                    artifacts.update(saved['artifact_hashes'])
        for name in ('FUTURE_MODEL_LOCK.json', 'LDF_CURRENT_MODEL_LOCK.json', 'LDF_SOURCE_COMPLETED.json',
                     'AER_SELECTION.json', 'PART_A_TRAINING_COMPLETED.json'):
            item = root / name
            saved = read_json(item)
            verify_hashes(saved['checkpoint_hashes'])
            checkpoints.update(saved['checkpoint_hashes'])
            artifacts[str(item)] = digest(item)
        for item in (Path(__file__).resolve(), Path('src/body/evaluation/reaching_phasec2_frozen_future.py').resolve(),
                     Path('src/body/trainers/reaching_phasec2_future_adaptation.py').resolve()):
            artifacts[str(item)] = digest(item)
        record = dict(status='locked', at=timestamp(), artifact_hashes=artifacts, checkpoint_hashes=checkpoints,
            retrospective_fold='fold3', seeds=[0, 1, 2], retrospective_sessions=12,
            all_development_decisions_completed=True, include_structural_24_output_current=True,
            previously_exposed=True, confirmatory=False, optional_joint=False, optional_Loco=False,
            no_retrospective_results_used_for_any_choice=True)
        write_json(path, record)
    # The shared data-access gate accepts this real C.2 final lock through its legacy filename.
    gate = root / 'RETROSPECTIVE_MODEL_LOCK.json'
    expected = dict(status='locked', artifact_hashes={str(path): digest(path)},
        actual_C2_final_model_lock=str(path), previously_exposed=True, confirmatory=False)
    if gate.exists():
        assert read_json(gate) == expected
    else:
        write_json(gate, expected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('sensitivity', 'lock', 'retrospective'), required=True)
    args = parser.parse_args()
    config, _ = load_config('configs/reaching/phaseC2_part_c.yaml')
    root = Path(config['outputs']['phaseC2_root']).resolve()
    if args.stage == 'lock':
        lock_models(root)
    else:
        evaluate_models(config, retrospective=args.stage == 'retrospective')


if __name__ == '__main__':
    main()
