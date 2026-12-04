"""Complete the registered seed-0 E grid, then add two seeds to three finalists."""
from __future__ import annotations

import argparse
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment, encoder_plan


def require_part_a_review(root: Path) -> dict[str, str]:
    decision = read_json(root / 'PART_A_DECISIONS.json')
    if decision['status'] != 'part_a_complete' or decision['old_meta_test_used']:
        raise RuntimeError('Completed development-only Part A is required')
    if not (root / 'PART_A_REVIEW.md').is_file():
        raise RuntimeError('Review actual Part A report and figures before E implementation')
    for name, expected in decision['artifact_hashes'].items():
        if digest(Path(name)) != expected:
            raise RuntimeError(f'Part A evidence changed: {name}')
    return {str(root / name): digest(root / name) for name in
            ('PART_A_DECISIONS.json', 'PART_A_REVIEW.md', 'PART_B_EXECUTION_PROTOCOL.md',
             'PART_B_RANK_BUDGET_RESOLUTION.md')}


def shortlist_scores(rows: list[dict], plan: list[dict], parameter_counts: dict[str, int],
                     expected_sessions: set[str]) -> tuple[list[dict], list[dict]]:
    frame = pd.DataFrame(rows)
    if not len(frame) or set(frame.horizon_ms) != {0} or set(frame.seed) != {0}:
        raise ValueError('The E screen accepts seed-0 current scores only')
    frame = frame[(frame.context_seconds == 60) & (frame.context_style == 'first')]
    if frame.duplicated(['method', 'session_id']).any():
        raise ValueError('Duplicate primary E screen cells')
    records = []
    for arm in plan:
        data = frame[frame.method == arm['id']]
        eligible = set(data.session_id) == expected_sessions and np.isfinite(data.mean_r2).all()
        records.append(dict(arm=arm, eligible=bool(eligible), sessions=len(data),
            mean_current_r2=float(data.mean_r2.mean()) if eligible else None,
            shared_adapter_parameters=parameter_counts.get(arm['id'])))
    ordered = sorted([r for r in records if r['eligible']],
        key=lambda r: (-r['mean_current_r2'], r['shared_adapter_parameters'], r['arm']['rank'], r['arm']['id']))
    selected = []
    for budget in (6, 11):
        matches = [r for r in ordered if r['arm']['dof'] == budget]
        if not matches:
            raise RuntimeError(f'No fully evaluated E candidate for budget {budget}')
        selected.append(matches[0])
    locations = {r['arm']['location'] for r in selected}
    other = [r for r in ordered if r['arm']['location'] not in locations]
    if not other:
        raise RuntimeError('No additional location has complete screen evidence')
    selected.append(other[0])
    return [r['arm'] for r in selected], records


def campaign(config: dict, plan: list[dict], seeds: list[int]) -> tuple[list[dict], dict, list[dict]]:
    root = Path(config['outputs']['phaseC1_root']).resolve()
    all_rows, checkpoints, failures = [], {}, []
    for fold in ('fold1', 'fold2', 'fold3'):
        exp = EncoderExperiment(config, fold, torch.device('cuda'))
        for seed in seeds:
            for arm in plan:
                directory = exp.output / 'models' / arm['id'] / f'seed{seed}'
                failure_path = directory / 'numerical_failure.json'
                if failure_path.exists():
                    failures.append(read_json(failure_path)); continue
                model = exp.model(arm, seed)
                try:
                    path = exp.fit(model, arm, seed)
                    rows = exp.evaluate_current(model, arm, seed)
                except FloatingPointError as exc:
                    # Numerical failures are outcomes; implementation/IO errors stop the campaign.
                    failure = dict(at=timestamp(), fold_id=fold, seed=seed, arm=arm,
                        status='numerical_failure', error=str(exc), traceback=traceback.format_exc(),
                        trainer_sha256=digest(Path('src/body/trainers/reaching_phasec1_encoder.py')),
                        model_sha256=digest(Path('src/body/models/reaching_phasec1_encoder.py')))
                    write_json(failure_path, failure); failures.append(failure)
                    print(f'Preserved numerical failure: {fold} {arm["id"]} seed={seed}: {exc}', flush=True)
                    del model
                    torch.cuda.empty_cache()
                    continue
                all_rows.extend(rows); checkpoints[str(path)] = digest(path)
                print(f'Completed E current: {fold} {arm["id"]} seed={seed}', flush=True)
                del model
        del exp
        torch.cuda.empty_cache()
    return all_rows, checkpoints, failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_part_b.yaml')
    parser.add_argument('--stage', choices=('screen', 'followup', 'all_training'), default='all_training')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    root = Path(config['outputs']['phaseC1_root']).resolve()
    dependencies = require_part_a_review(root)
    if not torch.cuda.is_available():
        raise RuntimeError('Formal Part B requires an available CUDA device')
    priority = read_json(root / 'PART_A_DECISIONS.json')['priority']
    plan = encoder_plan(config['phaseC1_partB'], priority)
    if len(plan) != 72 or len({a['id'] for a in plan}) != 72:
        raise RuntimeError('Incomplete E grid')
    plan_path = root / 'PART_B_SCREEN_PLAN.json'
    contract = dict(arms=plan, seed=0, folds=['fold1', 'fold2', 'fold3'],
                    dependencies=dependencies, config_sha256=digest(Path(args.config)))
    if plan_path.exists():
        if read_json(plan_path) != contract:
            raise RuntimeError('Frozen screen plan changed')
    else:
        write_json(plan_path, contract)
    shortlist_path = root / 'PART_B_SHORTLIST.json'
    if args.stage in ('screen', 'all_training'):
        rows, checkpoints, failures = campaign(config, plan, [0])
        parameter_counts = {}
        for path in checkpoints:
            record = read_json(Path(path).parent / 'completed.json')
            parameter_counts[record['arm']['id']] = record['final_modulation_audit']['shared_adapter_parameters']
        folds = pd.read_csv(root / 'phaseC1_development_folds.csv')
        expected = set(folds[folds.role == 'fold_test'].session_id)
        selected, scores = shortlist_scores(rows, plan, parameter_counts, expected)
        write_csv(root / 'e_adapter_v2_screen_runs.csv', rows)
        selection = dict(status='shortlisted_not_final_E_lock', arms=selected, scores=scores,
            failures=failures, checkpoint_hashes=checkpoints,
            screen_table_sha256=digest(root / 'e_adapter_v2_screen_runs.csv'),
            rule=config['phaseC1_partB']['shortlist_rule'], selection_horizon_ms=0,
            old_meta_test_used=False, at=timestamp())
        if shortlist_path.exists():
            old = read_json(shortlist_path)
            if old['arms'] != selected or old['checkpoint_hashes'] != checkpoints:
                raise RuntimeError('Existing shortlist changed')
        else:
            write_json(shortlist_path, selection)
        write_json(root / 'PART_B_SCREEN_COMPLETED.json', dict(status='completed', at=timestamp(),
            planned_fits=216, completed_fits=len(checkpoints), numerical_failures=len(failures),
            shortlist_sha256=digest(shortlist_path), table_sha256=digest(root / 'e_adapter_v2_screen_runs.csv')))
        print('E screen completed; shortlist is provisional until three-seed and decoder diagnostics.', flush=True)
    if args.stage in ('followup', 'all_training'):
        shortlist = read_json(shortlist_path)
        for path, expected in shortlist['checkpoint_hashes'].items():
            if digest(Path(path)) != expected:
                raise RuntimeError('Shortlisted screen checkpoint changed')
        rows, checkpoints, failures = campaign(config, shortlist['arms'], [1, 2])
        write_csv(root / 'e_adapter_v2_followup_runs.csv', rows)
        screen = pd.read_csv(root / 'e_adapter_v2_screen_runs.csv')
        combined = pd.concat([screen, pd.DataFrame(rows)], ignore_index=True)
        write_csv(root / 'e_adapter_v2_runs.csv', combined.to_dict('records'))
        write_json(root / 'PART_B_TRAINING_COMPLETED.json', dict(status='completed', at=timestamp(),
            followup_planned_fits=18, followup_completed_fits=len(checkpoints), failures=failures,
            checkpoint_hashes={**shortlist['checkpoint_hashes'], **checkpoints},
            table_sha256=digest(root / 'e_adapter_v2_runs.csv'), shortlist_sha256=digest(shortlist_path),
            representation_and_decoder_diagnostics_required=True, E_architecture_not_yet_locked=True))
        print('Part B training completed; representation/decoder diagnostics and final E lock remain.', flush=True)


if __name__ == '__main__':
    main()
