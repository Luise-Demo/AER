"""Registered retained AER followups, current-only lock, and paired fold-test evaluation."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec2_aer_plan import retained_plan, select_final_aer
from src.body.evaluation.reaching_phasec2_capture_mechanism import capture_mechanism
from src.body.evaluation.reaching_phasec2_mechanism import coefficient_stability
from src.body.trainers.reaching_phasec import restore
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_aer import AERExperiment


def fit_and_lock(config: dict, root: Path, plan: list[dict], proof: Path) -> dict:
    lock_path = root / 'AER_SELECTION.json'
    if lock_path.exists():
        lock = read_json(lock_path)
        assert lock['status'] == 'locked' and lock['retained_arms'] == plan
        verify_hashes(lock['artifact_hashes']); verify_hashes(lock['checkpoint_hashes'])
        return lock
    if any(root.glob('fold*/partB/evaluations_current/*/seed*/*.json')):
        raise RuntimeError('Fold-test predictions must follow the current-only selection lock')
    base = [a for a in plan if a['dof'] == 6 and a['location'] in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4')]
    combination = [a for a in plan if a['dof'] == 6 and a not in base]
    expanded = [a for a in plan if a['dof'] in (12, 24)]
    fullhyper = [a for a in plan if a['location'] == 'FullHyper']
    stages = [('reuse_base_seed0', base, [0]), ('eligible_combinations_seed0', combination, [0]),
              ('budget_expansion_seed0', expanded, [0]), ('FullHyper_seed0', fullhyper, [0]),
              ('all_retained_seed_replication', plan, [1, 2])]
    rows, checkpoints, artifacts, counts = [], {}, {}, {}
    for stage, arms, seeds in stages:
        for fold in ('fold1', 'fold2', 'fold3'):
            if not arms:
                continue
            exp = AERExperiment(config, fold, torch.device('cuda'))
            for seed in seeds:
                for arm in arms:
                    model = exp.model(arm, seed)
                    path = exp.fit(model, arm, seed)
                    validation = path.parent / 'best_validation.csv'
                    local = pd.read_csv(validation).to_dict('records')
                    rows.extend(dict(**r, fold_id=fold, source_family=arm['base'], seed=seed,
                        method=arm['id'], location=arm['location'], rank=arm['rank'], dof=arm['dof'],
                        selection_split='validation') for r in local)
                    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    if arm['id'] in counts:
                        assert count == counts[arm['id']]
                    counts[arm['id']] = count
                    checkpoints[str(path)] = digest(path)
                    artifacts[str(validation)] = digest(validation)
                    write_csv(root / 'aer_retained_validation.csv', rows)
                    extended_rows = [r for r in rows if not (r['seed'] == 0 and r['dof'] == 6
                        and r['location'] in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'))]
                    if extended_rows:
                        write_csv(root / 'aer_extended_screen_runs.csv', extended_rows)
                    write_json(root / 'AER_FOLLOWUP_PROGRESS.json', dict(at=timestamp(), stage=stage,
                        completed_retained_fits=len(checkpoints), total_retained_fits=len(plan)*9,
                        fold=fold, method=arm['id'], seed=seed, fold_test_evaluations=0))
                    del model
            del exp
            torch.cuda.empty_cache()
    assert len(checkpoints) == len(plan)*9
    decision = select_final_aer(pd.DataFrame(rows), plan, counts)
    for path in (proof, root / 'AER_BASE_SCREEN_SELECTION.json', root / 'AER_BASE_REVIEW.md',
                 root / 'aer_retained_validation.csv', root / 'aer_extended_screen_runs.csv'):
        artifacts[str(path)] = digest(path)
    lock = dict(status='locked', at=timestamp(), **decision, retained_arms=plan,
                artifact_hashes=artifacts, checkpoint_hashes=checkpoints)
    write_json(lock_path, lock)
    print('Current-only common AER winner locked:', decision['selected_common'], flush=True)
    return lock


def evaluate(config: dict, root: Path, plan: list[dict], lock: dict) -> None:
    rows, channels, codes, artifacts, accounting = [], [], [], {}, []
    completed_path = root / 'AER_FACTORIAL_COMPLETED.json'
    if completed_path.exists():
        completed = read_json(completed_path)
        assert completed['status'] == 'completed'
        verify_hashes(completed['artifact_hashes'])
        return
    for fold in ('fold1', 'fold2', 'fold3'):
        exp = AERExperiment(config, fold, torch.device('cuda'))
        for arm in plan:
            for seed in (0, 1, 2):
                model = exp.model(arm, seed)
                path = exp.output / 'models' / arm['id'] / f'seed{seed}/best_checkpoint.pt'
                assert digest(path) == lock['checkpoint_hashes'][str(path)]
                restore(path, model, exp.device)
                local = exp.evaluate_current(model, arm, seed)
                local = [dict(**r, source_family=arm['base']) for r in local]
                rows.extend(local)
                channel, code, hashes = capture_mechanism(exp, model, arm, seed, local)
                channels.extend(channel); codes.extend(code); artifacts.update(hashes)
                audit = model.modulation_audit()
                audit_path = path.parent / 'final_modulation_audit.json'
                if audit_path.exists():
                    audit = read_json(audit_path)
                else:
                    write_json(audit_path, audit)
                artifacts[str(audit_path)] = digest(audit_path)
                accounting.append(dict(fold_id=fold, seed=seed, method=arm['id'], source_family=arm['base'],
                    location=arm['location'], rank=arm['rank'], target_specific_coefficients=arm['dof'],
                    current_active_coefficients=audit['current_active_output_count'], future_active_coefficients=0,
                    frozen_base_parameters=audit['frozen_base_parameters'],
                    shared_adapter_parameters=audit['shared_adapter_parameters'],
                    effective_modulation_dimension_upper_bound=audit['effective_modulation_dimension_upper_bound'],
                    modulation_audit=str(audit_path), actual_context_inference_timing='saved in prediction markers',
                    representative_query_latency_table=str(root / 'phaseC2_current_gpu_benchmark.csv'),
                    query_latency_scope='actual common GPU benchmark, fold1 seed0; not separately timed per checkpoint'))
                write_csv(root / 'aer_finalists.csv', rows)
                write_json(root / 'AER_FACTORIAL_PROGRESS.json', dict(at=timestamp(),
                    completed_models=len(accounting), total_models=len(plan)*9,
                    completed_prediction_rows=len(rows), fold=fold, method=arm['id'], seed=seed))
                del model
        del exp
        torch.cuda.empty_cache()
    write_csv(root / 'm3_aer_runs.csv', [r for r in rows if r['source_family'] == 'm3'])
    write_csv(root / 'm6_aer_runs.csv', [r for r in rows if r['source_family'] == 'm6'])
    write_csv(root / 'aer_parameter_accounting.csv', accounting)
    write_csv(root / 'aer_channel_diagnostics.csv', channels)
    write_csv(root / 'aer_context_coefficients.csv', codes)
    write_csv(root / 'aer_coefficient_stability.csv', coefficient_stability(pd.DataFrame(codes)).to_dict('records'))
    plan_path = root / 'AER_REPRESENTATION_PLAN.json'
    write_json(plan_path, dict(at=timestamp(), arms=list(lock['selected_arms'].values()),
        selection_sha256=digest(root / 'AER_SELECTION.json'), selection_used_future_or_geometry=False))
    for name in ('aer_finalists.csv', 'm3_aer_runs.csv', 'm6_aer_runs.csv', 'aer_parameter_accounting.csv',
                 'aer_channel_diagnostics.csv', 'aer_context_coefficients.csv', 'aer_coefficient_stability.csv',
                 'AER_REPRESENTATION_PLAN.json', 'AER_CURRENT_BENCHMARK_COMPLETED.json',
                 'phaseC2_current_gpu_benchmark.csv'):
        artifacts[str(root / name)] = digest(root / name)
    write_json(completed_path, dict(status='completed', at=timestamp(),
        table_sha256=digest(root / 'aer_finalists.csv'), selection_sha256=digest(root / 'AER_SELECTION.json'),
        checkpoint_hashes=lock['checkpoint_hashes'], artifact_hashes=artifacts,
        prediction_rows=len(rows), all_retained_models_evaluated=True, future_used=False))


def main() -> None:
    config, _ = load_config('configs/reaching/phaseC2_part_b.yaml')
    root = Path(config['outputs']['phaseC2_root']).resolve()
    proof = root / 'AER_EXTENDED_CPU_VERIFICATION.json'
    cpu = read_json(proof)
    assert cpu['status'] == 'passed'
    verify_hashes(cpu['artifact_hashes'])
    assert read_json(root / 'AER_BASE_INDEPENDENT_VERIFICATION.json')['status'] == 'passed'
    if not torch.cuda.is_available():
        raise RuntimeError('All formal AER followups require the allocated server GPU')
    from src.body.trainers.reaching_phasec2_aer_extended_contract import gpu_contract
    gpu_contract(config, root, proof)
    plan = retained_plan(read_json(root / 'AER_BASE_SCREEN_SELECTION.json'))
    lock = fit_and_lock(config, root, plan, proof)
    from src.body.evaluation.run_reaching_phasec2_current_benchmark import run as benchmark
    benchmark(config)
    evaluate(config, root, plan, lock)
    from src.body.evaluation.run_reaching_phasec2_representation import run
    run(config, 'aer')
    print('Retained AER fitting, current factorial, and representation extraction complete', flush=True)


if __name__ == '__main__':
    main()
