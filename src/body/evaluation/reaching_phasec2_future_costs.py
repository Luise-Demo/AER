"""Count source/AER/oracle/basis/controller costs without double-counting shared fits."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def run() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    timing_marker = root / 'FUTURE_GPU_BENCHMARK_COMPLETED.json'
    timing = read_json(timing_marker)
    assert timing['status'] == 'completed'
    verify_hashes(timing['artifact_hashes'])
    lock = read_json(root / 'FUTURE_MODEL_LOCK.json')
    assert lock['status'] == 'locked'
    verify_hashes(lock['checkpoint_hashes'])
    selection = read_json(root / 'AER_SELECTION.json')
    sources = read_json(root / 'PHASEC2_PROVENANCE_AUDIT.json')['models']
    rows, artifacts = [], {str(timing_marker): digest(timing_marker)}
    for filename in lock['checkpoint_hashes']:
        checkpoint = Path(filename)
        directory = checkpoint.parents[2]
        record_path = checkpoint.parent / 'completed.json'
        record = read_json(record_path)
        construction_path = directory / 'BASIS_CONSTRUCTION_COMPLETED.json'
        construction = read_json(construction_path)
        spec = construction['contract']
        fold, branch, seed, track = (spec[key] for key in ('fold', 'branch', 'seed', 'track'))
        kind = checkpoint.parent.name
        if branch == 'm6':
            source = next(r for r in sources if r['model'] == 'M6' and r['seed'] == seed)
            history = Path(source['checkpoint']).parent / 'training_history.json'
            source_epochs = len(read_json(history)) if history.exists() else None
            source_seconds = None
            source_timing_scope = 'historical source training wall time was not recorded'
            arm = selection['selected_arms']['m6']
            current_path = root / fold / 'partB/models' / arm['id'] / f'seed{seed}/completed.json'
        else:
            source_path = root / 'ldf_source' / f'seed{seed}/completed.json'
            source = read_json(source_path)
            source_epochs, source_seconds = source['epochs'], source['offline_seconds']
            source_timing_scope = 'epoch training/validation per seed; shared across folds; initial dataset preparation excluded'
            arm = read_json(root / 'LDF_CURRENT_MODEL_LOCK.json')['arm']
            current_path = root / fold / 'partC/ldf_current/models' / arm['id'] / f'seed{seed}/completed.json'
            artifacts[str(source_path)] = digest(source_path)
        current = read_json(current_path)
        row = dict(fold_id=fold, branch=branch, track=track, seed=seed, kind=kind,
            K=record['contract']['adaptation']['K'], source_parameters=33314 if branch == 'm6' else 35506,
            source_epochs=source_epochs, source_seconds=source_seconds, source_time_scope=source_timing_scope,
            AER_method=arm['id'], AER_current_outputs=arm['dof'], AER_training_seconds=current['offline_training_seconds'],
            AER_time_scope='one current fit per fold/seed/branch, shared across tracks and future paths',
            oracle_parameters_per_session=1072 if branch == 'm6' else 272,
            oracle_sessions=len(construction['basis_oracle_sessions'])+len(construction['selection_oracle_sessions']),
            oracle_training_seconds=construction['oracle_fit_cumulative_seconds'],
            oracle_query_state_cache_seconds=construction['oracle_state_cache_creation_seconds'],
            basis_build_seconds=construction['basis_build_seconds'],
            held_validation_reconstruction_seconds=construction['held_validation_reconstruction_seconds'],
            construction_wall_seconds_final_invocation=construction['construction_wall_seconds'],
            construction_wall_includes_oracles_and_caches_do_not_add=True,
            basis_time_scope='one construction per fold/seed/branch/track, shared across controller kinds',
            context_adaptation_seconds=record['offline_seconds'], context_adaptation_epochs=record['epochs'],
            adaptation_case_cache_creation_seconds=sum(read_json(path)['case_creation_wall_seconds']
                for path in (directory / 'adaptation_cases').glob('*.json')),
            adaptation_case_cache_scope='one cache per fold/seed/branch/track; shared across controller kinds',
            shared_future_parameters=record['learned_future_parameters'],
            frozen_callable_basis_values=record['callable_basis_values'],
            target_specific_future_outputs=record['target_specific_future_outputs'],
            empirical_neural_values_outside_learned_budget=192,
            current_active_outputs=arm['dof'], future_active_outputs=arm['dof']+record['target_specific_future_outputs'],
            checkpoint=str(checkpoint), GPU_timing_table=str(root / 'phaseC2_future_gpu_benchmark.csv'))
        rows.append(row)
        for path in (record_path, construction_path, current_path):
            artifacts[str(path)] = digest(path)
    assert len(rows) == 81
    table = root / 'phaseC2_future_cost_accounting.csv'
    write_csv(table, rows); artifacts[str(table)] = digest(table)
    output = root / 'FUTURE_COST_ACCOUNTING_COMPLETED.json'
    write_json(output, dict(status='completed', at=timestamp(), artifact_hashes=artifacts,
        historical_M6_source_wall_time_missing=True, shared_fit_costs_repeat_in_rows_do_not_sum=True,
        offline_costs_and_runtime_costs_separate=True, rows=len(rows)))


if __name__ == '__main__':
    run()
