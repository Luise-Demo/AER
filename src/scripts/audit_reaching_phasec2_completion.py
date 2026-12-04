"""Reject partial completion of the full requested C.2 experiment and report."""
from __future__ import annotations

from pathlib import Path
import re
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    required = ['PHASEC2_PROVENANCE_AUDIT.json', 'phaseC2_development_folds.csv',
        'm3_m6_e1_control.csv', 'm3_m6_representation_diagnostics.csv', 'aer_screen_runs.csv',
        'aer_finalists.csv', 'aer_parameter_accounting.csv', 'aer_channel_diagnostics.csv',
        'aer_coefficient_stability.csv', 'AER_SELECTION.json', 'm3_aer_runs.csv', 'm6_aer_runs.csv',
        'latent_direct_future_runs.csv', 'm6_aer_F_basis.csv', 'm6_aer_F_reconstruction.csv',
        'm6_aer_sharedF.csv', 'm6_aer_contextF.csv', 'phaseC2_attribution_ladder.csv',
        'phaseC2_future_structural_comparison.csv', 'retrospective_old_metatest.csv',
        'optional_loco_transfer.csv', 'phaseC2_context_duration_sensitivity.csv',
        'phaseC2_future_cost_accounting.csv', 'phaseC2_future_gpu_benchmark.csv',
        'aer_detailed_cost_accounting.csv', 'phaseC2_current_gpu_benchmark.csv',
        'A1_M3_vs_M6_E1_current.png', 'A2_M3_vs_M6_AER_current.png', 'A3_AER_location_screen.png',
        'A4_AER_budget_curve.png', 'A5_channel_diag_vs_offdiag.png', 'A6_AER_covariance_mismatch.png',
        'A7_AER_probe_transfer.png', 'F1_attribution_ladder.png', 'F2_identity_vs_F0_vs_ContextF.png',
        'F3_ContextF_vs_SharedF.png', 'F4_explicitF_vs_latent_direct_future.png',
        'PART_A_REVIEW.md', 'PART_B_REVIEW.md', 'PART_C_REVIEW.md', 'FINAL_REPORT_REVIEW.md',
        'ROLLING_SELECTION_SCOPE.md', 'ROLLING_SELECTION_SCOPE_AUDIT.json', 'F_GATE_INTERPRETATION.md',
        'AER_CONTEXT_SPECIFICITY_LIMIT.md', 'aer_selected_code_variation.csv', 'AER_SELECTED_CODE_VARIATION.json',
        'H0_NUMERICAL_AUDIT_REVISION.md', 'H0_PRECISION_DIAGNOSIS.json', 'FUTURE_H0_CROSSRUN_INVENTORY.json',
        'PHASEC2_M3_M6_AND_AER_REPORT.md', 'FINAL_REPORT_TABLES.md',
        'CONTEXT_DURATION_REPORT_EVIDENCE.json', 'RETROSPECTIVE_REPORT_EVIDENCE.json',
        'RETROSPECTIVE_CURRENT_STATISTICS.json']
    artifacts = {}
    for name in required:
        path = root / name
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f'C.2 is incomplete: missing {name}')
        artifacts[str(path)] = digest(path)
    markers = ['PART_A_REPORT_COMPLETED.json', 'AER_BASE_INDEPENDENT_VERIFICATION.json',
        'AER_FACTORIAL_INDEPENDENT_VERIFICATION.json', 'AER_DETAILED_COST_AUDIT.json',
        'PART_B_REPORT_COMPLETED.json', 'FUTURE_INDEPENDENT_VERIFICATION.json',
        'FUTURE_STATISTICS_AND_FIGURES_COMPLETED.json', 'FUTURE_COST_ACCOUNTING_COMPLETED.json',
        'CONTEXT_DURATION_INDEPENDENT_VERIFICATION.json', 'RETROSPECTIVE_INDEPENDENT_VERIFICATION.json',
        'CONTEXT_DURATION_REPORT_EVIDENCE.json', 'RETROSPECTIVE_REPORT_EVIDENCE.json',
        'RETROSPECTIVE_CURRENT_STATISTICS.json']
    for name in markers:
        path = root / name
        record = read_json(path)
        assert record['status'] in ('passed', 'completed')
        verify_hashes(record['artifact_hashes'])
        if 'checkpoint_hashes' in record:
            verify_hashes(record['checkpoint_hashes'])
        artifacts[str(path)] = digest(path)
    for name in ('AER_SELECTION.json', 'F_BASIS_MAIN_SELECTION.json', 'FUTURE_MODEL_LOCK.json',
                 'LDF_CURRENT_MODEL_LOCK.json', 'PHASEC2_FINAL_MODEL_LOCK.json'):
        path = root / name
        lock = read_json(path)
        assert lock['status'] == 'locked'
        verify_hashes(lock['artifact_hashes'])
        if 'checkpoint_hashes' in lock:
            verify_hashes(lock['checkpoint_hashes'])
        artifacts[str(path)] = digest(path)
    report = (root / 'PHASEC2_M3_M6_AND_AER_REPORT.md').read_text()
    questions = [int(value) for value in re.findall(r'^([0-9]+)\.\s+', report, flags=re.MULTILINE)]
    assert questions == list(range(1, 41)), 'Address the40 requested questions explicitly and in order'
    assert 'previously exposed' in report and 'non-confirmatory' in report
    old = pd.read_csv(root / 'retrospective_old_metatest.csv')
    folds = pd.read_csv(root / 'phaseC2_development_folds.csv')
    reserved = set(folds[folds.role.eq('retrospective_reserved')].session_id)
    assert set(old.session_id) == reserved and len(reserved) == 12
    assert set(old.fold_id) == {'fold3'} and set(old.seed) == {0, 1, 2}
    selection = read_json(root / 'AER_SELECTION.json')
    assert {arm['id'] for arm in selection['high_capacity_arms'].values()} <= set(old.method)
    optional = pd.read_csv(root / 'optional_loco_transfer.csv')
    assert set(optional.status) == {'not_run'} and not optional.metric_available.any()
    final_lock = read_json(root / 'PHASEC2_FINAL_MODEL_LOCK.json')
    accesses = root / 'session_access.jsonl'
    retrospective_accesses = 0
    with accesses.open() as handle:
        from src.body.utils import artifact_json as json
        for line in handle:
            item = json.loads(line)
            if item['role'] == 'retrospective_reserved':
                assert item['at'] >= final_lock['at']
                assert item['purpose'] == 'retrospective_evaluation' and item['fold_id'] == 'fold3'
                retrospective_accesses += 1
    assert retrospective_accesses > 0
    artifacts[str(accesses)] = digest(accesses)
    artifacts[str(Path(__file__).resolve())] = digest(Path(__file__))
    write_json(root / 'PHASEC2_COMPLETED.json', dict(status='completed', at=timestamp(),
        artifact_hashes=artifacts, explicit_question_answers=40, required_figures=11,
        retrospective_accesses=retrospective_accesses, all_retrospective_access_after_final_lock=True,
        retrospective_previously_exposed_nonconfirmatory=True, optional_Loco_not_run=True,
        all_mandatory_experiments_audits_and_report_completed=True))
    print('Full Phase C.2 completion audit passed', flush=True)


if __name__ == '__main__':
    main()
