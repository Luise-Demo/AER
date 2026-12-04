"""Require reviewed reports, numerical evidence and the completed final GPU campaign."""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


TABLES = ('phaseC1_development_folds.csv', 'context_gru_knockout.csv',
    'context_gru_restricted_variants.csv', 'gru_dof_ablation.csv', 'gru_objective_ablation.csv',
    'gru_matched_backbone.csv', 'gru_representation_diagnostics.csv', 'part_a_parameter_accounting.csv',
    'e_adapter_v2_runs.csv', 'e_adapter_v2_representation_diagnostics.csv',
    'E_ADAPTER_PARAMETER_ACCOUNTING.csv', 'e_v2_decoder_diagnostic.csv',
    'e_v2_F_basis_reconstruction.csv', 'e_v2_context_F_runs.csv', 'e_v2_pure_F_gain.csv',
    'cross_horizon_generalization.csv', 'retrospective_old_metatest.csv',
    'PHASEC1_F_PARAMETER_AND_COMPUTE_ACCOUNTING.csv', 'LOCO_TRANSFER_QUALITY_DIAGNOSTIC.csv')
FIGURES = ('CONTEXT_GRU_ACTUAL_ARCHITECTURE.png', 'G1_context_gru_knockout.png',
    'G2_context_gru_restricted_modules.png', 'G3_gru_dof_curve.png', 'G4_gru_objective_ablation.png',
    'G5_mean_covariance_geometry.png', 'G6_source_linear_probe_transfer.png',
    'E1_current_R2_by_adapter_location.png', 'E2_current_gap_to_context_gru.png',
    'E3_covariance_mismatch_by_adapter.png', 'E4_parameter_efficiency.png',
    'F1_Ev2_future_gain.png', 'F2_Ev2_pure_F_gain.png', 'F3_cross_horizon_generalization.png')
REPORTS = ('CONTEXT_GRU_IMPLEMENTATION_AUDIT.md', 'context_gru_module_map.json',
    'PHASEC1_DESIGN_REVIEW.md', 'CONTEXT_GRU_ADVANTAGE_REPORT.md', 'ENCODER_ADAPTER_V2_REPORT.md',
    'EXPLICIT_F_REINTEGRATION_REPORT.md', 'FINAL_TRANSFER_REPORT.md',
    'PHASEC1_CONTEXT_GRU_AND_ENCODER_ADAPTER_REPORT.md', 'FINAL_REPORT_REVIEW.md',
    'FINAL_REPORT_LINK_VERIFICATION.json',
    'PART_A_REVIEW.md', 'PART_B_REVIEW.md', 'PART_C_REVIEW.md', 'ROLLING_ROLE_OVERLAP_NOTE.md',
    'E_ADAPTER_OPERATOR_AUDIT.md', 'E_ADAPTER_V2_SELECTION.json', 'RETROSPECTIVE_MODEL_LOCK.json',
    'LOCO_COMPATIBILITY.json', 'PART_A_STATISTICS.json', 'PART_B_STATISTICS.json',
    'PART_C_STATISTICS.json', 'RETROSPECTIVE_STATISTICS.json', 'LOCO_CONFIRMATORY_STATISTICS.json',
    'STATE_IMPROVEMENT_PURE_F_STATISTICS.json', 'LOCO_TRANSFER_QUALITY_SUMMARY.json')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs/reaching/phaseC1_encoder_adapter')
    root = Path(parser.parse_args().root).resolve()
    required = [root / name for name in (*TABLES, *FIGURES, *REPORTS)]
    missing = [str(p) for p in required if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise RuntimeError(f'Incomplete Phase C.1 artifacts: {missing}')
    final_report = root / 'PHASEC1_CONTEXT_GRU_AND_ENCODER_ADAPTER_REPORT.md'
    report = final_report.read_text()
    questions = list(map(int, re.findall(r'^###\s+(\d+)\.', report, flags=re.MULTILINE)))
    if questions != list(range(1, 41)) or any(part not in report for part in ('Part A', 'Part B', 'Part C')):
        raise AssertionError('Final report must directly answer all 40 questions and separate Parts A/B/C')
    review = (root / 'FINAL_REPORT_REVIEW.md').read_text()
    if digest(final_report) not in review:
        raise AssertionError('Final review must identify the actual reviewed report hash')
    links = read_json(root / 'FINAL_REPORT_LINK_VERIFICATION.json')
    if links['status'] != 'passed' or links['final_report_sha256'] != digest(final_report):
        raise AssertionError('Local links must be verified for the actual final report')
    verify_hashes(links['linked_artifact_hashes'])
    lock_path = root / 'RETROSPECTIVE_MODEL_LOCK.json'
    lock = read_json(lock_path)
    verify_hashes(lock['artifact_hashes'])
    prerequisite_reports = read_json(root / 'context_gru_module_map.json')['inspected_report_hashes']
    if len(prerequisite_reports) != 5:
        raise AssertionError('All five inspected prerequisite reports must be recorded')
    verify_hashes(prerequisite_reports)
    required.extend(Path(p) for p in prerequisite_reports)
    for name in ('PART_A_DECISIONS.json', 'E_ADAPTER_V2_SELECTION.json', 'PART_C_REPORT_COMPLETED.json',
                 'FINAL_TRANSFER_REPORT_COMPLETED.json'):
        marker = root / name
        verify_hashes(read_json(marker)['artifact_hashes'])
        required.append(marker)
    evidence = {}
    for name in ('ENCODER_TRAINING_INTERIM_VERIFICATION.json', 'NEW_F_BASIS_NUMERICAL_VERIFICATION.json',
                 'PART_C_NUMERICAL_VERIFICATION.json', 'FINAL_TRANSFER_NUMERICAL_VERIFICATION.json'):
        path = root / name
        record = read_json(path)
        expected_status = 'verified' if name == 'ENCODER_TRAINING_INTERIM_VERIFICATION.json' else 'passed'
        if record['status'] != expected_status:
            raise AssertionError(f'Numerical verification did not pass: {name}')
        evidence[name] = record
        required.append(path)
    if evidence['FINAL_TRANSFER_NUMERICAL_VERIFICATION.json']['final_lock_sha256'] != digest(lock_path):
        raise AssertionError('Final predictions were audited under another lock')
    if evidence['PART_C_NUMERICAL_VERIFICATION.json']['table_sha256'] != digest(root / 'e_v2_context_F_runs.csv'):
        raise AssertionError('Development comparison table changed after audit')
    canonical = [*root.glob('canonical_latents/*/validation.json'),
                 *root.glob('canonical_encoder_latents/*/validation.json')]
    if len(canonical) != 14 or any(not read_json(p)['ok'] or read_json(p)['errors'] for p in canonical):
        raise AssertionError('All 14 source-relative canonical representation contracts must pass')
    required.extend(canonical)
    queue_path = root / 'queues/final_transfer_v1/gpu_waiter_state.json'
    queue = read_json(queue_path)
    gpu = queue.get('selected_gpu', {})
    if (queue['status'] != 'completed' or queue['returncode'] != 0 or gpu.get('compute_process', True)
            or gpu['utilization'] > 10 or gpu['used_mb'] > 2048
            or gpu['total_mb']-gpu['used_mb'] < 20000):
        raise AssertionError('Final campaign must complete after a verified idle-GPU launch')
    required.append(queue_path)
    final = read_json(root / 'FINAL_TRANSFER_COMPLETED.json')
    if final['status'] != 'completed' or final['retrospective_sessions'] != 12:
        raise AssertionError('Final campaign/session coverage incomplete')
    if final['compatible_reserved_Loco_sessions']:
        required.append(root / 'loco_reserved_confirmatory.csv')
    rows = {name: len(pd.read_csv(root / name)) for name in TABLES}
    if any(value == 0 for value in rows.values()):
        raise AssertionError('A required result table is empty')
    original = Path('INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md').resolve()
    if digest(original) != '816f2e13060d4d774f395a6106927d3134a2fd2552b5dfc2af9966ed28505977':
        raise AssertionError('The original completed Phase C report changed')
    required.extend([original, root / 'FINAL_TRANSFER_COMPLETED.json'])
    result = dict(status='passed', at=timestamp(), required_table_rows=rows,
        required_figures=len(FIGURES), answered_questions=questions,
        canonical_bundles_passed=len(canonical), final_lock_sha256=digest(lock_path),
        final_report_sha256=digest(final_report), compatible_reserved_Loco_sessions=final['compatible_reserved_Loco_sessions'],
        original_Phase_C_report_unchanged=True, locked_source_and_model_artifacts_unchanged=True,
        five_prerequisite_reports_verified=True,
        independent_numerical_evidence=list(evidence),
        scientific_claim_review='FINAL_REPORT_REVIEW.md; artifact checks do not replace claim review',
        artifact_hashes={str(p): digest(p) for p in required})
    write_json(root / 'PHASEC1_COMPLETION_ACCEPTANCE.json', result)
    print('Complete Phase C.1 reviewed artifacts and numerical evidence verified', flush=True)


if __name__ == '__main__':
    main()
