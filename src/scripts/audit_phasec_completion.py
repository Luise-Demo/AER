"""Final artifact acceptance for both protocols; refuses a running campaign.

This does not replace the scientific review or mark a Codex goal complete.
The independent prediction auditor is run afresh without overwriting its earlier
acceptance records. Existing experiment outputs are only read.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from src.body.utils import artifact_json as json
import math
from pathlib import Path
import re

from audit_phasec_predictions import audit as prediction_audit, digest

WORK = Path(__file__).resolve().parents[2]
BASE = WORK / 'outputs/reaching/phaseC'
PROTOCOLS = ('chronological', 'time_stratified')
REPORT = 'INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md'
NAMES = '''phaseC_session_split.csv phaseC_reference_context.npz C0_baselines.csv
C1_context_OE_runs.csv C1_context_OE_summary.csv F_basis_oracle_models.csv
F_basis_reconstruction.csv context_F_runs.csv context_F_coefficients.csv
phaseC_runs_long.csv phaseC_session_summary.csv phaseC_context_budget.csv
phaseC_pure_F_gain.csv phaseC_recovery_ratio.csv phaseC_ablation_summary.csv
phaseC_context_GRU_comparison.csv phaseC_statistics.json'''.split()


def read(path):
    return json.loads(path.read_text())


def require(value, message):
    if not value:
        raise RuntimeError(message)


def csv_rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def posthoc_table_check(root, sessions, seeds):
    """Compare the current reference CSV with every per-group saved metric."""
    groups = sorted((root / 'posthoc_oracles').glob('seed*/*/metrics.json'))
    require({(p.parent.name, int(p.parent.parent.name[4:])) for p in groups} ==
            {(sid, seed) for sid in sessions for seed in seeds}, 'Posthoc metric group coverage')
    horizons = {'Full supervised M6 fine-tune': {0, 64, 128, 256},
                'Supervised GRU-current fine-tune': {0},
                'Supervised GRU-future-MH fine-tune': {0, 64, 128, 256},
                'Target-stat + supervised decoder recalibration': {0, 64, 128, 256},
                'Target F oracle (canonical 60s OE)': {0, 64, 128, 256}}
    def key(row):
        return row['session_id'], int(row['seed']), row['method'], int(row['horizon_ms'])
    expected = {}
    for path in groups:
        rows = read(path)['rows']
        sid, seed = path.parent.name, int(path.parent.parent.name[4:])
        require(len(rows) == 17 and {key(r) for r in rows} ==
                {(sid, seed, method, h) for method, hs in horizons.items() for h in hs},
                f'Posthoc method/horizon coverage: {path}')
        require(all(r['analysis_only'] is True for r in rows) and
                len({r['num_samples'] for r in rows}) == 1 and rows[0]['num_samples'] > 0,
                f'Posthoc analysis-only/common-query mismatch: {path}')
        for row in rows:
            require(key(row) not in expected, 'Duplicate posthoc metric')
            expected[key(row)] = row
    current = csv_rows(root / 'supervised_oracle_references.csv')
    observed = {key(row): row for row in current}
    require(len(current) == len(observed) == len(expected) and observed.keys() == expected.keys(),
            'Posthoc CSV coverage differs from group metrics')
    for row_key, row in expected.items():
        saved = observed[row_key]
        for field, value in row.items():
            if isinstance(value, bool):
                matches = saved.get(field, '').lower() == str(value).lower()
            elif isinstance(value, (int, float)):
                matches = field in saved and math.isfinite(value) and math.isclose(
                    float(saved[field]), value, rel_tol=1e-12, abs_tol=1e-12)
            else:
                matches = saved.get(field) == value
            require(matches, f'Posthoc CSV value differs: {row_key}, {field}')
        require(all(field in row or value == '' for field, value in saved.items()),
                f'Unexpected populated posthoc CSV field: {row_key}')
    return {'metric_rows': len(current),
            'table_sha256': digest(root / 'supervised_oracle_references.csv'),
            'group_metric_hashes': {str(p.relative_to(root)): digest(p) for p in groups}}


def readiness():
    missing = []
    waiter = read(BASE / 'gpu_waiter_state.json')
    if waiter.get('status') != 'completed' or waiter.get('returncode') != 0:
        missing.append('formal CUDA queue completed with returncode 0')
    for name in PROTOCOLS:
        for artifact in ('FINAL_EVALUATION_COMPLETED.json', 'PREDICTION_INTEGRITY_AUDIT.json',
                         'PHASEC_LEAKAGE_AUDIT.json', 'phaseC_report_facts.json',
                         'PARAMETER_ACCOUNTING_AUDIT.json', 'phaseC_main_comparison_preview.json'):
            if not (BASE / name / artifact).is_file():
                missing.append(f'{name}/{artifact}')
    if not (BASE / 'FIGURE_REVIEW.json').is_file():
        missing.append('manual visual review of both protocol figure sets')
    return missing


def run():
    missing = readiness()
    require(not missing, 'Campaign not ready: ' + '; '.join(missing))
    spec = read(BASE / 'resolved_protocol.json')['config']['phaseC']
    tests = read(BASE / 'cpu_verification.json')
    require(tests['status'] == 'passed' and tests['tests_run'] == 37 and
            tests['failures'] == tests['errors'] == 0, 'Implementation tests incomplete')
    for name, expected in {**tests['tested_source_hashes'], **tests['test_hashes']}.items():
        require(digest(Path(name)) == expected, f'Tested source changed: {name}')
    smoke = read(BASE / 'smoke/gpu_verified.json')
    require(smoke['status'] == 'passed' and smoke['source_checkpoint_frozen'] and
            smoke['rng_checkpoint_roundtrip'] and smoke['device'].startswith('cuda'), 'GPU smoke invalid')
    review = read(BASE / 'FIGURE_REVIEW.json')
    require(review['status'] == 'passed', 'Visual review incomplete')
    protocols = {}
    for name in PROTOCOLS:
        root = BASE / name
        end = read(root / 'FINAL_EVALUATION_COMPLETED.json')
        main = read(root / 'MAIN_PREDICTIONS_COMPLETED.json')
        lock_hash = digest(root / 'FINAL_MODEL_LOCK.json')
        require(end['status'] == 'completed' and end['model_lock_sha256'] == lock_hash == main['model_lock_sha256'], f'{name} lock mismatch')
        require(digest(root / REPORT) == end['report_sha256'], f'{name} original report changed')
        prior = read(root / 'PREDICTION_INTEGRITY_AUDIT.json')
        require(prior['status'] == 'passed', f'{name} prior prediction audit missing')
        # Recheck every saved prediction, index, physical metric and source hash at final acceptance.
        fresh = prediction_audit(BASE, name)
        leakage = read(root / 'PHASEC_LEAKAGE_AUDIT.json')
        require(leakage['status'] == 'passed' and leakage['meta_test_training_records'] == 0 and
                leakage['basis_banks_checked'] == 7, f'{name} leakage audit failed')
        c0 = sorted((root / 'C0').glob('seed*/*.json'))
        split = csv_rows(BASE / ('phaseC_session_split.csv' if name == 'chronological' else 'phaseC_session_split_time_stratified.csv'))
        included = {r['session_id'] for r in split if r['role'] != 'excluded'}
        require({(p.stem, int(p.parent.name[4:])) for p in c0} ==
                {(sid, seed) for sid in included for seed in spec['seeds']}, f'{name} C0 coverage')
        errors = [r['absolute_r2_error'] for p in c0 for r in read(p) if 'absolute_r2_error' in r]
        require(errors and max(errors) <= spec['c0_r2_tolerance'], f'{name} C0 reference mismatch')
        facts_path = root / 'phaseC_report_facts_strict.json'
        if not facts_path.exists():
            facts_path = root / 'phaseC_report_facts.json'
        report_facts = read(facts_path)
        posthoc = report_facts['posthoc_acceptance']
        require(posthoc['status'] == 'passed', f'{name} posthoc acceptance incomplete')
        require(posthoc['posthoc_groups'] == len(main['test_sessions']) * len(spec['seeds']) and
                posthoc['metric_rows'] == posthoc['posthoc_groups'] * 17 and
                posthoc['best_checkpoints'] == posthoc['posthoc_groups'] * 4, f'{name} posthoc coverage')
        for path, expected in posthoc['checkpoint_hashes'].items():
            require(digest(root / path) == expected, f'{name} posthoc checkpoint changed: {path}')
        main_time = dt.datetime.fromisoformat(main['completed_at']).timestamp()
        require(all(p.stat().st_mtime >= main_time for p in (root / 'posthoc_oracles').rglob('*') if p.is_file()), f'{name} posthoc order')
        posthoc_table = posthoc_table_check(root, main['test_sessions'], spec['seeds'])
        statistics = read(root / 'phaseC_statistics.json')
        require(len(statistics['comparisons']) == 18 and len(statistics['supplementary_global_F_control']) == 4,
                f'{name} registered comparison coverage')
        require(all(r['n_sessions'] == len(main['test_sessions']) for r in statistics['comparisons'] + statistics['supplementary_global_F_control']), f'{name} statistical unit coverage')
        preview = read(root / 'phaseC_main_comparison_preview.json')
        require(preview['status'] == 'locked_main_comparisons_complete' and
                preview['model_lock_sha256'] == lock_hash and
                preview['run_table_sha256'] == digest(root / 'phaseC_runs_long.csv') and
                preview['prediction_acceptance_sha256'] == digest(root / 'PREDICTION_INTEGRITY_AUDIT.json') and
                preview['analysis_code_sha256'] == digest(WORK / 'src/body/evaluation/analyze_reaching_phasec.py') and
                preview['current_F_invariance_max_r2_difference'] <= spec['c0_r2_tolerance'],
                f'{name} main-comparison audit provenance or current invariance mismatch')
        def comparison_key(row):
            return tuple(row[key] for key in ('context_seconds', 'horizon_ms', 'proposed', 'baseline'))
        expected_comparisons = {comparison_key(row): row for row in
                                preview['statistics']['comparisons'] + preview['supplementary_global_F_control']}
        final_comparisons = {comparison_key(row): row for row in
                             statistics['comparisons'] + statistics['supplementary_global_F_control']}
        require(expected_comparisons.keys() == final_comparisons.keys(), f'{name} comparison pairing changed')
        for key, before in expected_comparisons.items():
            after = final_comparisons[key]
            for field in ('n_sessions', 'mean_difference', 'median_difference', 'wilcoxon_p', 'bh_q', 'fraction_better'):
                require(math.isclose(before[field], after[field], rel_tol=1e-12, abs_tol=1e-12),
                        f'{name} comparison changed: {key}, {field}')
            require(before['decision'] == after['decision'], f'{name} statistical decision changed: {key}')
            for field in ('bootstrap_95ci', 'date_cluster_95ci'):
                if field in before:
                    require(len(before[field]) == len(after[field]) == 2 and
                            all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                                for a, b in zip(before[field], after[field])),
                            f'{name} comparison interval changed: {key}, {field}')
        far_table_rows, far_table_hash, interpolation_rows = 0, None, 0
        if name == 'chronological':
            # Request section 43 defines near/far grouping for the primary protocol.
            distance_scope = 'predefined_chronological_near_far_groups'
            far_original = csv_rows(root / 'phaseC_far_session_results.csv')
            far_scoped = csv_rows(root / 'phaseC_far_session_results_scoped.csv')
            rename = {'pure_F_gain': 'OEF_pure_F_gain_reference',
                      'frozen_pure_F_gain': 'Frozen_M6_pure_F_gain_reference'}
            require(far_original and far_scoped == [{rename.get(key, key): value for key, value in row.items()}
                                                   for row in far_original], f'{name} scoped reference-table values changed')
            require(digest(BASE / 'phaseC_far_session_results_scoped.csv') ==
                    digest(root / 'phaseC_far_session_results_scoped.csv'), 'Primary scoped reference-table root copy mismatch')
            far_table_rows = len(far_scoped)
            far_table_hash = digest(root / 'phaseC_far_session_results_scoped.csv')
        else:
            distance_scope = 'held_out_interpolation_without_near_far_groups'
            require(report_facts['distance_reporting_scope'] == distance_scope and
                    not report_facts['near_far_60s'], 'Secondary incorrectly treated as primary far analysis')
            interpolation = report_facts['interpolation_60s']
            wanted = {'Frozen M6', 'Target-stat', 'Context-OE', 'Context-OE+F',
                      'Context-GRU-current', 'Context-GRU-future-MH-dense-[0:4:384ms]'}
            source_summary = csv_rows(root / 'phaseC_session_summary.csv')
            expected = {(r['session_id'], r['method'], int(float(r['horizon_ms']))): float(r['mean_r2'])
                        for r in source_summary if r['method'] in wanted and r['context_style'] == 'first'
                        and float(r['context_seconds']) == 60 and int(float(r['horizon_ms'])) in (0, 128, 256)}
            observed = {(r['session_id'], r['method'], r['horizon_ms']): r['mean_r2'] for r in interpolation}
            require(len(interpolation) == len(observed) == len(expected) == 16 * len(main['test_sessions']) and
                    observed.keys() == expected.keys(), 'Secondary interpolation coverage changed')
            require(all(math.isclose(value, expected[key], rel_tol=1e-12, abs_tol=1e-12)
                        for key, value in observed.items()), 'Secondary interpolation values changed')
            manifest_rows = {r['session_id']: r for r in split if r['role'] == 'meta_test'}
            require(all(r['date'] == manifest_rows[r['session_id']]['date'] and
                        float(r['elapsed_days']) == float(manifest_rows[r['session_id']]['elapsed_days'])
                        for r in interpolation), 'Secondary interpolation dates changed')
            interpolation_rows = len(interpolation)
        figures = sorted(root.glob('C[0-9]*.png'))
        require(len(figures) == 12, f'{name} figure coverage')
        for figure in figures:
            require(review['protocols'][name][figure.name] == digest(figure), f'Unreviewed or changed figure: {figure}')
            if name == 'chronological':
                require(digest(BASE / figure.name) == digest(figure), 'Primary root figure mismatch')
        bundle = read(root / 'canonical_bundle/validated.json')
        require(bundle['status'] == 'passed' and bundle['shape'] == [12, 894, 16], f'{name} canonical latent bundle')
        require(digest(root / 'canonical_bundle/latents.npz') == bundle['latents_sha256'] and
                digest(root / 'canonical_bundle/trials.csv') == bundle['metadata_sha256'], f'{name} latent bundle changed')
        parameter_audit = read(root / 'PARAMETER_ACCOUNTING_AUDIT.json')
        require(parameter_audit['status'] == 'passed' and parameter_audit['rows'] == 9 and
                parameter_audit['table_sha256'] == digest(root / 'phaseC_parameter_accounting.csv') and
                parameter_audit['C3_selection_sha256'] == digest(root / 'C3_selection.json') and
                parameter_audit['auditor_sha256'] == digest(WORK / 'src/scripts/audit_phasec_parameters.py'),
                f'{name} parameter accounting mismatch')
        for path, expected in parameter_audit['checkpoint_hashes'].items():
            require(digest(Path(path)) == expected, f'{name} parameter-audited checkpoint changed: {path}')
        protocols[name] = dict(fresh_prediction_acceptance=fresh, C0_records=len(c0),
                               C0_comparisons=len(errors), C0_max_error=max(errors),
                               model_lock_sha256=lock_hash, sealed_report_sha256=end['report_sha256'],
                               posthoc_groups=posthoc['posthoc_groups'], posthoc_metric_rows=posthoc['metric_rows'],
                               fresh_posthoc_table_acceptance=posthoc_table,
                               distance_reporting_scope=distance_scope,
                               interpolation_rows=interpolation_rows,
                               scoped_far_table_rows=far_table_rows,
                               scoped_far_table_sha256=far_table_hash,
                               parameter_accounting_sha256=parameter_audit['table_sha256'],
                               current_F_invariance_max_r2_difference=preview['current_F_invariance_max_r2_difference'],
                               main_comparison_audit_sha256=digest(root / 'phaseC_main_comparison_preview.json'),
                               figures=12, registered_main_comparisons=18, supplemental_comparisons=4)
        print(f'{name}: final prediction, posthoc, C0, lock and artifact checks passed', flush=True)
    delivered = {}
    for name in NAMES:
        path = BASE / name
        require(path.is_file() and path.stat().st_size > 0, f'Missing deliverable: {name}')
        if path.suffix == '.csv':
            require(len(csv_rows(path)) > 0, f'Empty CSV: {name}')
        primary_path = BASE / 'chronological' / name
        if primary_path.is_file():
            require(digest(path) == digest(primary_path), f'Primary root table changed: {name}')
        delivered[name] = digest(path)
    document = (WORK / REPORT).read_text()
    require(re.findall(r'^## (\d+)\.', document, re.M) == [str(i) for i in range(1, 16)], 'Report 15-section coverage')
    require(re.findall(r'^(\d+)\. ', document, re.M) == [str(i) for i in range(1, 38)], 'Report 37-answer coverage')
    require('两个协议已完成' in document and '该协议已经在正式 GPU 队列中启动，目前仍在训练/评估' not in document, 'Report still provisional')
    require('## 时间分层复现实验（单独报告）' in document, 'Secondary report missing')
    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', document):
        if target.startswith('/'):
            require(Path(target).exists(), f'Broken local report link: {target}')
    waiter = read(BASE / 'gpu_waiter_state.json')
    gpu = waiter['selected_gpu']
    require(gpu['utilization'] <= 10 and gpu['used_mb'] <= 2048 and not gpu['compute_process'] and
            gpu['total_mb'] - gpu['used_mb'] >= 20000, 'GPU launch idle criterion not met')
    queries = [json.loads(line) for line in (BASE / 'gpu_queries.jsonl').read_text().splitlines() if line]
    times = [dt.datetime.fromisoformat(q['checked_at']).timestamp() for q in queries] + [dt.datetime.fromisoformat(waiter['checked_at']).timestamp()]
    gaps = [b - a for a, b in zip(times, times[1:])]
    require(gaps and all(1799.9 <= gap <= 1810 for gap in gaps), 'GPU wait was not at 30-minute intervals')
    result = dict(status='passed', scope='final artifact acceptance; scientific conclusions require report review',
                  checked_at=dt.datetime.now(dt.timezone.utc).isoformat(), protocols=protocols,
                  named_deliverables=delivered, workspace_report_sha256=digest(WORK / REPORT),
                  visual_review_sha256=digest(BASE / 'FIGURE_REVIEW.json'), implementation_tests=37,
                  GPU_queue_returncode=waiter['returncode'], GPU_idle_poll_intervals_seconds=gaps,
                  auditor_sha256=digest(Path(__file__).resolve()))
    target = BASE / 'FINAL_ARTIFACTS_ACCEPTANCE.json'
    with target.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(f'Final artifact acceptance written: {target}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true', help='Read readiness only; never write acceptance')
    args = parser.parse_args()
    if args.probe:
        missing = readiness()
        print(json.dumps({'ready_for_final_acceptance': not missing, 'pending': missing}, indent=2))
    else:
        run()
