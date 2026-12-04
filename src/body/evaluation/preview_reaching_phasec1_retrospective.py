"""Prepare completed retrospective statistics while the separate Loco GPU track runs."""
from pathlib import Path
import pandas as pd
from src.body.data.reaching_phasec import read_json, write_json, digest
from src.body.evaluation.reaching_phasec1_probes import session_means, json_finite
from src.body.evaluation.report_reaching_phasec1_final_transfer import final_comparisons
from src.body.evaluation.report_reaching_phasec1_part_c import markdown_table
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    scope = 'previously_exposed_non_confirmatory'
    marker_path = root / 'final_transfer' / scope / 'COMPLETED.json'
    marker = read_json(marker_path)
    if marker['status'] != 'completed' or marker['lock_sha256'] != digest(root / 'RETROSPECTIVE_MODEL_LOCK.json'):
        raise RuntimeError('All three seeds of the frozen retrospective cohort must be complete')
    verify_hashes(marker['artifact_hashes'])
    raw = pd.read_csv(root / 'retrospective_old_metatest.csv')
    summary = session_means(raw, dimensions=('track', 'method', 'context_seconds', 'context_style', 'horizon_ms'))
    if set(summary.seed_count) != {3} or summary.session_id.nunique() != 12:
        raise AssertionError('The preview must contain the complete cohort')
    statistics = final_comparisons(summary, scope)
    write_json(root / 'RETROSPECTIVE_STATISTICS_PREVIEW.json', json_finite(dict(at=timestamp(),
        comparisons=statistics, inference_scope=scope, cohort_marker_sha256=digest(marker_path),
        status='complete_cohort_statistics_pending_combined_independent_numerical_audit')))
    means = summary[(summary.context_style == 'first') & summary.horizon_ms.isin([0, 128, 256, 384])].groupby(
        ['track', 'method', 'context_seconds', 'horizon_ms'], as_index=False).mean_r2.mean()
    report = '# Completed retrospective cohort — review preview\n\n'
    report += 'All 12 sessions and three seeds are complete under the immutable lock. '
    report += 'This is previously exposed/non-confirmatory data. Loco is still separate; '
    report += 'the combined independent raw-prediction audit remains required. No model choices change.\n\n'
    report += markdown_table(means, list(means.columns))+'\n\n'
    columns = ['track', 'method_a', 'method_b', 'context_seconds', 'horizon_ms',
        'mean_delta', 'median_delta', 'ci_low', 'ci_high', 'bh_q', 'fraction_improved']
    for family, records in statistics.items():
        report += f'## {family}\n\n'+markdown_table(pd.DataFrame(records), columns)+'\n\n'
    (root / 'RETROSPECTIVE_RESULTS_PREVIEW.md').write_text(report)
    print('Complete retrospective statistics prepared; combined final audit still pending', flush=True)


if __name__ == '__main__':
    main()
