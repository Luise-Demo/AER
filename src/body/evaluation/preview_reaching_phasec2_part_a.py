"""Preview the fully audited current cohort while GPU geometry extraction is queued."""
from pathlib import Path
import pandas as pd
from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.evaluation.reaching_phasec1_probes import session_means, add_bh
from src.body.evaluation.report_reaching_phasec2_part_a import compare
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    verify_hashes(read_json(root / 'PHASEC2_PROTOCOL_LOCK.json')['artifact_hashes'])
    audit = read_json(root / 'PART_A_NUMERICAL_VERIFICATION.json')
    if audit['status'] != 'passed' or audit['table_sha256'] != digest(root / 'm3_m6_e1_control.csv'):
        raise RuntimeError('Complete and audited Part A current cohort required')
    table = session_means(pd.read_csv(root / 'm3_m6_e1_control.csv'))
    assert len(table) == 176 and (table.seed_count == 3).all()
    primary = [compare(table, 'm6_E1_r8_d6_o1', 'm3_E1_r8_d6_o1', seconds) for seconds in (30, 60)]
    add_bh(primary + [dict(wilcoxon_p=1.), dict(wilcoxon_p=1.)])
    for record in primary:
        record['interim_bh_q_with_pending_AER_p1'] = record.pop('bh_q')
        record['final_representation_family_q_pending'] = True
    means = table[table.context_style == 'first'].groupby(['method', 'context_seconds'], as_index=False).mean_r2.mean()
    write_json(root / 'PART_A_CURRENT_PREVIEW.json', dict(at=timestamp(), status='complete_current_cohort_preview',
        source_table_sha256=digest(root / 'm3_m6_e1_control.csv'), means=means.to_dict('records'),
        primary=primary, geometry_still_pending=True, no_new_model_selection=True))
    print(means.to_string(index=False))
    for record in primary:
        print({key: record[key] for key in ('context_seconds', 'mean_delta', 'median_delta',
            'ci_low', 'ci_high', 'wilcoxon_p', 'interim_bh_q_with_pending_AER_p1', 'fraction_improved')})


if __name__ == '__main__':
    main()
