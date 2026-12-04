"""Document cross-fold group reuse in the inherited expanding-date development design."""
from pathlib import Path
import csv

from src.body.data.reaching_phasec import digest, write_json
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    table = root / 'phaseC2_development_folds.csv'
    with table.open() as handle:
        rows = list(csv.DictReader(handle))
    folds = sorted({row['fold_id'] for row in rows})
    records = []
    for target_fold in folds:
        tested = {r['session_id'] for r in rows if r['fold_id'] == target_fold and r['role'] == 'fold_test'}
        for selection_fold in folds:
            validation = {r['session_id'] for r in rows if r['fold_id'] == selection_fold and r['role'] == 'validation'}
            common = sorted(tested & validation)
            if common:
                assert selection_fold > target_fold
                records.append(dict(prediction_fold=target_fold, selection_fold=selection_fold,
                    sessions=common, AER_selection_internal_split='validation',
                    future_K_reconstruction_internal_split='test'))
    tests = {r['session_id'] for r in rows if r['role'] == 'fold_test'}
    overlapped = {sid for row in records for sid in row['sessions']}
    late = {r['session_id'] for r in rows if r['role'] == 'retrospective_reserved'}
    development = {r['session_id'] for r in rows if r['role'] in ('train', 'validation', 'fold_test')}
    assert not late & development
    record = dict(status='documented', at=timestamp(), fold_table_sha256=digest(table),
        development_test_sessions=len(tests), sessions_in_another_folds_validation=len(overlapped),
        cross_fold_validation_reuse=records, retrospective_sessions=len(late),
        retrospective_excluded_from_all_development_roles=True,
        global_selection_is_not_strict_nested_group_holdout=bool(records),
        scope='development-selection-conditional exploratory model comparisons; not unbiased nested-CV generalization',
        experiment_or_selection_changed=False, behavior_labels_or_performance_loaded=False)
    write_json(root / 'ROLLING_SELECTION_SCOPE_AUDIT.json', record)
    lines = ['# Scope of pooled rolling-fold development comparisons', '',
        f'{len(overlapped)}/{len(tests)} development test sessions also occur in another fold’s validation role.', '',
        '| Prediction fold | Later selection fold | Reused sessions |', '|---|---|---|']
    for row in records:
        lines.append(f'|{row["prediction_fold"]}|{row["selection_fold"]}|{", ".join(row["sessions"])}|')
    lines += ['', 'Each model still excludes its own fold-test sessions from fitting. However, the common AER '
        'architecture and future K pool validation scores across folds. This global selection can therefore '
        'use information from a session tested by an earlier fold.', '',
        'For AER, the reused selection labels come from that session’s internal validation block, not its '
        'internal test block. For future K, the registered held-validation oracle reconstruction uses the '
        'internal test block of validation-role sessions; for overlapping groups this can reuse the same '
        'future outcomes underlying an earlier fold’s reported test performance. This is not strict nested '
        'group-held-out evaluation.', '',
        'Report the pooled eleven-session comparisons as development-selection-conditional and exploratory. '
        'Bootstrap intervals and BH correction do not remove this selection dependence. Do not describe them '
        'as unbiased cross-session generalization estimates or confirmatory evidence. This qualification '
        'supplements the already registered exploratory scope; it does not change the locked training or '
        'selection procedure after viewing outcomes.', '',
        'All twelve reserved late sessions are outside every development training/validation/test role. '
        'Their final evaluation remains separately useful but previously exposed and non-confirmatory.']
    (root / 'ROLLING_SELECTION_SCOPE.md').write_text('\n'.join(lines)+'\n')
    print(f'Rolling scope audit: {len(overlapped)}/{len(tests)} test groups reused in later validation; late12 disjoint', flush=True)


if __name__ == '__main__':
    main()
