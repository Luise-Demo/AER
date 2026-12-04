"""Complete predeclared current families from locked, three-seed session results."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats, add_bh, json_finite
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def subset(table: pd.DataFrame, method: str, seconds: int) -> pd.DataFrame:
    return table[(table.method == method) & (table.context_seconds == seconds) &
                 (table.context_style == 'first') & (table.horizon_ms == 0)]


def compare(table: pd.DataFrame, a: str | None, b: str | None, seconds: int,
            *, samples: int = 5000) -> dict:
    if a is None or b is None:
        return dict(method_a=a, method_b=b, context_seconds=seconds, horizon_ms=0,
            status='not_run_registered_combination_gate', wilcoxon_p=None,
            planned_BH_placeholder_p=1., metric_observations=False)
    left, right = subset(table, a, seconds), subset(table, b, seconds)
    if len(left) != 11 or len(right) != 11 or not (left.seed_count == 3).all() or not (right.seed_count == 3).all():
        raise ValueError('Require all eleven paired development sessions and three seeds')
    result = paired_stats(left, right, samples=samples, seed=20260912)
    if result['excluded_nonfinite']:
        raise ValueError('Do not silently drop failed current predictions')
    return dict(method_a=a, method_b=b, context_seconds=seconds, horizon_ms=0, **result,
        practical_equivalence_95ci_inside_001=result['ci_low'] > -.01 and result['ci_high'] < .01)


def correct_planned_family(records: list[dict]) -> None:
    proxy = [dict(wilcoxon_p=r['wilcoxon_p'] if r.get('wilcoxon_p') is not None else 1.) for r in records]
    add_bh(proxy)
    for record, corrected in zip(records, proxy):
        record['planned_family_size'] = len(records)
        record['bh_q'] = corrected['bh_q'] if record.get('wilcoxon_p') is not None else None


def compute_current_families(raw: pd.DataFrame, lock: dict, *, samples: int = 5000) -> tuple[dict, pd.DataFrame]:
    if lock['status'] != 'locked' or lock['selection_horizon_ms'] != 0 or lock['fold_test_scores_used']:
        raise PermissionError('Use the actual current-validation-only AER lock')
    if set(raw.evaluation_scope) != {'development'} or set(raw.horizon_ms) != {0}:
        raise PermissionError('Do not mix development/retrospective or future observations')
    unique = ['fold_id', 'session_id', 'method', 'seed', 'context_seconds', 'context_style', 'repeat', 'horizon_ms']
    if raw.duplicated(unique).any():
        raise ValueError('Duplicate predictions would change context averaging')
    table = session_means(raw)
    plan = lock['retained_arms']

    def method(source: str, location: str, budget: int, mode: str | None = None) -> str | None:
        found = [a['id'] for a in plan if a['base'] == source and a['location'] == location and a['dof'] == budget
                 and (mode is None or a.get('code_mode') == mode)]
        if len(found) > 1:
            raise ValueError('Ambiguous retained configuration')
        return found[0] if found else None

    selected = {s: lock['selected_arms'][s]['id'] for s in ('m3', 'm6')}
    e1 = {s: f'{s}_E1_r8_d6_o1' for s in ('m3', 'm6')}
    families = {}
    families['representation'] = [compare(table, a, b, seconds, samples=samples)
        for a, b in ((e1['m6'], e1['m3']), (selected['m6'], selected['m3'])) for seconds in (30, 60)]
    families['AER'] = [compare(table, selected[s], e1[s], seconds, samples=samples)
                       for s in ('m3', 'm6') for seconds in (30, 60)]
    families['frozen_source'] = [compare(table, 'm6_frozen', 'm3_frozen', seconds, samples=samples) for seconds in (30, 60)]
    families['E1_baseline'] = [compare(table, e1[s], f'{s}_frozen', seconds, samples=samples)
                              for s in ('m3', 'm6') for seconds in (30, 60)]
    families['source_adapter_interaction'] = []
    for seconds in (30, 60):
        gains = []
        for source in ('m3', 'm6'):
            keys = ['fold_id', 'session_id']
            a, b = subset(table, selected[source], seconds), subset(table, e1[source], seconds)
            joined = a.merge(b[keys+['mean_r2']], on=keys, suffixes=('', '_E1'), validate='one_to_one')
            joined.mean_r2 = joined.mean_r2 - joined.mean_r2_E1
            joined.method = f'{source}_AER_minus_E1'
            gains.append(joined)
        families['source_adapter_interaction'].append(compare(pd.concat(gains),
            'm6_AER_minus_E1', 'm3_AER_minus_E1', seconds, samples=samples))
    families['budget'], families['FullHyper'] = [], []
    for source in ('m3', 'm6'):
        chosen = lock['selected_arms'][source]
        variants = {budget: method(source, chosen['location'], budget, chosen.get('code_mode')) for budget in (6, 12, 24)}
        if any(v is None for v in variants.values()):
            raise ValueError('Incomplete budget curve for the selected common architecture')
        full = method(source, 'FullHyper', 32209)
        if full is None:
            raise ValueError('The required development FullHyper control is absent')
        for seconds in (30, 60):
            for a, b in ((12, 6), (24, 12)):
                families['budget'].append(compare(table, variants[a], variants[b], seconds, samples=samples))
            families['FullHyper'].append(compare(table, full, selected[source], seconds, samples=samples))
    families['location'] = []
    for source in ('m3', 'm6'):
        m = {i: method(source, f'AER{i}', 6, 'layer' if i == 6 else None) for i in range(7)}
        best_single = f'{source}_{lock["selected_single_budget6_common"]}'
        pairs = [(m[0], e1[source]), (m[1], m[0]), (m[2], e1[source]), (m[3], e1[source]),
                 (m[4], m[3]), (m[5], m[2]), (m[5], m[3]), (m[6], best_single)]
        for a, b in pairs:
            for seconds in (30, 60):
                families['location'].append(compare(table, a, b, seconds, samples=samples))
    families['shared_code'] = []
    if any(a['location'] == 'AER6' for a in plan):
        for source in ('m3', 'm6'):
            for budget in (6, 12, 24):
                for seconds in (30, 60):
                    families['shared_code'].append(compare(table, method(source, 'AER6', budget, 'shared'),
                        method(source, 'AER6', budget, 'layer'), seconds, samples=samples))
    expected = dict(representation=4, AER=4, frozen_source=2, E1_baseline=4,
                    source_adapter_interaction=2, budget=8, FullHyper=4, location=32)
    for family, count in expected.items():
        assert len(families[family]) == count
    assert len(families['shared_code']) in (0, 12)
    for records in families.values():
        correct_planned_family(records)
    return families, table


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    lock = read_json(root / 'AER_SELECTION.json')
    verify_hashes(lock['artifact_hashes'])
    completed = read_json(root / 'AER_FACTORIAL_COMPLETED.json')
    assert completed['status'] == 'completed'
    assert completed['table_sha256'] == digest(root / 'aer_finalists.csv')
    independent = read_json(root / 'AER_FACTORIAL_INDEPENDENT_VERIFICATION.json')
    assert independent['status'] == 'passed'
    raw = pd.concat([pd.read_csv(root / 'aer_finalists.csv'), pd.read_csv(root / 'm3_m6_e1_control.csv')], ignore_index=True)
    families, table = compute_current_families(raw, lock)
    table.to_csv(root / 'aer_current_session_summary.csv', index=False)
    write_json(root / 'AER_CURRENT_STATISTICS.json', json_finite(dict(at=timestamp(), status='completed',
        families=families, AER_selection_sha256=digest(root / 'AER_SELECTION.json'),
        complete_representation_family_q=True, retrospective_results_not_included=True)))
    print('Complete current/adapter/budget/location/code statistical families generated', flush=True)


if __name__ == '__main__':
    main()
