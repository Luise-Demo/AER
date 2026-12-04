"""Complete predeclared representation families after E1 and AER are available."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats, add_bh, json_finite
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def representation_families(frame: pd.DataFrame, lock: dict, *, samples: int = 5000) -> dict:
    m3, m6 = (lock['selected_arms'][source]['id'] for source in ('m3', 'm6'))
    contrasts = [('E1_source', 'm6_E1_r8_d6_o1', 'm3_E1_r8_d6_o1'),
                 ('AER_source', m6, m3), ('M3_adapter', m3, 'm3_E1_r8_d6_o1'),
                 ('M6_adapter', m6, 'm6_E1_r8_d6_o1')]
    identities = ['method', 'fold_id', 'session_id', 'seed', 'context_seconds', 'horizon_ms']
    current = frame[(frame.horizon_ms == 0) & frame.context_style.eq('first') &
                    frame.method.isin({x for _, a, b in contrasts for x in (a, b)})]
    if current.duplicated(identities).any() or set(current.seed) != {0, 1, 2}:
        raise ValueError('Require unique representation cells with the registered seeds')
    families = {}
    conditional = {'mean_mismatch_rms', 'covariance_mismatch', 'linear_cka', 'procrustes_residual'}
    for family, values in [('geometry', ['mean_mismatch_rms', 'covariance_mismatch']),
                          ('source_probe', ['source_linear_probe_r2']),
                          ('representation_shape', ['effective_rank', 'linear_cka', 'procrustes_residual'])]:
        records = []
        for contrast, a, b in contrasts:
            for seconds in (30, 60):
                for value in values:
                    local = current[(current.context_seconds == seconds) & current.method.isin([a, b])].copy()
                    local['eligible'] = np.isfinite(local[value])
                    if value in conditional:
                        local['eligible'] &= local.behavior_conditioned_reliable.eq(True)
                    coverage = local.groupby(['method', 'fold_id', 'session_id']).agg(
                        all_eligible=('eligible', 'all'), seeds=('seed', 'nunique'))
                    good = coverage[coverage.all_eligible & coverage.seeds.eq(3)]
                    eligible = [set(good.loc[m].index) if m in good.index.get_level_values('method') else set()
                                for m in (a, b)]
                    common = eligible[0] & eligible[1]
                    record = dict(contrast=contrast, method_a=a, method_b=b, value=value,
                        context_seconds=seconds, horizon_ms=0, jointly_eligible_sessions=len(common),
                        source_relative_diagnostic_only=True, source_mapping_fitted_without_target_labels=True,
                        higher_is_better=(None if value == 'effective_rank' else value not in
                            ('mean_mismatch_rms', 'covariance_mismatch', 'procrustes_residual')),
                        effective_rank_has_no_universal_desirability=value == 'effective_rank')
                    if len(common) < 3:
                        record.update(n_sessions=len(common), status='insufficient_evidence', wilcoxon_p=None,
                                      reason='fewer than three jointly finite/reliable three-seed sessions')
                    else:
                        selected = local[[tuple(x) in common for x in local[['fold_id', 'session_id']].to_numpy()]]
                        means = session_means(selected, value=value)
                        record.update(status='computed', **paired_stats(means[means.method == a],
                            means[means.method == b], value=value, samples=samples, seed=20260912))
                    records.append(record)
        proxies = [dict(wilcoxon_p=1. if r['wilcoxon_p'] is None else r['wilcoxon_p']) for r in records]
        add_bh(proxies)
        for record, proxy in zip(records, proxies):
            record['bh_q'] = proxy['bh_q'] if record['status'] == 'computed' else None
            record['planned_BH_family_size'] = len(records)
        families[family] = records
    return families


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    for name in ('PARTA_REPRESENTATION_COMPLETED.json', 'AER_REPRESENTATION_COMPLETED.json',
                 'AER_FOLLOWUP_PLAN_CPU_VERIFICATION.json'):
        verify_hashes(read_json(root / name)['artifact_hashes'])
    lock = read_json(root / 'AER_SELECTION.json')
    assert lock['status'] == 'locked'
    frame = pd.concat([pd.read_csv(root / name) for name in
        ('m3_m6_representation_diagnostics.csv', 'aer_representation_diagnostics.csv')], ignore_index=True)
    families = representation_families(frame, lock)
    write_json(root / 'AER_REPRESENTATION_STATISTICS.json', json_finite(dict(at=timestamp(),
        families=families, sample_unit='session mean after three seeds', primary=False,
        scope='within-Indy development; source-relative representation association',
        no_manifold_or_intrinsic_dynamics_claim=True,
        protocol_sha256=digest(root / 'AER_REPRESENTATION_STATISTICAL_PLAN.md'),
        selection_sha256=digest(root / 'AER_SELECTION.json'))))
    print('Complete geometry16/probe8/shape24 families computed', flush=True)


if __name__ == '__main__':
    main()
