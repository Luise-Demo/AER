"""Registered paired future families; no horizon is used as an independent sample."""
from __future__ import annotations

import numpy as np
import pandas as pd
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats, add_bh


def future_families(raw: pd.DataFrame, *, samples: int = 5000,
                    expected_sessions: int | None = None) -> dict:
    keys = ['track', 'method', 'fold_id', 'session_id', 'seed', 'context_seconds',
            'context_style', 'repeat', 'horizon_ms']
    if raw.duplicated(keys).any() or set(raw.seed) != {0, 1, 2}:
        raise ValueError('Require unique future observations and all three registered seeds')
    if len(set(raw.evaluation_scope)) != 1:
        raise PermissionError('Development and retrospective results must never be pooled')
    if not np.isfinite(raw.mean_r2).all():
        raise ValueError('Reject nonfinite future metrics rather than dropping model-specific cases')
    scope = str(raw.evaluation_scope.iloc[0])
    dimensions = ('track', 'method', 'context_seconds', 'context_style', 'horizon_ms')
    table = session_means(raw, dimensions=dimensions)
    if not table.seed_count.eq(3).all():
        raise ValueError('Every future comparison cell requires three seeds')

    def select(method: str, seconds: int, horizon: int, track: str) -> pd.DataFrame:
        result = table[table.method.eq(method) & table.context_seconds.eq(seconds) &
                       table.horizon_ms.eq(horizon) & table.context_style.eq('first') & table.track.eq(track)]
        if len(result) < 3 or (expected_sessions is not None and len(result) != expected_sessions):
            raise ValueError(f'Incomplete future comparison: {method}/{track}/{seconds}/{horizon}')
        return result

    def comparison(a: str, b: str, seconds: int, horizon: int, track: str = 'main') -> dict:
        value = paired_stats(select(a, seconds, horizon, track), select(b, seconds, horizon, track),
                             samples=samples, seed=20260912)
        value.update(method_a=a, method_b=b, context_seconds=seconds, horizon_ms=horizon, track=track,
            inference_scope=('within_Indy_development_sessions_exploratory' if scope == 'development' else
                             'within_Indy_previously_exposed_retrospective_nonconfirmatory'),
            evaluation_scope=scope, practical_equivalence_95ci_inside_001=value['ci_low'] > -.01 and value['ci_high'] < .01)
        return value

    families = {}
    families['F'] = [comparison(a, b, seconds, horizon) for a, b in
        [('m6_aer_F0', 'm6_aer_identity'), ('m6_aer_contextF', 'm6_aer_F0'),
         ('m6_aer_contextF', 'm6_aer_sharedF')]
        for seconds in (30, 60) for horizon in (128, 256)]
    families['future_structure'] = [comparison('m6_aer_contextF', 'ldf_aer_contextHead', seconds, horizon)
        for seconds in (30, 60) for horizon in (128, 256)]
    families['gated_F'] = [comparison('m6_aer_gatedF', 'm6_aer_contextF', seconds, horizon)
        for seconds in (30, 60) for horizon in (128, 256)]
    interaction = []
    for seconds in (30, 60):
        for horizon in (128, 256):
            gains = []
            for adapter in ('aer', 'e1'):
                first = select(f'm6_{adapter}_F0', seconds, horizon, 'main')
                second = select(f'm6_{adapter}_identity', seconds, horizon, 'main')
                identity = ['fold_id', 'session_id']
                if set(map(tuple, first[identity].to_numpy())) != set(map(tuple, second[identity].to_numpy())):
                    raise ValueError('Unpaired pure-F gain')
                merged = first[identity+['mean_r2']].merge(second[identity+['mean_r2']],
                    on=identity, validate='one_to_one', suffixes=('_F0', '_identity'))
                merged['mean_r2'] = merged.mean_r2_F0-merged.mean_r2_identity
                gains.append(merged)
            value = paired_stats(*gains, samples=samples, seed=20260912)
            value.update(contrast='(AER:F0-identity)-(E1:F0-identity)', context_seconds=seconds,
                         horizon_ms=horizon, track='main', evaluation_scope=scope,
                         inference_scope=('within_Indy_development_sessions_exploratory' if scope == 'development' else
                                          'within_Indy_previously_exposed_retrospective_nonconfirmatory'))
            interaction.append(value)
    families['state_PureF'] = interaction
    if 'cross' in set(raw.track):
        families['cross_replication'] = [comparison('m6_aer_contextF', b, seconds, horizon, 'cross')
            for b in ('m6_aer_F0', 'm6_aer_sharedF', 'ldf_aer_contextHead')
            for seconds in (30, 60) for horizon in (192, 256, 384)]
    for name, records in families.items():
        add_bh(records)
        for record in records:
            record['BH_family'] = name
            record['planned_BH_family_size'] = len(records)
            record['current_and_future_horizons_not_combined'] = True
            record['strict_nested_group_generalization_claimed'] = False
            record['development_selection_scope'] = 'pooled rolling validation can reuse earlier test-session groups'
    return families
