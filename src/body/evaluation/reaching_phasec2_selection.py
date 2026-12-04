"""Deterministic common-source selection using validation current only."""
from __future__ import annotations
import numpy as np
import pandas as pd


def base_selection(rows: pd.DataFrame, frozen: pd.DataFrame, tolerance: float = .005) -> dict:
    for frame in (rows, frozen):
        if set(frame.selection_split) != {'validation'} or set(frame.horizon_ms) != {0}:
            raise PermissionError('AER selection accepts only labeled validation current rows')
        if set(frame.seed) != {0} or not np.isfinite(frame.mean_r2).all():
            raise ValueError('The initial screen requires finite seed0 scores')
    keys = ['fold_id', 'source_family', 'location', 'rank']
    scores = rows[rows.context_seconds == 60].groupby(keys, as_index=False).mean_r2.mean()
    if len(scores) != 78 or scores.duplicated(keys).any():
        raise ValueError('Require all 13 base configurations on both sources and three folds')
    if set(scores.source_family) != {'m3', 'm6'} or set(scores.fold_id) != {'fold1', 'fold2', 'fold3'}:
        raise ValueError('Source/fold coverage is incomplete')
    baseline = frozen[frozen.context_seconds == 60].groupby(['fold_id', 'source_family'], as_index=False).mean_r2.mean()
    if len(baseline) != 6:
        raise ValueError('Require matched frozen validation for every source/fold')
    chosen = {}
    for location in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'):
        local = scores[scores.location == location]
        expected = [0] if location == 'AER0' else [2, 4, 8]
        if set(local['rank']) != set(expected) or not (local.groupby('rank').size() == 6).all():
            raise ValueError('Incomplete rank grid')
        pooled = local.groupby('rank').mean_r2.mean()
        rank = int(pooled[pooled >= pooled.max()-tolerance].index.min())
        paired = local[local['rank'] == rank].merge(baseline, on=['fold_id', 'source_family'],
            validate='one_to_one', suffixes=('_adapter', '_frozen'))
        paired['gain'] = paired.mean_r2_adapter-paired.mean_r2_frozen
        gains = paired.groupby('fold_id').gain.mean()
        value = float(paired.gain.mean()) >= .01 and int((gains > 0).sum()) >= 2
        chosen[location] = dict(rank=rank, budget=6, mean_validation_r2=float(pooled.loc[rank]),
            gain_over_frozen=float(paired.gain.mean()), positive_folds=int((gains > 0).sum()),
            component_has_value=bool(value), fold_gains=gains.to_dict())
    pair = chosen['AER2']['component_has_value'] and chosen['AER3']['component_has_value']
    channel = chosen['AER0']['component_has_value'] or chosen['AER1']['component_has_value']
    return dict(selected_per_location=chosen, combination_eligible=dict(AER5=pair, AER6=pair and channel),
        combination_ranks=dict(AER5=max(chosen['AER2']['rank'], chosen['AER3']['rank']),
            AER6=max(chosen['AER2']['rank'], chosen['AER3']['rank'],
                chosen['AER1']['rank'] if chosen['AER1']['component_has_value'] else 0)),
        AER6_channel_kind='mixing' if chosen['AER1']['component_has_value'] else 'diagonal',
        selection_split='validation', selection_horizon_ms=0, context_seconds=60,
        criterion='mean within fold/source, then equally across 3 folds and 2 source families',
        simplicity_tolerance_r2=tolerance, old_meta_test_used=False, Loco_used=False,
        fold_test_scores_used=False)
