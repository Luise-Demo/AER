"""Choose one primary K without using cross-horizon or fold-test outcomes."""
from __future__ import annotations

import numpy as np
import pandas as pd


def select_common_main_rank(rows: pd.DataFrame, tolerance: float = .005) -> dict:
    if set(rows.track) != {'main'} or set(rows.seed) != {0} or set(rows.selection_scope) != {'development_validation'}:
        raise PermissionError('Common K selection requires primary seed0 development-validation reconstruction only')
    if set(rows.branch) != {'m6', 'ldf'} or set(rows.K) != {2, 4, 8}:
        raise ValueError('Require both branches and all three registered K values')
    if not np.isfinite(rows.reconstructed_r2).all():
        raise ValueError('Nonfinite future reconstruction scores cannot be silently removed')
    keys = ['fold_id', 'branch', 'session_id', 'K', 'horizon_ms']
    if rows.duplicated(keys).any():
        raise ValueError('Duplicated K selection cells')
    if set(rows.horizon_ms) != {64, 128, 256}:
        raise ValueError('Expected the complete primary reconstruction horizon grid')
    local = rows[rows.horizon_ms.isin([128, 256])]
    expected = {(fold, branch) for fold in ('fold1', 'fold2', 'fold3') for branch in ('m6', 'ldf')}
    scores, cells, reference = {}, {}, None
    for rank in (2, 4, 8):
        chosen = local[local.K == rank]
        groups = chosen.groupby(['fold_id', 'branch', 'session_id'])
        if not groups.horizon_ms.nunique().eq(2).all():
            raise ValueError('Incomplete held-validation horizons')
        identities = set(map(tuple, chosen[['fold_id', 'branch', 'session_id', 'horizon_ms']].to_numpy()))
        if reference is not None and identities != reference:
            raise ValueError('K values must be scored on identical validation cases')
        reference = identities
        session = groups.reconstructed_r2.mean()
        cell = session.groupby(['fold_id', 'branch']).mean()
        if set(cell.index) != expected:
            raise ValueError('Require all six fold/branch cells')
        for fold in ('fold1', 'fold2', 'fold3'):
            a = set(chosen[chosen.fold_id.eq(fold) & chosen.branch.eq('m6')].session_id)
            b = set(chosen[chosen.fold_id.eq(fold) & chosen.branch.eq('ldf')].session_id)
            if a != b:
                raise ValueError('Future branches need the same validation sessions')
        scores[rank] = float(cell.mean())
        cells[rank] = {f'{fold}/{branch}': float(value) for (fold, branch), value in cell.items()}
    selected = min(rank for rank, score in scores.items() if score >= max(scores.values())-tolerance)
    return dict(selected_K=selected, pooled_validation_reconstruction=scores, fold_branch_scores=cells,
        selection_horizons_ms=[128, 256], seed=0, tolerance_r2=tolerance,
        common_between_F_and_direct=True, cross_uses_this_same_K=True,
        old_meta_test_used=False, own_fold_test_role_used=False, cross_scores_used=False,
        global_cross_fold_group_exclusion_claimed=False,
        averaging='horizons within session, sessions within fold/branch, then six cells equally')
