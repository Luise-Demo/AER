"""Plan registered followups and choose a common validation-only AER winner."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.body.trainers.reaching_phasec2_aer import aer_arm


def common_key(arm: dict) -> str:
    return arm['id'].split('_', 1)[1]


def retained_plan(decision: dict, budgets: tuple[int, ...] = (6, 12, 24),
                  *, include_fullhyper: bool = True) -> list[dict]:
    """Descriptors only; no combination kernel is constructed by this function."""
    if decision['status'] != 'locked' or decision['selection_split'] != 'validation':
        raise RuntimeError('Require the actual completed base-screen decision')
    arms = []
    for source in ('m3', 'm6'):
        for budget in budgets:
            for location, selected in decision['selected_per_location'].items():
                arms.append(aer_arm(source, location, selected['rank'], budget))
            if decision['combination_eligible']['AER5']:
                rank = decision['combination_ranks']['AER5']
                arm = aer_arm(source, 'AER5', rank, budget)
                arm.update(id=arm['id']+'_layer', code_mode='layer', channel_kind='none')
                arms.append(arm)
            if decision['combination_eligible']['AER6']:
                rank, channel = decision['combination_ranks']['AER6'], decision['AER6_channel_kind']
                for mode in ('shared', 'layer'):
                    arm = aer_arm(source, 'AER6', rank, budget)
                    arm.update(id=arm['id']+f'_{mode}_{channel}', code_mode=mode, channel_kind=channel)
                    arms.append(arm)
        if include_fullhyper:
            arms.append(dict(id=f'{source}_FullHyper_d32209_h128', family='aer', base=source,
                objective='current', location='FullHyper', rank=0, dof=32209, use_o=True,
                code_mode='full', channel_kind='none'))
    assert len({a['id'] for a in arms}) == len(arms)
    return arms


def select_final_aer(rows: pd.DataFrame, plan: list[dict], shared_counts: dict[str, int],
                     tolerance: float = .005) -> dict:
    if set(rows.selection_split) != {'validation'} or set(rows.horizon_ms) != {0}:
        raise PermissionError('AER architecture selection must never consume test/future performance')
    if not np.isfinite(rows.mean_r2).all():
        raise ValueError('Reject nonfinite scores rather than silently dropping cells')
    registry = {a['id']: a for a in plan}
    if set(rows.method) != set(registry) or set(rows.seed) != {0, 1, 2}:
        raise ValueError('Require every retained variant with all three seeds')
    if rows.duplicated(['method', 'fold_id', 'source_family', 'seed', 'session_id', 'context_seconds', 'horizon_ms']).any():
        raise ValueError('Duplicated validation observations would change the weighting')
    if not all(row.source_family == registry[row.method]['base'] for row in rows.itertuples()):
        raise ValueError('Source labels disagree with the actual model registry')
    local = rows[rows.context_seconds == 60].copy()
    local['variant'] = local.method.map(lambda name: common_key(registry[name]))
    cells = local.groupby(['variant', 'fold_id', 'source_family', 'seed']).mean_r2.mean()
    expected_cells = {(fold, source, seed) for fold in ('fold1', 'fold2', 'fold3')
                      for source in ('m3', 'm6') for seed in (0, 1, 2)}
    for variant in local.variant.unique():
        if set(cells.loc[variant].index) != expected_cells:
            raise ValueError(f'Incomplete common-source/fold/seed cells: {variant}')
    scores = cells.groupby('variant').mean()
    common = {common_key(a): {k: v for k, v in a.items() if k not in ('id', 'base')}
              for a in plan if a['base'] == 'm3'}
    costs = {}
    for variant in common:
        counts = [shared_counts[a['id']] for a in plan if common_key(a) == variant]
        if len(counts) != 2 or len(set(counts)) != 1:
            raise ValueError('The source families must have matched shared adapter capacity')
        costs[variant] = counts[0]

    def choose(candidates: list[str]) -> str:
        peak = float(scores.loc[candidates].max())
        tied = [v for v in candidates if scores.loc[v] >= peak-tolerance]
        return min(tied, key=lambda v: (common[v]['dof'], costs[v], common[v]['rank'], v))

    eligible = [v for v, arm in common.items() if arm['location'] in
        ('AER0', 'AER1', 'AER2', 'AER3', 'AER5', 'AER6') and arm['dof'] in (6, 12)]
    selected = choose(eligible)
    single = choose([v for v, arm in common.items() if arm['location'] in ('AER0', 'AER1', 'AER2', 'AER3')
                     and arm['dof'] == 6])
    selected_arms = {a['base']: a for a in plan if common_key(a) == selected}
    template = common[selected]
    capacity = {a['base']: a for a in plan if a['dof'] == 24 and
        all(a.get(k) == template.get(k) for k in ('location', 'rank', 'code_mode', 'channel_kind'))}
    if set(capacity) != {'m3', 'm6'}:
        raise ValueError('Require the same selected architecture at the upper24-output budget')
    return dict(selected_common=selected, selected_arms=selected_arms,
        high_capacity_arms=capacity, selected_single_budget6_common=single,
        pooled_validation_current=scores.to_dict(), shared_parameter_counts=costs,
        eligible_primary_variants=eligible, selection_split='validation', selection_horizon_ms=0,
        context_seconds=60, seeds=[0, 1, 2], simplicity_tolerance_r2=tolerance,
        old_meta_test_used=False, Loco_used=False, fold_test_scores_used=False,
        primary_excludes_W_hh_FullHyper_and24=True)
