"""Predeclared session-equal contrasts with date-cluster uncertainty."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.body.data.reaching_aer_benchmark.contracts import write_json
from .metrics import clustered_pair, holm, noninferiority


def descriptive(values, dates, seed=20261013):
    values, dates = np.asarray(values, float), np.asarray(dates)
    keep = np.isfinite(values)
    valid, days = values[keep], dates[keep]
    result = dict(sessions=len(values), scored_sessions=int(keep.sum()),
                  unscorable_sessions=int((~keep).sum()))
    if not len(valid):
        return dict(result, mean=None, median=None, ci95=None, negative_r2_fraction=None)
    groups = [valid[days==d] for d in np.unique(days)]
    sums, sizes = np.asarray([v.sum() for v in groups]), np.asarray([len(v) for v in groups])
    ix = np.random.default_rng(seed).integers(len(groups), size=(10000, len(groups)))
    draws = sums[ix].sum(1)/sizes[ix].sum(1)
    return dict(result, mean=float(valid.mean()), median=float(np.median(valid)),
        ci95=np.quantile(draws,[.025,.975]).tolist() if len(groups)>1 else None,
        dates=len(groups), negative_r2_fraction=float(np.mean(valid<0)),
        date_equal_mean=float(np.mean(sums/sizes)),
        date_equal_ci95=np.quantile((sums/sizes)[ix].mean(1),[.025,.975]).tolist() if len(groups)>1 else None)


def secondary_tables(root, sessions):
    grouped = sessions.copy()
    grouped['design'] = grouped.scope.str.replace(r'/[0-4](?=/|$)', '/fivefold', regex=True)
    rows = []
    for (design, animal, method, seconds), part in grouped.groupby(['design','animal','method','context_seconds']):
        rows.append(dict(design=design, animal=animal, method=method, context_seconds=int(seconds),
                         **descriptive(part.r2_mean, part.date), rmse_mm_s=float(part.rmse_mm_s.mean())))
    write_json(root/'tables/descriptive_statistics.json', rows)
    pd.json_normalize(rows).to_csv(root/'tables/descriptive_statistics.csv', index=False)
    contrasts = []
    def record(part, name, columns, coefficients):
        pivot = part.pivot(index=['session','date'], columns='method', values='r2_mean')
        if not set(columns).issubset(pivot):
            return
        values = sum(pivot[c]*w for c,w in zip(columns,coefficients))
        contrasts.append(dict(analysis=name, animal=part.animal.iloc[0],
            context_seconds=int(part.context_seconds.iloc[0]),
            **descriptive(values, pivot.index.get_level_values('date')),
            interpretation='descriptive_secondary_no_family_significance_claim'))
    for animal in ('indy','loco'):
        for seconds in (30,60):
            a = sessions[(sessions.animal==animal) & (sessions.context_seconds==seconds) &
                         sessions.scope.str.match(f'^A/{animal}/[0-4]$')]
            for name, methods, weights in [
                ('context_code_given_empirical_gate', ['aer','mean_code'], [1,-1]),
                ('donor_code_dependency', ['aer','donor_code'], [1,-1]),
                ('gate_given_context_code', ['aer','fixed_gate'], [1,-1]),
                ('code_gate_interaction', ['aer','fixed_gate','fixed_code','fixed_both'], [1,-1,-1,1]),
                ('empirical_moments_dependency', ['aer','no_moments'], [1,-1])]:
                record(a, name, methods, weights)
            c = sessions[(sessions.animal==animal) & (sessions.context_seconds==seconds)]
            specialist = c[c.scope.str.match(f'^C/[0-4]/specialist_{animal}$')].pivot(
                index=['session','date'], columns='method', values='r2_mean')
            for budget in ('fixed_total','fixed_per_animal'):
                for kind in ('shared_joint','animal_input_joint'):
                    joint = c[c.scope.str.match(f'^C/[0-4]/{budget}/{kind}$')].pivot(
                        index=['session','date'], columns='method', values='r2_mean')
                    paired = joint.join(specialist, lsuffix='_j', rsuffix='_s', how='inner')
                    for name, values in [
                        ('AER_increment_difference', paired.aer_j-paired.frozen_j-paired.aer_s+paired.frozen_s),
                        ('joint_minus_specialist_aer', paired.aer_j-paired.aer_s),
                        ('joint_minus_specialist_frozen', paired.frozen_j-paired.frozen_s)]:
                        contrasts.append(dict(analysis=f'{budget}/{kind}/{name}', animal=animal,
                            context_seconds=seconds, **descriptive(values, paired.index.get_level_values('date')),
                            interpretation='descriptive_secondary'))
    write_json(root/'tables/secondary_statistics.json', contrasts)
    pd.json_normalize(contrasts).to_csv(root/'tables/secondary_statistics.csv', index=False)


def parameter_differences(root):
    import torch
    rows = []
    for path in sorted((root/'predictions/core').glob('*/*_aer_60.adaptation.pt')):
        metadata = json.loads(path.with_name(path.name.replace('.adaptation.pt','.json')).read_text())['contract']
        if not metadata['scope'].startswith('A/') or 'chronological' in metadata['scope']:
            continue
        p = torch.load(path, weights_only=False)
        for intervention in ('mean_code','donor_code','fixed_gate','fixed_both','no_moments'):
            alternate = path.with_name(path.name.replace('_aer_60.', f'_{intervention}_60.'))
            q = torch.load(alternate, weights_only=False)
            differences = {k:float(torch.linalg.vector_norm(p[k]-q[k])) for k in p
                           if torch.is_tensor(p[k]) and p[k].numel()}
            differences.update({f'operator_{k}':float(torch.linalg.vector_norm(p['operators'][k]-q['operators'][k]))
                                for k in p.get('operators', {})})
            rows.append(dict(**metadata, intervention=intervention, l2_parameter_differences=differences))
    write_json(root/'tables/actual_parameter_differences.json', rows)
    pd.json_normalize(rows).to_csv(root/'tables/actual_parameter_differences.csv', index=False)


def summarize(root: Path) -> None:
    raw = pd.DataFrame(json.loads((root/'scores/core_scores.json').read_text()))
    raw[['r2_x','r2_y']]=pd.DataFrame(raw.r2_xy.tolist(),index=raw.index)
    raw[['variance_x','variance_y']]=pd.DataFrame(raw.target_variance_xy.tolist(),index=raw.index)
    keys = ['scope', 'session', 'date', 'animal', 'method', 'context_seconds']
    if raw.groupby(keys).seed.nunique().ne(3).any():
        raise RuntimeError('Do not silently average an incomplete seed set')
    sessions = raw.groupby(keys, dropna=False).agg(r2_mean=('r2_mean', lambda x: x.mean(skipna=False)),
        r2_x=('r2_x',lambda x:x.mean(skipna=False)),r2_y=('r2_y',lambda x:x.mean(skipna=False)),
        r2_variance_weighted=('r2_variance_weighted',lambda x:x.mean(skipna=False)),
        variance_x=('variance_x','first'),variance_y=('variance_y','first'),
        rmse_mm_s=('rmse_mm_s', 'mean'), query_count=('query_count', 'first')).reset_index()
    sessions.to_csv(root/'tables/session_scores.csv', index=False)
    variance_records=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for animal in ('indy','loco'):
        part=sessions[(sessions.animal==animal)&sessions.scope.str.match(f'^A/{animal}/[0-4]$')&
                      (sessions.context_seconds==60)&(sessions.method=='aer')]
        variance=(part.variance_x+part.variance_y)/2
        axes[0].scatter(variance,part.r2_mean,label=animal,s=24)
        axes[1].scatter(variance,part.rmse_mm_s,label=animal,s=24)
        for (_,row),v in zip(part.iterrows(),variance):
            variance_records.append(dict(session=row.session,animal=animal,mean_axis_variance=float(v),
                r2_mean=None if not np.isfinite(row.r2_mean) else float(row.r2_mean),rmse_mm_s=float(row.rmse_mm_s),
                retained_in_registered_cohort=True))
    for ax,label in zip(axes,('Session mean R²','RMSE (mm/s)')):
        ax.set_xscale('symlog',linthresh=1.);ax.set_xlabel('Mean axis target velocity variance (mm²/s²)')
        ax.set_ylabel(label);ax.legend()
    axes[0].axhline(0,ls='--',color='gray');fig.tight_layout()
    fig.savefig(root/'figures/velocity_variance_and_performance.png',dpi=180);plt.close(fig)
    write_json(root/'tables/velocity_variance_and_performance.json',variance_records)
    secondary_tables(root, sessions)
    parameter_differences(root)
    rows = []
    def compare(a: pd.DataFrame, b: pd.DataFrame, name: str, family: str, family_size: int,
                animal: str, context: int = 60, ni: bool = False):
        paired = a.merge(b, on=['session','date','animal'], suffixes=('_a','_b'), validate='one_to_one')
        ok = np.isfinite(paired.r2_mean_a) & np.isfinite(paired.r2_mean_b)
        paired = paired[ok]
        if len(paired) < 2:
            rows.append(dict(comparison=name, family=family, animal=animal, context_seconds=context,
                             status='insufficient evidence', paired_sessions=len(paired)))
            return
        delta = (paired.r2_mean_a-paired.r2_mean_b).to_numpy()
        result = clustered_pair(delta, paired.date.to_numpy(), family_size=family_size)
        sensitivity = clustered_pair(delta, paired.date.to_numpy(), weighting='date_equal', family_size=family_size)
        rows.append(dict(comparison=name, family=family, family_size=family_size, animal=animal,
            context_seconds=context, **result, absolute_a_mean=float(paired.r2_mean_a.mean()),
            absolute_b_mean=float(paired.r2_mean_b.mean()), ni=ni,
            date_equal_sensitivity=sensitivity, paired_sessions=len(paired),
            excluded_unscorable=int((~ok).sum()),
            status=noninferiority(result['simultaneous_lower']) if ni else 'pending_family_correction'))
    for animal in ('indy', 'loco'):
        primary = sessions[(sessions.animal==animal) & (sessions.context_seconds==60)]
        a = primary[primary.scope.str.match(f'^A/{animal}/[0-4]$')]
        base = a[a.method=='aer']
        for other in ('frozen', 'moments', 'e1', 'static_moments', 'static_no_context'):
            compare(base, a[a.method==other], f'AER - {other}', 'A_replication', 12, animal)
        multi = primary[primary.scope.str.match(f'^A_multisession/{animal}/[0-4]$') & (primary.method=='frozen')]
        compare(base, multi, 'AER - multisession_GRU', 'A_replication', 12, animal)
    for direction in ('indy_to_loco','loco_to_indy'):
        for budget in ('natural','matched'):
            a = sessions[(sessions.scope==f'B/{direction}/{budget}') & (sessions.context_seconds==60)]
            for other in ('frozen','moments'):
                compare(a[a.method=='aer'], a[a.method==other], f'{direction}/{budget}: AER - {other}',
                        'B_transfer', 8, direction.split('_to_')[1])
    for animal in ('indy','loco'):
        s = sessions[(sessions.animal==animal) & (sessions.context_seconds==60)]
        specialist = s[s.scope.str.match(f'^C/[0-4]/specialist_{animal}$')]
        for budget in ('fixed_total','fixed_per_animal'):
            joint = s[s.scope.str.match(f'^C/[0-4]/{budget}/shared_joint$')]
            for method in ('frozen','aer'):
                compare(joint[joint.method==method], specialist[specialist.method==method],
                    f'{budget}/{method}: joint - specialist', 'C_noninferiority', 8, animal, ni=True)
    for family in ('A_replication','B_transfer'):
        indices = [i for i, r in enumerate(rows) if r['family']==family and 'p_date_signflip' in r]
        corrected = holm([rows[i]['p_date_signflip'] for i in indices], family_size=12 if family=='A_replication' else 8)
        for i, q in zip(indices, corrected):
            r = rows[i]; r['holm_p'] = q
            r['status'] = ('supported' if r['ci95'][0] > 0 and q < .05 else
                           'not supported' if r['ci95'][1] < 0 and q < .05 else 'insufficient evidence')
            r['successful_absolute_decoding'] = r['absolute_a_mean'] > 0
    for r in rows:
        if r.get('ni'):
            r['ni_sensitivity'] = {str(m):noninferiority(r['simultaneous_lower'], m) for m in (.005,.01,.02)}
    write_json(root/'tables/core_primary_statistics.json', rows)
    pd.json_normalize(rows).to_csv(root/'tables/core_primary_statistics.csv', index=False)
    # Every distribution remains visible; no truncation of negative R² axes.
    for animal in ('indy','loco'):
        a = sessions[(sessions.animal==animal) & sessions.scope.str.match(f'^A/{animal}/[0-4]$') &
                     (sessions.context_seconds==60)]
        methods = ['frozen','moments','e1','aer','static_moments','static_no_context']
        fig, ax = plt.subplots(figsize=(10, 5))
        for j, method in enumerate(methods):
            points = a[a.method==method].r2_mean.to_numpy()
            points = points[np.isfinite(points)]
            ax.scatter(j+np.linspace(-.12,.12,len(points)), points, s=16, alpha=.7)
            if len(points):
                ax.plot([j-.22,j+.22], [np.mean(points)]*2, c='black', lw=2)
        ax.axhline(0, c='gray', ls='--', lw=1)
        ax.set_xticks(range(len(methods)), methods, rotation=20, ha='right')
        ax.set_ylabel('Session mean R² (3 seeds averaged)')
        ax.set_title(f'{animal.capitalize()} within-animal date-held-out decoding')
        fig.tight_layout(); fig.savefig(root/'figures'/f'{animal}_replication.png', dpi=180); plt.close(fig)
    contrasts = [r for r in rows if 'mean' in r]
    fig, axes = plt.subplots(3, 1, figsize=(11, 15))
    for ax, family in zip(axes, ('A_replication','B_transfer','C_noninferiority')):
        subset = [r for r in contrasts if r['family']==family]
        for i, row in enumerate(subset):
            lo, hi = row['ci95']
            ax.plot([lo, hi], [i, i], lw=2)
            ax.scatter(row['mean'], i, s=25)
            if family=='C_noninferiority':
                ax.scatter(row['simultaneous_lower'],i,marker='<',color='red',s=32)
        ax.set_yticks(range(len(subset)), [r['animal']+': '+r['comparison'] for r in subset], fontsize=8)
        ax.axvline(0, color='black', lw=1)
        if family=='C_noninferiority':
            ax.axvline(-.01, color='red', ls='--')
        ax.set_xlabel('Paired ΔR²; date-cluster 95% CI; red triangle = simultaneous NI lower bound')
        ax.set_title(family)
    fig.tight_layout(); fig.savefig(root/'figures/core_paired_contrasts.png', dpi=180); plt.close(fig)
