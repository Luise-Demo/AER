"""Plot the completed seed0 validation screen without adding inference claims."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    lock = read_json(root / 'AER_BASE_SCREEN_SELECTION.json')
    audit = read_json(root / 'AER_BASE_INDEPENDENT_VERIFICATION.json')
    assert lock['status'] == 'locked' and audit['status'] == 'passed'
    verify_hashes(lock['artifact_hashes']); verify_hashes(audit['artifact_hashes'])
    raw = pd.read_csv(root / 'aer_screen_runs.csv')
    local = raw[raw.context_seconds == 60]
    cells = local.groupby(['location', 'rank', 'fold_id', 'source_family']).mean_r2.mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    palette = {'m3': '#146c94', 'm6': '#ce6b27'}
    locations = list(lock['selected_per_location'])
    for i, location in enumerate(locations):
        rank = lock['selected_per_location'][location]['rank']
        selected = cells[cells.location.eq(location) & cells['rank'].eq(rank)]
        for source, offset in [('m3', -.14), ('m6', .14)]:
            values = selected[selected.source_family == source].mean_r2
            axes[0].scatter(np.full(len(values), i+offset), values, c=palette[source], s=25, alpha=.7,
                            label=source.upper()+' fold means' if i == 0 else None)
            axes[0].plot([i+offset-.06, i+offset+.06], [values.mean()]*2, c=palette[source], lw=3)
        axes[0].scatter(i, selected.mean_r2.mean(), marker='D', c='#222222', s=24,
                        label='pooled mean' if i == 0 else None)
    axes[0].set_xticks(range(5), [f'{name}\nr={lock["selected_per_location"][name]["rank"]}' for name in locations])
    axes[0].set(ylabel='Validation current R²', title='Retained rank at each location')
    axes[0].legend(fontsize=8)
    colors = ['#5a7d38', '#146c94', '#ce6b27', '#8b559e']
    for location, color in zip(locations[1:], colors):
        rank_curve = cells[cells.location == location].groupby('rank').mean_r2.mean()
        axes[1].plot(rank_curve.index, rank_curve, 'o-', label=location, c=color)
    axes[1].set(xticks=[2, 4, 8], xlabel='Per-direction rank', ylabel='Pooled validation current R²',
                title='Full rank screen; all source/fold cells equal')
    axes[1].legend(fontsize=8)
    pivot = cells.groupby(['location', 'rank', 'source_family']).mean_r2.mean().unstack()
    low, high = float(pivot.min().min())-.02, float(pivot.max().max())+.02
    axes[2].plot([low, high], [low, high], '--', lw=1, c='#888888')
    location_colors = dict(zip(locations, ['#333333']+colors))
    markers = {0: 'D', 2: 'o', 4: 's', 8: '^'}
    for (location, rank), row in pivot.iterrows():
        axes[2].scatter(row.m3, row.m6, c=location_colors[location], marker=markers[rank], s=32)
    handles = [Line2D([], [], color=color, marker='o', linestyle='', label=location)
               for location, color in location_colors.items()]
    handles += [Line2D([], [], color='#777777', marker=markers[rank], linestyle='', label=f'rank {rank}')
                for rank in (2, 4, 8)]
    axes[2].legend(handles=handles, fontsize=7, loc='upper left', ncol=2)
    axes[2].set(xlim=(low, high), ylim=(low, high), xlabel='M3 validation current R²',
                ylabel='M6 validation current R²', title='Source comparison across all13 configurations')
    axes[2].set_aspect('equal', adjustable='box')
    fig.suptitle('AER base screen: seed 0, 60 s first context, total 6 outputs; validation only')
    fig.text(.5, .005, 'Screening results do not establish held-out superiority or component necessity.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, 1))
    figure = root / 'A3_AER_location_screen.png'
    fig.savefig(figure, dpi=180, bbox_inches='tight'); plt.close(fig)
    write_json(root / 'AER_SCREEN_FIGURE_COMPLETED.json', dict(status='completed', at=timestamp(),
        figure_sha256=digest(figure), screen_selection_sha256=digest(root / 'AER_BASE_SCREEN_SELECTION.json'),
        seed0_validation_only=True, visual_review_pending=True))
    print('A3 base-screen figure generated', flush=True)


if __name__ == '__main__':
    main()
