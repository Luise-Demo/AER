"""Describe saved AER codes within fixed learned coordinates; no model inference."""
from pathlib import Path
from src.body.utils import artifact_json as json
import numpy as np
import pandas as pd
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec1_probes import json_finite
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    source = root / 'aer_context_coefficients.csv'
    assert digest(source) == read_json(root/'AER_FACTORIAL_COMPLETED.json')['artifact_hashes'][str(source)]
    lock = read_json(root / 'AER_SELECTION.json')
    methods = [arm['id'] for arm in lock['selected_arms'].values()]
    raw = pd.read_csv(source)
    local = raw[raw.method.isin(methods) & raw.context_style.eq('random')]
    keys = ['fold_id', 'source_family', 'seed', 'method', 'context_seconds', 'coefficient_group']
    rows = []
    for identity, group in local.groupby(keys):
        blocks = []
        for session, cases in group.groupby('session_id'):
            assert len(cases) == 3 and set(cases['repeat']) == {0, 1, 2}
            blocks.append(np.stack(cases.sort_values('repeat').coefficients.map(json.loads)))
        codes = np.stack(blocks).astype(np.float64)
        assert np.isfinite(codes).all()
        means = codes.mean(axis=1)
        center = means.mean(axis=0)
        within = np.square(codes-means[:, None, :]).mean()
        between = np.square(means-center).mean()
        total = np.square(codes-center).mean()
        assert np.isclose(total, within+between, atol=1e-12, rtol=1e-10)
        uncentered = np.square(codes).mean()
        rows.append(dict(zip(keys, identity), sessions=len(blocks), random_contexts=3,
            coefficient_dimension=codes.shape[-1], within_centered_mean_square=within,
            between_session_mean_centered_mean_square=between,
            grand_mean_square=float(np.square(center).mean()),
            total_centered_energy_fraction=total/uncentered if uncentered > 0 else None,
            between_session_energy_fraction=between/uncentered if uncentered > 0 else None,
            raw_coefficient_variation_only=True, operator_effect_not_measured=True,
            coordinate_system='fixed fold/source/seed/method; not pooled across learned bases'))
    table = root / 'aer_selected_code_variation.csv'
    write_csv(table, rows)
    df = pd.DataFrame(rows)
    summary = []
    for identity, group in df.groupby(['source_family', 'context_seconds', 'coefficient_group']):
        column = group.total_centered_energy_fraction
        summary.append(dict(source=identity[0], context_seconds=int(identity[1]), group=identity[2],
            coordinate_system_count=len(group), centered_fraction_median=float(column.median()),
            centered_fraction_min=float(column.min()), centered_fraction_max=float(column.max())))
    result = json_finite(dict(status='completed', at=timestamp(), summary=summary,
        artifact_hashes={str(path):digest(path) for path in (source, table, Path(__file__).resolve())},
        formal_model_calls=0, inference='descriptive only; high cosine is not session specificity',
        limitation='coefficient scale/basis conditioning and empirical O moments affect the actual operator'))
    write_json(root / 'AER_SELECTED_CODE_VARIATION.json', result)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
