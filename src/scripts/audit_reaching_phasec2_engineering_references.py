"""Reuse only audited C.1 development GRU predictions as engineering references."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.evaluation.reaching_phasec1_probes import session_means
from src.body.trainers.reaching_phasec1 import timestamp
from src.scripts.audit_reaching_phasec2_part_a import independent_current_r2


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    old = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    table_path = old / 'context_gru_restricted_variants.csv'
    lock = read_json(old / 'RETROSPECTIVE_MODEL_LOCK.json')
    expected = lock['artifact_hashes'][str(table_path)]
    assert digest(table_path) == expected
    assert digest(old / 'phaseC1_development_folds.csv') == digest(root / 'phaseC2_development_folds.csv')
    methods = ('gru_current_full_11', 'gru_future_full_11')
    frame = pd.read_csv(table_path)
    frame = frame[frame.method.isin(methods)].copy()
    keys = ['fold_id', 'session_id', 'seed', 'method', 'context_seconds', 'context_style', 'repeat', 'horizon_ms']
    assert not frame.duplicated(keys).any() and set(frame.evaluation_scope) == {'development'}
    indexed = frame.set_index(keys)
    artifacts, count, maximum, rows = {str(table_path): expected}, 0, 0., []
    velocity_scale = np.asarray(read_json(root / 'PHASEC2_PROVENANCE_AUDIT.json')['normalization']['velocity_std'])
    for fold in ('fold1', 'fold2', 'fold3'):
        for seed in (0, 1, 2):
            for method in methods:
                model_dir = old / fold / 'models' / method / f'seed{seed}'
                model_hash = read_json(model_dir / 'completed.json')['checkpoint_sha256']
                assert digest(model_dir / 'best_checkpoint.pt') == model_hash
                artifacts[str(model_dir / 'best_checkpoint.pt')] = model_hash
                directory = old / fold / 'evaluations' / method / f'seed{seed}'
                for marker in sorted(directory.glob('*.json')):
                    saved = read_json(marker)
                    assert saved['model_checkpoint_sha256'] == model_hash
                    path = marker.with_suffix('.npz')
                    assert saved['prediction_sha256'] == digest(path)
                    index_path = directory / 'indices' / path.name
                    assert saved['indices_sha256'] == digest(index_path)
                    anchor_path = root / fold / 'partA/evaluations_current/m3_E1_r8_d6_o1' / f'seed{seed}' / path.name
                    with np.load(path, allow_pickle=False) as data, np.load(anchor_path, allow_pickle=False) as anchor:
                        np.testing.assert_array_equal(data['query_origins'], anchor['query_origins'])
                        np.testing.assert_array_equal(data['context_intervals'], anchor['context_intervals'])
                        zero = list(data['horizons_ms']).index(0)
                        np.testing.assert_array_equal(data['truth'][:, zero], anchor['truth'][:, 0])
                        for row in saved['rows']:
                            h = list(data['horizons_ms']).index(row['horizon_ms'])
                            truth, prediction = data['truth'][:, h], data['predictions'][:, h]
                            r2 = independent_current_r2(truth, prediction)
                            entry = indexed.loc[tuple(row[k] for k in keys)]
                            for key, value in [('r2_x', r2[0]), ('r2_y', r2[1]), ('mean_r2', r2.mean())]:
                                maximum = max(maximum, abs(entry[key] - value), abs(row[key] - value))
                            error = (prediction.astype(float) - truth.astype(float)) * velocity_scale
                            np.testing.assert_allclose(row['rmse_mm_s'], np.sqrt(np.square(error).mean()), rtol=1e-10)
                            rows.append(tuple(row[k] for k in keys))
                    artifacts[str(marker)] = digest(marker)
                    artifacts[str(path)] = saved['prediction_sha256']
                    count += 1
    assert count == 528 and len(rows) == len(frame) and len(set(rows)) == len(frame)
    assert maximum < 1e-7
    frame['reference_role'] = 'historical_C1_engineering_reference_not_primary_F_control'
    frame['target_specific_coefficients'] = 11
    frame['retrained_in_phaseC2'] = False
    output = root / 'context_gru_engineering_references.csv'
    frame.to_csv(output, index=False)
    summary = session_means(frame)
    summary.to_csv(root / 'context_gru_engineering_session_summary.csv', index=False)
    artifacts[str(output)] = digest(output)
    artifacts[str(Path(__file__).resolve())] = digest(Path(__file__))
    write_json(root / 'ENGINEERING_REFERENCE_AUDIT.json', dict(status='passed', at=timestamp(),
        prediction_files=count, metric_rows=len(frame), maximum_r2_difference=maximum,
        matching_current_truth_context_and_queries=True, original_development_folds_identical=True,
        historical_model_selection=True, not_a_matched_latent_F_structural_control=True,
        artifact_hashes=artifacts))
    print(summary[(summary.context_style == 'first') & (summary.context_seconds == 60)].groupby(
        ['method', 'horizon_ms']).mean_r2.mean().to_string(), flush=True)
    print(f'Engineering reference audit passed: {count} files, maximum R² error {maximum:.3g}', flush=True)


if __name__ == '__main__':
    main()
