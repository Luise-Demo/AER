"""Reconcile new callable-basis evidence without re-running any model predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.evaluation.reaching_phasec1_probes import mean_r2
from src.body.trainers.reaching_phasec1_basis import verify_hashes, select_rank
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    marker = read_json(root / 'PART_C_BASIS_COMPLETED.json')
    if len(marker['artifact_hashes']) != 18:
        raise RuntimeError('All 18 new basis constructions must complete')
    verify_hashes(marker['artifact_hashes'])
    table = pd.read_csv(root / 'e_v2_F_basis_reconstruction.csv')
    maximum, cells, files = 0., 0, set()
    for filename, group in table.groupby('prediction_file'):
        path = Path(filename)
        with np.load(path, allow_pickle=False) as saved:
            horizons = list(saved['horizons_ms'])
            for row in group.to_dict('records'):
                index = horizons.index(row['horizon_ms'])
                for field, key in [('reconstructed_r2', 'predictions'), ('oracle_r2', 'oracle_predictions'),
                                   ('source_r2', 'f0_predictions')]:
                    value = mean_r2(saved['truth'][:, index], saved[key][:, index])
                    error = abs(value-row[field])
                    if not np.isfinite(value) or error > 1e-8:
                        raise AssertionError('Callable reconstruction R2 differs from raw GPU predictions')
                    maximum = max(maximum, error); cells += 1
                denominator = row['oracle_r2']-row['source_r2']
                if denominator <= .01 and not pd.isna(row['recovery']):
                    raise AssertionError('Invalid recovery denominator was reported as a ratio')
        files.add(filename)
    selection = {}
    for track in ('main', 'cross'):
        k, scores = select_rank(table.to_dict('records'), track, .005)
        locked = read_json(root / f'F_BASIS_{track.upper()}_SELECTION.json')
        if locked['selected_K'] != k or max(abs(scores[int(key)]-value) for key, value in locked['scores'].items()) > 1e-12:
            raise AssertionError('K selection cannot be reconstructed')
        selection[track] = dict(K=k, seed0_validation_scores=scores)
    source_rows = []
    for path in marker['artifact_hashes']:
        local = read_json(Path(path))
        verify_hashes(local['artifact_hashes'])
        source_rows.append(dict(fold_id=local['contract']['fold'], track=local['contract']['track'],
            seed=local['contract']['seed'], function_rank90=local['function_rank90'],
            construction_wall_seconds=local['construction_wall_seconds'], function_scale=local['function_scale']))
    pd.DataFrame(source_rows).to_csv(root / 'NEW_F_FUNCTION_RANK_AND_COST.csv', index=False)
    summary = table.groupby(['track', 'K', 'horizon_ms'], as_index=False).agg(
        source_r2=('source_r2', 'mean'), oracle_r2=('oracle_r2', 'mean'), reconstructed_r2=('reconstructed_r2', 'mean'),
        recovery=('recovery', 'mean'), valid_recovery_cells=('recovery', 'count'), total_cells=('recovery', 'size'),
        held_function_rmse=('held_validation_function_rmse', 'mean'),
        held_oracle_rms=('held_validation_oracle_rms', 'mean'), function_variance_retained=('function_variance_retained', 'mean'))
    summary.to_csv(root / 'NEW_F_RECONSTRUCTION_SUMMARY.csv', index=False)
    if len(files) != 126 or len(table) != 315 or cells != 945:
        raise AssertionError('Callable basis reconstruction coverage is incomplete')
    write_json(root / 'NEW_F_BASIS_NUMERICAL_VERIFICATION.json', dict(status='passed', at=timestamp(),
        prediction_files=len(files), table_rows=len(table), recomputed_metric_cells=cells,
        maximum_R2_difference=maximum, selection=selection, all_18_construction_hashes_valid=True,
        table_sha256=digest(root / 'e_v2_F_basis_reconstruction.csv')))
    print(f'New F basis audit passed: {len(files)} prediction files, {cells} R2 cells; {selection}', flush=True)


if __name__ == '__main__':
    main()
