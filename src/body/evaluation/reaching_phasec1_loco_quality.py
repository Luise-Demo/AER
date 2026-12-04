"""Explain final R² scale with saved physical-unit errors and target variance; no exclusions."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.body.data.reaching_phasec import read_json, write_json, digest
from src.body.evaluation.reaching_phasec1_probes import session_means, json_finite
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    if read_json(root / 'FINAL_TRANSFER_NUMERICAL_VERIFICATION.json')['status'] != 'passed':
        raise RuntimeError('Independent final prediction audit must pass before the quality summary')
    raw = pd.read_csv(root / 'loco_reserved_confirmatory.csv')
    raw = raw[(raw.context_seconds == 60) & (raw.context_style == 'first') & raw.horizon_ms.isin([0, 128, 256, 384])]
    dims = ('track', 'method', 'context_seconds', 'context_style', 'horizon_ms')
    r2 = session_means(raw, dimensions=dims)
    errors = session_means(raw, dimensions=dims, value='rmse_mm_s')
    keys = ['fold_id', 'session_id', *dims]
    table = r2.merge(errors[keys+['rmse_mm_s']], on=keys, validate='one_to_one')
    audit = read_json(Path('outputs/reaching/phaseC/provenance_audit.json'))
    scale = np.asarray(audit['normalization']['velocity_std'])
    truth_rows = []
    directory = root / 'final_transfer/locally_reserved_cross_animal_confirmatory_transfer/seed0'
    for sid in sorted(table.session_id.unique()):
        path = directory / f'{sid}_60_first_0_main_E_v2_F0.npz'
        with np.load(path, allow_pickle=False) as saved:
            y = saved['truth'].astype(np.float64)*scale
            for index, horizon in enumerate(saved['horizons_ms']):
                truth_rows.append(dict(session_id=sid, horizon_ms=int(horizon),
                    query_samples=len(y), truth_sd_x_mm_s=float(y[:, index, 0].std()),
                    truth_sd_y_mm_s=float(y[:, index, 1].std()), truth_prediction_file_sha256=digest(path)))
    table = table.merge(pd.DataFrame(truth_rows), on=['session_id', 'horizon_ms'], validate='many_to_one')
    output = root / 'LOCO_TRANSFER_QUALITY_DIAGNOSTIC.csv'
    table.to_csv(output, index=False)
    summary = table.groupby(['track', 'method', 'horizon_ms'], as_index=False).agg(
        mean_r2=('mean_r2', 'mean'), median_session_r2=('mean_r2', 'median'),
        minimum_session_r2=('mean_r2', 'min'), positive_r2_sessions=('mean_r2', lambda x: int((x>0).sum())),
        session_mean_rmse_mm_s=('rmse_mm_s', 'mean'))
    write_json(root / 'LOCO_TRANSFER_QUALITY_SUMMARY.json', json_finite(dict(at=timestamp(),
        results=summary.to_dict('records'), all_seven_sessions_retained=True, models_unchanged=True,
        purpose='descriptive interpretation after locked evaluation; no threshold changes or exclusions',
        csv_sha256=digest(output))))
    selected = table[(table.track == 'main') & (table.method == 'E_v2_context') & (table.horizon_ms == 128)]
    print(selected[['session_id', 'mean_r2', 'rmse_mm_s', 'truth_sd_x_mm_s', 'truth_sd_y_mm_s']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
