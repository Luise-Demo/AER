"""Measure every saved cross-stage current difference without accepting an audit."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.body.data.reaching_phasec import read_json, write_json, digest
from src.scripts.audit_reaching_phasec2_part_a import independent_current_r2


def main() -> None:
    r = Path('outputs/reaching/phaseC2_aer').resolve()
    table = pd.concat([pd.read_csv(r/name) for name in ('phaseC2_future_runs.csv','frozen_future_runs.csv')])
    selection = read_json(r/'AER_SELECTION.json')
    rows = []
    for filename, group in table.groupby('prediction_file'):
        path = Path(filename)
        row = group.iloc[0]
        label = f'{row.session_id}_{row.context_seconds}_{row.context_style}_{row["repeat"]}.npz'
        if '/m6_future/' in filename:
            arm, part = selection['selected_arms']['m6']['id'], 'partB'
        elif '/frozen_future/' in filename and not row.current_adapter.startswith('ldf_'):
            arm = row.current_adapter
            part = 'partA' if '_E1_' in arm else 'partB'
        else:
            continue
        old = r/row.fold_id/part/'evaluations_current'/arm/f'seed{row.seed}'/label
        with np.load(path) as a, np.load(old) as b:
            x, y = a['prediction_source'][:,0], b['predictions'][:,0]
            np.testing.assert_array_equal(a['query_origins'], b['query_origins'])
            np.testing.assert_array_equal(a['truth'][:,0], b['truth'][:,0])
            for key in a.files:
                if key.startswith('prediction_'):
                    np.testing.assert_array_equal(a[key][:,0], x)
            rows.append(dict(file=filename,old_file=str(old),current_adapter=arm,
                max_abs=float(np.abs(x.astype(float)-y.astype(float)).max()),
                max_r2_difference=float(np.abs(independent_current_r2(a['truth'][:,0],x)-
                    independent_current_r2(a['truth'][:,0],y)).max())))
    frame = pd.DataFrame(rows)
    result = dict(status='measured_not_final_audit', files=len(rows),
        maximum_absolute_prediction_difference=float(frame.max_abs.max()),
        maximum_current_r2_difference=float(frame.max_r2_difference.max()),
        by_method=frame.groupby('current_adapter')[['max_abs','max_r2_difference']].max().to_dict('index'),
        top=frame.nlargest(3,'max_abs').to_dict('records'),
        same_file_current_paths_bitwise_equal=True, truth_and_queries_exact=True,
        script_sha256=digest(Path(__file__)), GPU_readout_reproduction_pending=True)
    write_json(r/'FUTURE_H0_CROSSRUN_INVENTORY.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    main()
