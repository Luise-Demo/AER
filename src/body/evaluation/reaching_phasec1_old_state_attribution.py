"""Persistence controls from saved GPU current predictions; no new model inference."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import read_json, digest, write_csv, write_json
from src.body.evaluation.reaching_phasec1_probes import mean_r2, session_means, paired_stats, add_bh, json_finite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs/reaching/phaseC1_encoder_adapter')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    rows = []
    for fold in ('fold1', 'fold2', 'fold3'):
        for seed in (0, 1, 2):
            directory = root / fold / 'evaluations/old_oe' / f'seed{seed}'
            for metadata in directory.glob('*.json'):
                record = read_json(metadata)
                path = metadata.with_suffix('.npz')
                if record['prediction_sha256'] != digest(path):
                    raise RuntimeError('Old OE GPU prediction file changed')
                info = record['rows'][0]
                with np.load(path, allow_pickle=False) as saved:
                    current = saved['predictions'][:, list(saved['horizons_ms']).index(0)]
                    for i, h in enumerate(saved['horizons_ms']):
                        frozen_r2 = mean_r2(saved['truth'][:, i], saved['predictions'][:, i])
                        persistence_r2 = mean_r2(saved['truth'][:, i], current)
                        rows.append(dict(fold_id=fold, seed=seed, session_id=info['session_id'],
                            context_seconds=info['context_seconds'], context_style=info['context_style'],
                            repeat=info['repeat'], horizon_ms=int(h), method='old_OE_F0',
                            mean_r2=frozen_r2, identity_r2=persistence_r2,
                            pure_F_gain=frozen_r2-persistence_r2,
                            source_prediction_sha256=digest(path),
                            persistence_constructed_from_saved_GPU_current_prediction=True))
    if not rows:
        raise RuntimeError('No old OE GPU predictions found')
    write_csv(root / 'OLD_OE_F0_PERSISTENCE_COMPARISON.csv', rows)
    new = pd.read_csv(root / 'e_v2_pure_F_gain.csv')
    new = new[(new.track == 'main') & new.method.isin(['E_v2_F0', 'E_v2_context'])]
    old = pd.DataFrame(rows)
    summary = session_means(pd.concat([old, new], ignore_index=True), value='pure_F_gain')
    comparisons = []
    for seconds in (30, 60):
        for h in (128, 256):
            local = summary[(summary.context_seconds == seconds) & (summary.context_style == 'first')
                            & (summary.horizon_ms == h)]
            for method in ('E_v2_F0', 'E_v2_context'):
                comparisons.append(dict(method_a=method, method_b='old_OE_F0', context_seconds=seconds,
                    horizon_ms=h, **paired_stats(local[local.method == method], local[local.method == 'old_OE_F0'],
                                                 value='pure_F_gain')))
    add_bh(comparisons)
    write_json(root / 'STATE_IMPROVEMENT_PURE_F_STATISTICS.json', json_finite(dict(comparisons=comparisons,
        caveat='E-v2+F0 minus old OE+F0 isolates the state interface under identical F0. E-v2+Context-F additionally changes F; neither comparison is a refitted old-OE+Context-F control.')))


if __name__ == '__main__':
    main()
