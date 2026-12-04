"""Summarize audited final predictions without model selection or neural computation."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def summarize(retrospective: bool) -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    stem = 'retrospective_old_metatest' if retrospective else 'phaseC2_context_duration_sensitivity'
    marker = root / ('RETROSPECTIVE_INDEPENDENT_VERIFICATION.json' if retrospective else
                     'CONTEXT_DURATION_INDEPENDENT_VERIFICATION.json')
    audit = read_json(marker)
    assert audit['status'] == 'passed'
    verify_hashes(audit['artifact_hashes'])
    path = root / (stem + '_session_summary.csv')
    table = pd.read_csv(path)
    expected = 12 if retrospective else 11
    dimensions = ['track', 'method', 'context_seconds', 'context_style', 'horizon_ms']
    assert np.isfinite(table.mean_r2).all() and table.seed_count.eq(3).all()
    assert not table.duplicated(dimensions + ['fold_id', 'session_id']).any()
    records = []
    for keys, rows in table.groupby(dimensions):
        assert len(rows) == expected and rows.session_id.nunique() == expected
        native_keys = [value.item() if isinstance(value, np.generic) else value for value in keys]
        records.append(dict(zip(dimensions, native_keys), mean_r2=float(rows.mean_r2.mean()),
                            median_session_r2=float(rows.mean_r2.median()), sessions=len(rows)))
    output = root / ('RETROSPECTIVE_REPORT_EVIDENCE.json' if retrospective else
                     'CONTEXT_DURATION_REPORT_EVIDENCE.json')
    evidence = dict(at=timestamp(), status='passed', summaries=records,
        artifact_hashes={str(path): digest(path), str(marker): digest(marker),
                         str(Path(__file__).resolve()): digest(Path(__file__))},
        no_model_selection=True, no_neural_forward=True, previously_exposed=retrospective,
        confirmatory=False, duration_contrasts_descriptive_only=True)
    if retrospective:
        stats_path = root / 'RETROSPECTIVE_FUTURE_STATISTICS.json'
        evidence['future_statistics'] = read_json(stats_path)
        evidence['artifact_hashes'][str(stats_path)] = digest(stats_path)
    write_json(output, evidence)
    compact = pd.DataFrame(records)
    print(compact[compact.context_style.eq('first') & compact.horizon_ms.isin([0, 128, 256])]
          .to_string(index=False), flush=True)
    if retrospective:
        fields = ['method_a', 'method_b', 'contrast', 'horizon_ms', 'mean_delta', 'ci_low',
                  'ci_high', 'bh_q', 'fraction_improved']
        for family, entries in evidence['future_statistics'].items():
            print(family, [{key: row[key] for key in fields if key in row}
                           for row in entries if row['context_seconds'] == 60], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--retrospective', action='store_true')
    summarize(parser.parse_args().retrospective)
