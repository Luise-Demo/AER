"""Independent metrics, context provenance and labels for final C.2 evaluations."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, context_intervals, query_origins, stable_seed
from src.body.evaluation.reaching_phasec1_probes import session_means
from src.body.evaluation.reaching_phasec2_future_statistics import future_families
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment, timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.scripts.audit_reaching_phasec2_future import verify_metrics


def run(retrospective: bool) -> None:
    config, _ = load_config('configs/reaching/phaseC2_part_c.yaml')
    root = Path(config['outputs']['phaseC2_root']).resolve()
    name = 'retrospective_old_metatest' if retrospective else 'phaseC2_context_duration_sensitivity'
    destination = root / ('RETROSPECTIVE_INDEPENDENT_VERIFICATION.json' if retrospective else 'CONTEXT_DURATION_INDEPENDENT_VERIFICATION.json')
    if destination.exists():
        old = read_json(destination)
        assert old['status'] == 'passed'
        verify_hashes(old['artifact_hashes'])
        return
    marker = root / (name.upper()+'_COMPLETED.json')
    record = read_json(marker)
    assert record['status'] == 'completed'
    verify_hashes(record['artifact_hashes'])
    table = pd.read_csv(root / (name+'.csv'))
    keys = ['fold_id', 'session_id', 'seed', 'method', 'context_seconds', 'context_style', 'repeat', 'horizon_ms']
    assert not table.duplicated(keys).any() and set(table.seed) == {0, 1, 2}
    scope = config['phaseC1']['retrospective_label'] if retrospective else 'development'
    assert set(table.evaluation_scope) == {scope}
    assert set(table.context_seconds) == ({30, 60} if retrospective else {5, 15, 120})
    assert len(set(table.session_id)) == (12 if retrospective else 11)
    if not retrospective:
        assert set(table.context_style) == {'first'} and table.context_duration_outside_training.all()
    dimensions = ('track', 'method', 'context_seconds', 'context_style', 'horizon_ms')
    sessions = session_means(table, dimensions=dimensions)
    assert sessions.seed_count.eq(3).all()
    artifacts, maximum, count = {}, 0., 0
    scale = np.asarray(read_json(root / 'PHASEC2_PROVENANCE_AUDIT.json')['normalization']['velocity_std'])
    for fold, fold_rows in table.groupby('fold_id'):
        exp = DevelopmentExperiment(config, fold, torch.device('cpu'))
        if retrospective:
            assert fold == 'fold3'
        for filename, rows in fold_rows.groupby('prediction_file'):
            path, row = Path(filename), rows.iloc[0]
            marker_path = path.with_suffix('.json')
            saved = read_json(marker_path)
            assert saved['sha256'] == digest(path)
            purpose = 'retrospective_evaluation' if retrospective else 'architecture_selection'
            data = exp.data(row.session_id, purpose)
            expected_context = context_intervals(len(data.aligned['train'].spikes), int(row.context_seconds),
                stable_seed('phaseC1_evaluation', fold, row.session_id, int(row.context_seconds), row.context_style, int(row['repeat'])), row.context_style)
            expected_origins = query_origins(len(data.aligned['test'].spikes), step=config['phaseC1']['evaluation_sample_step'])
            with np.load(path, allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays['context_intervals'], expected_context)
                np.testing.assert_array_equal(arrays['query_origins'], expected_origins)
                offsets = arrays['horizons_ms']//4
                expected_truth = data.aligned['test'].velocity[expected_origins[:, None]+offsets]
                np.testing.assert_array_equal(arrays['truth'], expected_truth)
                maximum = max(maximum, verify_metrics(arrays, rows, scale))
                for key in arrays.files:
                    if key.startswith('prediction_'):
                        np.testing.assert_array_equal(arrays[key][:, 0], arrays['prediction_source'][:, 0])
            artifacts[str(path)] = digest(path); artifacts[str(marker_path)] = digest(marker_path)
            count += 1
        del exp
    summary_path = root / (name+'_session_summary.csv')
    write_csv(summary_path, sessions.to_dict('records'))
    if retrospective:
        statistics = future_families(table, expected_sessions=12)
        output = root / 'RETROSPECTIVE_FUTURE_STATISTICS.json'
        write_json(output, statistics); artifacts[str(output)] = digest(output)
    for path in (summary_path, marker, root / (name+'.csv'), Path(__file__).resolve()):
        artifacts[str(path)] = digest(path)
    write_json(destination, dict(status='passed', at=timestamp(), artifact_hashes=artifacts,
        prediction_files=count, maximum_independent_metric_difference=maximum,
        independently_reconstructed_label_offsets_and_context_intervals=True, neural_forward_on_CPU=False,
        retrospective=retrospective, previously_exposed=retrospective, confirmatory=False,
        context_duration_only_descriptive=not retrospective))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--retrospective', action='store_true')
    run(parser.parse_args().retrospective)
