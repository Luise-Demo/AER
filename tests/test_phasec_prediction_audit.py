"""Acceptance checks for the independent saved-prediction auditor."""
import csv
import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.scripts.audit_phasec_predictions import audit, digest


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class PredictionAuditTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='phasec-auditor-fixture-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / 'chronological'
        self.output.mkdir()
        spec = dict(seeds=[0], context_seconds=[5], context_repeats=1, evaluation_sample_step=1)
        put(self.root / 'resolved_protocol.json', dict(config=dict(phaseC=spec)))
        put(self.root / 'provenance_audit.json', dict(models=[], reports={}, normalization=dict(
            velocity_std=[2., 3.], velocity_mean=[4., 5.])))
        (self.root / 'phaseC_session_split.csv').write_text('session_id,role\nindy_fixture,meta_test\n')
        lock = dict(artifact_hashes={str(self.root / 'resolved_protocol.json'): digest(self.root / 'resolved_protocol.json')},
                    arms={'0': ['Frozen M6']}, contexts=[5], random_context_repeats=1,
                    test_sessions=['indy_fixture'], selection=dict(meta_test_used=False))
        put(self.output / 'FINAL_MODEL_LOCK.json', lock)
        lock_hash = digest(self.output / 'FINAL_MODEL_LOCK.json')
        self.rows, coefficients, self.records = [], [], []
        horizons = np.array([0, 16, 32, 64])
        origins = np.arange(106, 110)
        truth = np.empty((4, 4, 2), dtype=np.float64)
        for i in range(4):
            truth[i, :, 0] = i + horizons
            truth[i, :, 1] = 2 * i + horizons
        # Known answer: R²=.95/.9875, physical RMSE=.5/.75, Pearson r=1.
        prediction = truth + .25
        for style in ('first', 'random'):
            directory = self.output / 'final_episodes' / 'seed0' / 'indy_fixture' / f'5s_{style}_0'
            directory.mkdir(parents=True)
            index_path = directory / 'indices.npz'
            intervals = [[0, 1000], [1000, 1250]] if style == 'first' else [[8, 1008], [1016, 1266]]
            np.savez_compressed(index_path, context_intervals=np.array(intervals), query_origins=origins,
                                context_split='train', query_split='test', session_id='indy_fixture', context_seconds=5,
                                count_lookback_steps=7, history_steps=100, max_future_steps=96, label_support_extra_steps=15)
            predictions_path = directory / 'arm_fixture_predictions.npz'
            np.savez_compressed(predictions_path, truth=truth, predictions=prediction, origins=origins, horizons=horizons)
            metadata = dict(protocol='chronological', session_id='indy_fixture', seed=0, method='Frozen M6',
                            context_seconds=5, context_style=style, context_repeat=0, query_split='test', analysis_only=False)
            rows = []
            for h in horizons:
                rows.append(dict(**metadata, horizon_steps=int(h), horizon_ms=int(h) * 4, num_samples=4,
                                 r2_x=.95, r2_y=.9875, mean_r2=.96875,
                                 rmse_x_mm_s=.5, rmse_y_mm_s=.75, rmse_mm_s=np.sqrt(.40625),
                                 pearson_r_x=1., pearson_r_y=1., mean_pearson_r=1.))
            coefficient = dict(**metadata, horizons=horizons.tolist())
            path = directory / 'arm_fixture.json'
            put(path, dict(rows=rows, coefficients=coefficient, indices_sha256=digest(index_path),
                           predictions_sha256=digest(predictions_path), lock_sha256=lock_hash))
            self.rows.extend(rows)
            coefficients.append(coefficient)
            self.records.append(path)
        self.write_csv(self.rows)
        put(self.output / 'context_F_coefficients.json', coefficients)
        put(self.output / 'MAIN_PREDICTIONS_COMPLETED.json', dict(
            completed_at=dt.datetime.now(dt.timezone.utc).isoformat(), model_lock_sha256=lock_hash,
            rows=len(self.rows), test_sessions=['indy_fixture']))

    def write_csv(self, rows):
        with (self.output / 'phaseC_runs_long.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_accepts_known_physical_metrics(self):
        result = audit(self.root, 'chronological')
        self.assertEqual(result['status'], 'passed')
        self.assertEqual((result['conditions'], result['prediction_files'], result['metric_rows']), (2, 2, 8))
        self.assertLess(result['maximum_r2_absolute_difference'], 1e-12)

    def test_rejects_wrong_physical_units(self):
        record = json.loads(self.records[0].read_text())
        record['rows'][0]['rmse_x_mm_s'] = .25  # Normalized error mislabeled as physical units.
        put(self.records[0], record)
        with self.assertRaisesRegex(AssertionError, 'Physical metrics do not match saved arrays'):
            audit(self.root, 'chronological')

    def test_rejects_missing_summary_row(self):
        self.write_csv(self.rows[:-1])
        with self.assertRaisesRegex(AssertionError, 'CSV does not cover every saved prediction metric'):
            audit(self.root, 'chronological')

    def test_rejects_changed_prediction_file(self):
        path = self.records[0].with_name('arm_fixture_predictions.npz')
        with path.open('ab') as handle:
            handle.write(b'changed')
        with self.assertRaisesRegex(AssertionError, 'Prediction hash mismatch'):
            audit(self.root, 'chronological')


if __name__ == '__main__':
    unittest.main()
