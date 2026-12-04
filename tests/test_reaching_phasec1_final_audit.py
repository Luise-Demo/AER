"""Catch final metric corruption and context/horizon misassignment."""
import unittest
import numpy as np
from src.scripts.audit_reaching_phasec1_final_transfer import check_prediction, HORIZONS
from src.body.evaluation.reaching_phasec1_probes import mean_r2


class FinalAuditContracts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        truth = rng.normal(size=(40, 6, 2))
        pred = truth + rng.normal(scale=.2, size=truth.shape)
        self.origins, self.intervals = np.arange(40)+106, np.asarray([[0, 7500]])
        self.saved = dict(truth=truth, predictions=pred, horizons_ms=np.asarray(HORIZONS),
                          query_origins=self.origins, context_intervals=self.intervals)
        self.rows = [dict(session_id='synthetic', seed=0, track='main', method='E_v2_context',
            context_seconds=30, context_style='first', repeat=0, horizon_ms=h,
            num_samples=40, mean_r2=mean_r2(truth[:, i], pred[:, i])) for i, h in enumerate(HORIZONS)]

    def test_correct_and_corrupt_metrics(self):
        rows, error = check_prediction(self.saved, self.rows, self.origins, self.intervals)
        self.assertEqual(len(rows), 6)
        self.assertEqual(error, 0.)
        self.rows[2]['mean_r2'] += .01
        with self.assertRaises(AssertionError):
            check_prediction(self.saved, self.rows, self.origins, self.intervals)

    def test_missing_horizon_and_misaligned_context(self):
        with self.assertRaises(AssertionError):
            check_prediction(self.saved, self.rows[:-1], self.origins, self.intervals)
        with self.assertRaises(AssertionError):
            check_prediction(self.saved, self.rows, self.origins+1, self.intervals)
        with self.assertRaises(AssertionError):
            check_prediction(self.saved, self.rows, self.origins, self.intervals+1)


if __name__ == '__main__':
    unittest.main()
