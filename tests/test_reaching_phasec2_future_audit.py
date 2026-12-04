import unittest
import numpy as np
import pandas as pd

from src.body.trainers.reaching_phasec import physical_metrics
from src.scripts.audit_reaching_phasec2_future import verify_metrics


class FutureAuditTests(unittest.TestCase):
    def test_future_axis_and_physical_units_and_tampering(self):
        rng = np.random.default_rng(926)
        truth = rng.normal(size=(37, 3, 2)).astype('float32')
        prediction = truth+rng.normal(scale=.2, size=truth.shape).astype('float32')
        audit = {'normalization': {'velocity_std': [17., 41.], 'velocity_mean': [12., -6.]}}
        horizons = [0, 128, 256]
        rows = [dict(horizon_ms=h, prediction_key='prediction_context',
                     **physical_metrics(truth[:, i], prediction[:, i], audit)) for i, h in enumerate(horizons)]
        arrays = dict(truth=truth, prediction_context=prediction, horizons_ms=np.asarray(horizons))
        self.assertLess(verify_metrics(arrays, pd.DataFrame(rows), np.asarray([17., 41.])), 1e-12)
        changed = prediction.copy(); changed[:, 1] += 1
        with self.assertRaises(AssertionError):
            verify_metrics(dict(arrays, prediction_context=changed), pd.DataFrame(rows), np.asarray([17., 41.]))
        with self.assertRaises(AssertionError):
            verify_metrics(arrays, pd.DataFrame(rows), np.asarray([41., 17.]))


if __name__ == '__main__':
    unittest.main()
