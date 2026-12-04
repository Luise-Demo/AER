"""Check the independent metric audit with analytically known errors."""
import unittest
import numpy as np
from src.scripts.audit_reaching_phasec2_part_a import independent_current_r2


class NumericalAuditTests(unittest.TestCase):
    def test_axis_specific_error_and_affine_units(self):
        truth = np.array([[-1., -2.], [0., 0.], [1., 2.]])
        prediction = truth + [1., 1.]
        np.testing.assert_allclose(independent_current_r2(truth, prediction), [-.5, .625])
        np.testing.assert_allclose(independent_current_r2(truth*[3., 7.]+[6., 11.],
            prediction*[3., 7.]+[6., 11.]), [-.5, .625])

    def test_undefined_and_invalid_metrics_rejected(self):
        with self.assertRaises(ValueError):
            independent_current_r2(np.zeros((4, 2)), np.zeros((4, 2)))
        with self.assertRaises(ValueError):
            independent_current_r2(np.ones((4, 2)), np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            independent_current_r2(np.full((4, 2), np.nan), np.zeros((4, 2)))


if __name__ == '__main__':
    unittest.main()
