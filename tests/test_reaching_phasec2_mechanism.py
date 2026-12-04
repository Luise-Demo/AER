import unittest
import numpy as np
import pandas as pd
from src.body.evaluation.reaching_phasec2_mechanism import channel_summary, coefficient_stability


class MechanismTests(unittest.TestCase):
    def test_channel_energy_and_O_are_distinct(self):
        matrix = np.eye(96)
        matrix[0, 0] += 3
        matrix[0, 1] = 4
        value = channel_summary(matrix, np.zeros(96), 2*matrix, np.ones(96))
        self.assertAlmostEqual(value['diag_fraction'], .6, places=7)
        self.assertAlmostEqual(value['offdiag_fraction'], .8, places=7)
        self.assertAlmostEqual(value['diag_squared_fraction']+value['offdiag_squared_fraction'], 1, places=7)
        self.assertAlmostEqual(value['effective_rank_delta'], 1)
        identity = channel_summary(np.eye(96), np.zeros(96), 2*np.eye(96), np.zeros(96))
        self.assertFalse(identity['fractions_defined'])
        self.assertEqual(identity['effective_rank_delta'], 0)
        self.assertGreater(identity['effective_O_composed_delta_norm'], 0)

    def test_fixed_basis_variance_and_invalid_contexts(self):
        rows = [dict(fold_id='fold1', source_family='m3', seed=seed, method='a', context_seconds=60,
                     coefficient_group='projection', session_id=str(sid), context_style='random',
                     repeat=repeat, coefficients=[center+repeat])
                for seed in (0, 1) for sid, center in enumerate([0., 3.]) for repeat in range(3)]
        result = coefficient_stability(pd.DataFrame(rows))
        self.assertEqual(len(result), 2)
        np.testing.assert_allclose(result.within_session_sample_variance, 1.)
        np.testing.assert_allclose(result.between_session_mean_sample_variance, 4.5)
        np.testing.assert_allclose(result.within_over_between_variance, 1/4.5)
        self.assertTrue((result.zero_norm_cosine_pairs == 2).all())
        with self.assertRaisesRegex(ValueError, 'three registered'):
            coefficient_stability(pd.DataFrame(rows[:-1]))
        with self.assertRaisesRegex(ValueError, 'Duplicated'):
            coefficient_stability(pd.DataFrame(rows+[rows[0]]))


if __name__ == '__main__':
    unittest.main()
