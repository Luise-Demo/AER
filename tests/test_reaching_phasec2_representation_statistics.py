import unittest
import numpy as np
import pandas as pd
from src.body.evaluation.reaching_phasec2_representation_statistics import representation_families


class RepresentationFamilyTests(unittest.TestCase):
    def test_full_families_and_joint_three_seed_eligibility(self):
        lock = dict(selected_arms=dict(m3=dict(id='m3_aer'), m6=dict(id='m6_aer')))
        rows = []
        for method, offset in [('m3_E1_r8_d6_o1', 0.), ('m6_E1_r8_d6_o1', .1),
                               ('m3_aer', .2), ('m6_aer', .3)]:
            for seconds in (30, 60):
                for session in range(3):
                    for seed in range(3):
                        value = offset+session*.1+seed*.01
                        rows.append(dict(method=method, fold_id='fold1', session_id=f'indy_2016100{session+1}_01',
                            seed=seed, context_seconds=seconds, context_style='first', horizon_ms=0,
                            behavior_conditioned_reliable=True, mean_mismatch_rms=value,
                            covariance_mismatch=value, source_linear_probe_r2=value,
                            effective_rank=value+1, linear_cka=value, procrustes_residual=value))
        frame = pd.DataFrame(rows)
        mask = frame.method.eq('m3_aer') & frame.context_seconds.eq(60) & frame.seed.eq(1) & \
               frame.session_id.eq('indy_20161001_01')
        frame.loc[mask, 'covariance_mismatch'] = np.nan
        result = representation_families(frame, lock, samples=20)
        self.assertEqual({k: len(v) for k, v in result.items()},
                         dict(geometry=16, source_probe=8, representation_shape=24))
        excluded = [r for r in result['geometry'] if r['status'] != 'computed']
        self.assertEqual(len(excluded), 2)
        self.assertTrue(all(r['jointly_eligible_sessions'] == 2 and r['bh_q'] is None for r in excluded))
        self.assertTrue(all(r['planned_BH_family_size'] == 16 for r in result['geometry']))
        source = result['source_probe'][2]
        self.assertEqual(source['contrast'], 'AER_source')
        self.assertAlmostEqual(source['mean_delta'], .1)
        with self.assertRaisesRegex(ValueError, 'unique representation'):
            representation_families(pd.concat([frame, frame.iloc[[0]]]), lock, samples=20)


if __name__ == '__main__':
    unittest.main()
