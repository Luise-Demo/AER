import unittest
import pandas as pd
from src.body.evaluation.reaching_phasec2_future_statistics import future_families


class FutureFamilyTests(unittest.TestCase):
    def test_registered_families_and_paired_gain_interaction(self):
        values = dict(m6_aer_identity=.2, m6_aer_F0=.3, m6_aer_sharedF=.34,
            m6_aer_contextF=.35, m6_aer_gatedF=.36, ldf_aer_contextHead=.37,
            m6_e1_identity=.15, m6_e1_F0=.23)
        rows = [dict(method=method, track=track, fold_id='fold1', session_id=f'indy_2016100{sid+1}_01',
                     seed=seed, context_seconds=seconds, context_style='first', repeat=0,
                     horizon_ms=horizon, evaluation_scope='development', mean_r2=value+sid*.02+seed*.001)
            for method, value in values.items() for track in ('main', 'cross')
            for horizon in ((128, 256) if track == 'main' else (192, 256, 384))
            for seconds in (30, 60) for sid in range(3) for seed in range(3)]
        frame = pd.DataFrame(rows)
        result = future_families(frame, samples=20, expected_sessions=3)
        self.assertEqual({k: len(v) for k, v in result.items()},
            dict(F=12, future_structure=4, gated_F=4, state_PureF=4, cross_replication=18))
        self.assertAlmostEqual(result['F'][0]['mean_delta'], .1)
        self.assertAlmostEqual(result['state_PureF'][0]['mean_delta'], .02)
        self.assertAlmostEqual(result['future_structure'][0]['mean_delta'], -.02)
        with self.assertRaisesRegex(ValueError, 'three seeds'):
            future_families(frame.iloc[:-1], samples=20, expected_sessions=3)
        frame.loc[0, 'evaluation_scope'] = 'retrospective'
        with self.assertRaises(PermissionError):
            future_families(frame, samples=20)


if __name__ == '__main__':
    unittest.main()
