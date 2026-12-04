"""Final statistics keep main/cross models and inferential scopes distinct."""
import unittest
from unittest.mock import patch
import pandas as pd
from src.body.evaluation.reaching_phasec1_probes import paired_stats
from src.body.evaluation.report_reaching_phasec1_final_transfer import final_comparisons


class FinalStatisticsContracts(unittest.TestCase):
    def test_track_scope_and_multiple_comparison_families(self):
        rows = []
        for sid in [f'loco_2017010{i+1}_02' for i in range(5)]:
            for seconds in (30, 60):
                for h in (0, 128, 192, 256, 384):
                    methods = [('baseline', 'old_oe', .05), ('baseline', 'gru_current_full_11', .2)]
                    for track in ('main', 'cross'):
                        value = .3 if track == 'main' else .7
                        methods += [(track, 'E_v2_identity', 0.), (track, 'E_v2_F0', .1),
                                    (track, 'E_v2_context', value), (track, 'E_v2_shared', .15),
                                    (track, 'E_v2_gate', value)]
                        methods += [('baseline', f'gru_{track}_finite_{budget}', .5 if track == 'main' else .6)
                                    for budget in ('11', 'matched')]
                    rows += [dict(fold_id='fold3', session_id=sid, context_seconds=seconds,
                                  context_style='first', horizon_ms=h, track=track, method=method, mean_r2=value)
                             for track, method, value in methods]
        with patch('src.body.evaluation.report_reaching_phasec1_final_transfer.paired_stats',
                   side_effect=lambda a, b: paired_stats(a, b, samples=64)):
            result = final_comparisons(pd.DataFrame(rows), 'reserved_test_scope')
        self.assertEqual({key: len(value) for key, value in result.items()},
                         dict(primary=20, pure_F=8, gate_secondary=4, cross_horizon=24))
        for records in result.values():
            self.assertTrue(all(r['inference_scope'] == 'reserved_test_scope' for r in records))
            self.assertTrue(all(r['n_sessions'] == 5 for r in records))
        main = next(r for r in result['primary'] if r['method_b'] == 'gru_main_finite_matched')
        cross = next(r for r in result['cross_horizon'] if r['method_b'] == 'gru_cross_finite_matched')
        self.assertAlmostEqual(main['mean_delta'], -.2)
        self.assertAlmostEqual(cross['mean_delta'], .1)


if __name__ == '__main__':
    unittest.main()
