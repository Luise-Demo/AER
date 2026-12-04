import unittest
import pandas as pd
from src.body.evaluation.reaching_phasec2_aer_plan import retained_plan
from src.body.evaluation.reaching_phasec2_current_statistics import compute_current_families


class CurrentStatisticsTests(unittest.TestCase):
    def inputs(self, eligible):
        decision = dict(status='locked', selection_split='validation',
            selected_per_location={f'AER{i}': dict(rank=0 if i == 0 else 4) for i in range(5)},
            combination_eligible=dict(AER5=eligible, AER6=eligible),
            combination_ranks=dict(AER5=4, AER6=4), AER6_channel_kind='mixing')
        plan = retained_plan(decision)
        selected = {a['base']: a for a in plan if a['location'] == 'AER2' and a['dof'] == 6}
        lock = dict(status='locked', selection_horizon_ms=0, fold_test_scores_used=False,
            retained_arms=plan, selected_arms=selected, selected_single_budget6_common='AER2_r4_d6_o1')
        methods = [(a['id'], a['base'], .4 + .001*int(a['location'][-1]) + .0001*a['dof'])
            if a['location'] != 'FullHyper' else (a['id'], a['base'], .39) for a in plan]
        methods += [(f'{s}_E1_r8_d6_o1', s, .38) for s in ('m3', 'm6')]
        methods += [(f'{s}_frozen', s, .03) for s in ('m3', 'm6')]
        rows = []
        for method, source, score in methods:
            for i in range(11):
                for seed in (0, 1, 2):
                    for seconds in (30, 60):
                        rows.append(dict(method=method, source_family=source,
                            fold_id='fold1' if i < 5 else 'fold2' if i < 8 else 'fold3',
                            session_id=f'indy_201601{i+1:02d}_01', seed=seed, context_seconds=seconds,
                            context_style='first', repeat=0, horizon_ms=0, evaluation_scope='development',
                            mean_r2=score+.01*(source == 'm6')+.001*seed+.001*i))
        return pd.DataFrame(rows), lock

    def test_complete_primary_families_and_session_unit(self):
        families, summary = compute_current_families(*self.inputs(True), samples=50)
        self.assertEqual(len(families['representation']), 4)
        self.assertEqual(len(families['AER']), 4)
        self.assertEqual(len(families['location']), 32)
        self.assertEqual(len(families['shared_code']), 12)
        self.assertTrue((summary.seed_count == 3).all())
        self.assertEqual(families['representation'][0]['n_sessions'], 11)
        self.assertAlmostEqual(families['representation'][0]['mean_delta'], .01)

    def test_gated_models_are_not_fake_observations_or_a_smaller_family(self):
        families, _ = compute_current_families(*self.inputs(False), samples=50)
        missing = [r for r in families['location'] if r.get('metric_observations') is False]
        self.assertEqual(len(missing), 12)
        self.assertTrue(all(r['wilcoxon_p'] is None and r['bh_q'] is None for r in missing))
        self.assertTrue(all(r['planned_family_size'] == 32 for r in families['location']))
        self.assertEqual(families['shared_code'], [])


if __name__ == '__main__':
    unittest.main()
