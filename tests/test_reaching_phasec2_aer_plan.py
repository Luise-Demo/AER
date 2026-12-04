import unittest
import pandas as pd
from src.body.evaluation.reaching_phasec2_aer_plan import common_key, retained_plan, select_final_aer


class AERPlanTests(unittest.TestCase):
    def decision(self, eligible=True):
        return dict(status='locked', selection_split='validation',
            selected_per_location={f'AER{i}': dict(rank=0 if i == 0 else 4) for i in range(5)},
            combination_eligible=dict(AER5=eligible, AER6=eligible),
            combination_ranks=dict(AER5=4, AER6=4), AER6_channel_kind='mixing')

    def table(self):
        plan = retained_plan(self.decision())
        rows, counts = [], {}
        for arm in plan:
            counts[arm['id']] = 20000 + 10*arm['dof'] + 1000*int(arm['location'][-1]) if arm['location'] != 'FullHyper' else 4000000
            score = .50
            if arm['location'] == 'AER2':
                score = .603 if arm['dof'] == 6 else .606
            if arm['location'] in ('AER4', 'FullHyper') or arm['dof'] == 24:
                score = .95
            for fold in ('fold1', 'fold2', 'fold3'):
                for seed in (0, 1, 2):
                    rows.append(dict(method=arm['id'], source_family=arm['base'], fold_id=fold,
                        seed=seed, session_id=fold+'_validation', selection_split='validation',
                        horizon_ms=0, context_seconds=60, mean_r2=score))
        return pd.DataFrame(rows), plan, counts

    def test_descriptors_match_gate_budget_and_source_coverage(self):
        plan = retained_plan(self.decision())
        self.assertEqual(len(plan), 50)
        self.assertEqual(len({common_key(a) for a in plan}), 25)
        self.assertEqual(len(retained_plan(self.decision(False))), 32)
        self.assertEqual({a['dof'] for a in plan if a['location'] == 'AER6'}, {6, 12, 24})

    def test_capacity_controls_cannot_win_and_small_budget_uses_tolerance(self):
        rows, plan, counts = self.table()
        result = select_final_aer(rows, plan, counts)
        self.assertEqual(result['selected_common'], 'AER2_r4_d6_o1')
        self.assertEqual({a['dof'] for a in result['high_capacity_arms'].values()}, {24})

    def test_reject_test_leakage_missing_seeds_and_duplicates(self):
        rows, plan, counts = self.table()
        wrong = rows.copy(); wrong.loc[0, 'selection_split'] = 'test'
        with self.assertRaises(PermissionError):
            select_final_aer(wrong, plan, counts)
        with self.assertRaises(ValueError):
            select_final_aer(rows[rows.seed != 2], plan, counts)
        with self.assertRaises(ValueError):
            select_final_aer(pd.concat([rows, rows.iloc[:1]]), plan, counts)


if __name__ == '__main__':
    unittest.main()
