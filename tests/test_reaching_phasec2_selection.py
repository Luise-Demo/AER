import unittest
import pandas as pd
from src.body.evaluation.reaching_phasec2_selection import base_selection


class AERSelectionTests(unittest.TestCase):
    def tables(self):
        rows, baseline = [], []
        for fold in ('fold1', 'fold2', 'fold3'):
            for source in ('m3', 'm6'):
                common = dict(fold_id=fold, source_family=source, seed=0,
                              selection_split='validation', horizon_ms=0, context_seconds=60)
                baseline.append(dict(**common, mean_r2=.1))
                for location in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'):
                    for rank in ([0] if location == 'AER0' else [2, 4, 8]):
                        rows.append(dict(**common, location=location, rank=rank,
                            mean_r2={0:.4, 2:.504, 4:.507, 8:.510}[rank]))
        return pd.DataFrame(rows), pd.DataFrame(baseline)

    def test_rank_tolerance_and_common_gate(self):
        result = base_selection(*self.tables())
        self.assertEqual(result['selected_per_location']['AER2']['rank'], 4)
        self.assertEqual(result['combination_ranks'], dict(AER5=4, AER6=4))
        self.assertEqual(result['combination_eligible'], dict(AER5=True, AER6=True))

    def test_reject_test_future_and_missing_source_fold_cells(self):
        rows, frozen = self.tables()
        for column, value in [('selection_split', 'fold_test'), ('horizon_ms', 128)]:
            wrong = rows.copy(); wrong.loc[0, column] = value
            with self.assertRaises(PermissionError):
                base_selection(wrong, frozen)
        with self.assertRaises(ValueError):
            base_selection(rows.iloc[1:], frozen)

    def test_one_useless_component_prevents_combination(self):
        rows, frozen = self.tables()
        rows.loc[rows.location == 'AER3', 'mean_r2'] = .105
        result = base_selection(rows, frozen)
        self.assertEqual(result['combination_eligible'], dict(AER5=False, AER6=False))


if __name__ == '__main__':
    unittest.main()
