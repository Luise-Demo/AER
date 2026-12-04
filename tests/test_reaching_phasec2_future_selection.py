import unittest
import pandas as pd
from src.body.evaluation.reaching_phasec2_future_selection import select_common_main_rank


class FutureSelectionTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([dict(fold_id=fold, branch=branch, session_id=f'{fold}_{sid}', K=rank,
            horizon_ms=horizon, track='main', seed=0, selection_scope='development_validation',
            reconstructed_r2={2: .50, 4: .52, 8: .523}[rank]+(.03 if branch == 'ldf' else 0))
            for fold, count in [('fold1', 1), ('fold2', 2), ('fold3', 4)] for branch in ('m6', 'ldf')
            for sid in range(count) for rank in (2, 4, 8) for horizon in (64, 128, 256)])

    def test_smallest_common_K_and_no_cross_selection(self):
        frame = self.frame()
        result = select_common_main_rank(frame)
        self.assertEqual(result['selected_K'], 4)
        self.assertAlmostEqual(result['pooled_validation_reconstruction'][8], .538)
        frame.loc[0, 'track'] = 'cross'
        with self.assertRaises(PermissionError):
            select_common_main_rank(frame)

    def test_pairing_and_missing_horizons_rejected(self):
        frame = self.frame()
        with self.assertRaises(ValueError):
            select_common_main_rank(frame.iloc[:-1])
        with self.assertRaisesRegex(ValueError, 'Duplicated'):
            select_common_main_rank(pd.concat([frame, frame.iloc[[0]]]))
        frame.loc[frame.branch.eq('ldf') & frame.session_id.eq('fold1_0'), 'session_id'] = 'unpaired'
        with self.assertRaisesRegex(ValueError, 'same validation sessions'):
            select_common_main_rank(frame)


if __name__ == '__main__':
    unittest.main()
