"""Interaction sign and protected subset contracts."""
import unittest
import pandas as pd
from src.body.evaluation.reaching_phasec3_statistics import performance_subset,primary_interactions


class InteractionTests(unittest.TestCase):
    def fixture(self):
        panel=[f'indy_201601{day:02d}_01' for day in range(1,13)]
        rows=[]
        for i,session in enumerate(panel):
            for seed in range(3):
                for enc in ('GRU','TCN'):
                    for h in (0,128,256):
                        for family,path,value in [('F','identity',.1),('F','learned',.2 if enc=='GRU' else .3),
                                                  ('D','direct',.25)]:
                            rows.append(dict(session_id=session,seed=seed,encoder=enc,family=family,path=path,
                                history_ms=400,horizon_ms=h,split='test',mean_r2=value+i*.001+seed*.0001))
        return panel,pd.DataFrame(rows)

    def test_interactions_use_differences_of_differences(self):
        panel,raw=self.fixture()
        val=raw.copy();val['split']='validation'
        val.loc[val.horizon_ms.eq(0),'mean_r2']=.5
        subset=performance_subset(val,panel)
        result=primary_interactions(raw,panel,subset,bootstrap_samples=30)
        self.assertEqual(len(subset['sessions']),12)
        for name in ('recurrence_interaction','F_vs_direct_interaction'):
            for row in result['primary'][name]:
                self.assertAlmostEqual(row['mean_delta'],.1)
                self.assertEqual(row['n_sessions'],12)
                self.assertEqual(row['planned_family_size'],2)

    def test_test_data_cannot_choose_matching_subset(self):
        panel,raw=self.fixture()
        with self.assertRaises(PermissionError):
            performance_subset(raw,panel)

    def test_missing_seed_is_not_silently_averaged(self):
        panel,raw=self.fixture()
        val=raw.copy();val['split']='validation'
        with self.assertRaises(ValueError):
            performance_subset(val.iloc[1:],panel)


if __name__=='__main__':
    unittest.main()
