import unittest
import numpy as np
import pandas as pd
from .score import metrics
from .common import setup, read, batch_plan

class ContractTests(unittest.TestCase):
    def test_missing_class_keeps_trials_and_accuracy(self):
        m=metrics([0,0,1],[0,1,1],3)
        self.assertEqual(m['n'],3);self.assertAlmostEqual(m['accuracy'],2/3)
        self.assertTrue(np.isnan(m['balanced_accuracy']));self.assertTrue(np.isnan(m['macro_f1']))
        self.assertTrue(np.isnan(m['recall_2']))
        pooled=metrics([0,0,1,2],[0,1,1,2],3)
        self.assertAlmostEqual(pooled['balanced_accuracy'],(0.5+1+1)/3)
    def test_day_pooling_is_not_session_f1_average(self):
        a=metrics([0,1,2],[0,0,0],3);b=metrics([0,0,0,1,2],[0,0,0,1,2],3)
        pooled=metrics([0,1,2,0,0,0,1,2],[0,0,0,0,0,0,1,2],3)
        self.assertNotAlmostEqual(pooled['macro_f1'],(a['macro_f1']+b['macro_f1'])/2)
    def test_batch_plan_prefix_is_paired(self):
        pools={'a':[1,2,3],'b':[4,5]}
        self.assertEqual(batch_plan(pools,20,7),batch_plan(pools,40,7)[:20])
        self.assertTrue(all(len(ids)==32 for _,ids in batch_plan(pools,20,7)))
    def test_actual_source_roles_and_no_gradient_prefix(self):
        c,o,r=setup();p=pd.read_csv(o/'source_permissions.csv');train=pd.read_csv(o/'source/training_rows.csv')
        self.assertFalse(p.duplicated(['task','trial_uid']).any())
        self.assertFalse(train.prefix.any());self.assertTrue(train.query_eligible.all())
        self.assertTrue(set(train.stage)<={'F','L','S','validation'})
        self.assertEqual(set(train.date),{c['source_date']})
        counts=p[p.stage=='F'].groupby('task').size().to_dict()
        self.assertEqual(counts,{'position5':226,'rotation5':267,'brightness4':196})
        eligible=pd.read_csv(o/'teacher_eligibility.csv').groupby('task').teacher_eligible.sum().to_dict()
        self.assertEqual(eligible,dict.fromkeys(c['tasks'],3))
        self.assertTrue(read(o/'audits/split_checks.json')['C01_roles_and_prefix_identical'])

if __name__=='__main__':unittest.main()
