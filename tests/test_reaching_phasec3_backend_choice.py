"""Compute backend selection must use both timing proxies, never accuracy."""
import unittest
from src.scripts.decide_reaching_phasec3_backend import decide


class BackendChoiceContracts(unittest.TestCase):
    def benchmark(self,current=.01,teacher=.02):
        return dict(status='completed',formal_data_accessed=False,
            equivalence=[dict(batch=batch,dtype='torch.float32',device='cuda:0') for batch in (4,192)],
            measurements=[dict(encoder='TCN',backend=backend,batch=batch,backward=backward,median_seconds=value)
                for backend,batch,backward,value in [('reference',192,True,.1),('reference',768,False,.04),
                    ('shift_products',192,True,current),('shift_products',768,False,teacher)]])

    def test_current_and_future_proxy_thresholds(self):
        self.assertEqual(decide(self.benchmark())['selected_backend'],'shift_products')
        self.assertEqual(decide(self.benchmark(current=.08))['selected_backend'],'reference_conv1d')
        self.assertEqual(decide(self.benchmark(teacher=.2))['selected_backend'],'reference_conv1d')

    def test_no_decision_from_missing_equivalence_or_real_data(self):
        for key,value in [('equivalence',[]),('formal_data_accessed',True),('status','failed')]:
            fixture=self.benchmark();fixture[key]=value
            with self.assertRaises(ValueError):
                decide(fixture)


if __name__=='__main__':
    unittest.main()
