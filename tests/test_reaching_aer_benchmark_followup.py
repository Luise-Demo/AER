"""Risks added by post-lock diagnostics and external representation wrappers."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import TimeContract, assert_disjoint
from src.body.data.reaching_aer_benchmark.episodes import WindowBank
from src.body.models.reaching_aer_benchmark import BenchmarkAER, current_model
from src.body.trainers.reaching_aer_benchmark.diagnostics import Repair, diagnostic_blocks
from src.body.benchmarks.aer_benchmark.data import common_query, representation
from src.body.benchmarks.aer_benchmark.mpa import make_snn, adapt
from tests.test_reaching_aer_benchmark_contracts import context


class MockReader:
    start,stop=3.,100.
    contract=TimeContract()
    def counts(self, ends, *, allowed, purpose):
        return np.tile(ends[:,None],(1,96)).astype('float32')


class FollowupContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(0)

    def test_window_bank_preserves_physical_endpoints_and_history(self):
        for c in (TimeContract(),TimeContract(20,20,400,count_interval='left_open_right_closed')):
            reader=MockReader(); reader.contract=c
            q=c.query_endpoints(reader.start,reader.stop,60)
            bank=WindowBank(reader,q,allowed=(reader.start+60,reader.stop),purpose='test')
            x=bank.batch(np.asarray([2,0]))
            np.testing.assert_allclose(x[:,-1,0],q[[2,0]],atol=1e-5)
            np.testing.assert_allclose(x[:,0,0],q[[2,0]]-(c.history_bins-1)*c.stride_ms/1000,atol=1e-5)
            self.assertEqual(x.shape,(2,c.history_bins,96))

    def test_diagnostic_budget_includes_disjoint_validation(self):
        reader=MockReader()
        for budget in (5,30,60):
            times,intervals=diagnostic_blocks(reader,budget)
            self.assertAlmostEqual(sum(b-a for a,b in intervals),budget)
            self.assertTrue(all(len(t)>1 for t in times))
            assert_disjoint(reader.contract.neural_support(times[1]), np.asarray([intervals[0]]))
            self.assertLess(times[0][-1]+.062,intervals[0][1]+1e-8)

    def test_repair_zero_and_permitted_gradient_paths(self):
        model=BenchmarkAER(current_model(),dict(neural_mean=[0.]*96,neural_std=[1.]*96)).eval()
        with torch.no_grad():
            p=model.infer(context(),context())
        x=torch.rand(4,100,96)
        for path in ('readout','input','both'):
            repair=Repair(model,p,path)
            torch.testing.assert_close(repair(x),model.predict(x,p))
            repair(x).square().mean().backward()
            self.assertTrue(all(v.grad is None for v in model.parameters()))
            self.assertEqual(repair.left.grad is not None,path in ('input','both'))
            self.assertEqual(any(v.grad is not None for v in repair.readout.parameters()),path in ('readout','both'))

    def test_external_common_grid_and_full_chain(self):
        q=common_query(3.,100.)
        for version in ('unified','native_time'):
            for method in ('aer','snn','lfads'):
                c,_=representation(version,method)
                assert_disjoint(c.neural_support(q),np.asarray([[3.,63.]]))
                self.assertTrue(np.allclose((q-3)*1000/c.stride_ms,np.rint((q-3)*1000/c.stride_ms)))
                if version=='unified':
                    self.assertAlmostEqual(c.raw_history_s,.4)

    def test_author_snn_endpoint_shape_and_neural_only_mpa_gradient(self):
        from src.body.data.reaching_aer_benchmark.contracts import NeuralContext
        c=NeuralContext(tuple(torch.rand(199,96) for _ in range(3)),
            np.asarray([[0,4],[4,8],[8,12]],float),tuple(i*4+np.arange(1,200)*.02 for i in range(3)),12.,'test')
        base=make_snn(20).eval()
        before={k:v.clone() for k,v in base.state_dict().items()}
        adapted,record=adapt(base,c,c,history_bins=20,updates=2,batch_size=16)
        self.assertEqual(adapted(torch.rand(3,96,20))[:,:,-1].shape,(3,2))
        self.assertFalse(record['labels_used'])
        self.assertTrue(all(torch.equal(before[k],v) for k,v in base.state_dict().items()))
        self.assertFalse(any(p.requires_grad for p in adapted.parameters()))


if __name__=='__main__':
    unittest.main()
