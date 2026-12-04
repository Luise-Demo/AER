"""Tests of independent failure modes, using synthetic data only."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import (
    AccessLedger, NeuralContext, TimeContract, assert_contained, assert_disjoint,
    cache_identity, five_folds, seal, verify_seal)
from src.body.data.reaching_aer_benchmark.io import bounded_events, count_events, behavior_at
from src.body.evaluation.reaching_aer_benchmark.metrics import (
    clustered_pair, holm, metrics, noninferiority, save_predictions, validate_prediction)
from src.body.models.reaching_aer_benchmark import BenchmarkAER, BenchmarkE1, current_model


def context(chunks=None, h=100):
    chunks = (torch.rand(h+20, 96),) if chunks is None else chunks
    n = len(chunks)
    return NeuralContext(tuple(chunks), np.asarray([[i*2, i*2+1] for i in range(n)], float),
                         tuple(i*2 + np.arange(len(x))*.004 for i, x in enumerate(chunks)), float(n), 'synthetic')


class DataContracts(unittest.TestCase):
    def test_date_animal_roles_and_once_test(self):
        rows = [dict(animal=a, date=str(d), session=f'{a}_{d}_{s}', eligible=True)
                for a, n in [('indy', 34), ('loco', 10)] for d in range(n) for s in range(1+(d == 0))]
        folds = five_folds(rows)
        for row in rows:
            self.assertEqual(sum(f['session']==row['session'] and f['role']=='test' for f in folds), 1)
        for a in ('indy', 'loco'):
            for f in range(5):
                selected = [r for r in folds if r['animal']==a and r['fold']==f]
                for d in {r['date'] for r in selected}:
                    self.assertEqual(len({r['role'] for r in selected if r['date']==d}), 1)
                if a == 'loco':
                    self.assertEqual([len({r['date'] for r in selected if r['role']==role})
                                      for role in ('train', 'validation', 'test')], [6, 2, 2])

    def test_raw_support_and_common_context_query(self):
        c = TimeContract()
        self.assertAlmostEqual(c.raw_history_s, .424)
        q = c.query_endpoints(1, 100, 60)
        assert_disjoint(c.neural_support(q), np.asarray([[1, 61]]))
        assert_disjoint(c.neural_support(q), np.asarray([[1, 31]]))
        with self.assertRaises(PermissionError):
            assert_disjoint(c.neural_support(np.asarray([61.4])), np.asarray([[1, 61]]))
        with self.assertRaises(PermissionError):
            assert_contained(np.asarray([[0, 1]]), (.1, 1))

    def test_time_and_boundary_event_ownership(self):
        c = TimeContract(20, 20, 400, count_interval='left_open_right_closed')
        self.assertEqual(c.history_bins, 20)
        self.assertAlmostEqual(c.raw_history_s, .4)
        ends = np.arange(1, 51)*.02
        events = (ends.copy(),)
        np.testing.assert_array_equal(count_events(events, ends, c)[:, 0], np.ones(50))
        # Historical 28ms closed convention includes its left endpoint.
        self.assertEqual(count_events((np.asarray([0., .028]),), np.asarray([.028]), TimeContract())[0, 0], 2)
        with self.assertRaises(ValueError):
            TimeContract(20, 20, 400)

    def test_context_rejects_mislabeled_budget_and_overlap(self):
        c = context()
        with self.assertRaises(ValueError):
            NeuralContext(c.chunks, c.intervals_s, c.endpoint_times_s, 60, c.contract_sha256)
        self.assertFalse(hasattr(c, 'labels'))

    def test_access_denies_target_behavior_and_budget_overrun(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = AccessLedger(Path(d)/'access.jsonl', {'target': 'test'}, 'indy_to_loco')
            for purpose in ('context', 'train', 'score'):
                with self.assertRaises(PermissionError):
                    ledger.record('target', 'behavior', (0, 1), allowed=(0, 60), purpose=purpose)
            with self.assertRaises(PermissionError):
                ledger.record('target', 'neural', (0, 61), allowed=(0, 60), purpose='context')
            with self.assertRaises(PermissionError):
                ledger.record('unknown', 'neural', (0, 1), allowed=(0, 60), purpose='context')

    def test_interval_read_ignores_outside_events(self):
        with tempfile.TemporaryDirectory() as d:
            with h5py.File(Path(d)/'x.h5', 'w') as f:
                a = f.create_dataset('a', data=np.asarray([[-10, 0, 1, 2, 3, 100.]]))
                b = f.create_dataset('b', data=np.asarray([[-50, 0, 1, 2, 3, 200.]]))
                np.testing.assert_array_equal(bounded_events(a, 0, 3), bounded_events(b, 0, 3))
                np.testing.assert_array_equal(bounded_events(a, 0, 3), [0, 1, 2, 3])

    def test_fixed_behavior_grid_and_exact_support(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'source.mat'
            t = np.arange(1000)*.004
            with h5py.File(path, 'w') as f:
                f['t'] = t[None]
                # Position x=t^2 mm, y=3t mm; mapping from recorded cm.
                f['finger_pos'] = np.stack([t*0, -t*t/10, -3*t/10])
            ledger = AccessLedger(Path(d)/'access.jsonl', {'source': 'train'}, 'synthetic')
            query = np.asarray([1., 1.02, 1.04])
            y4, support = behavior_at(path, query, TimeContract(), ledger, allowed=(0, 3.99), purpose='fit')
            y20, _ = behavior_at(path, query, TimeContract(20, 20, count_interval='left_open_right_closed'),
                                 ledger, allowed=(0, 3.99), purpose='fit')
            np.testing.assert_allclose(y4, y20, atol=1e-12)
            np.testing.assert_allclose(y4[:, 0], 2*(query+.05), atol=1e-9)
            np.testing.assert_allclose(y4[:, 1], 3, atol=1e-9)
            with self.assertRaises(PermissionError):
                behavior_at(path, query, TimeContract(), ledger, allowed=(1.05, 1.10), purpose='fit')
            self.assertTrue(np.all(support[:, 0] < query+.05))

    def test_lock_tampering_and_cache_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p, lock = Path(d)/'artifact', Path(d)/'lock.json'
            p.write_text('first')
            seal(lock, 'protocol', [p])
            verify_seal(lock, 'protocol')
            p.write_text('changed')
            with self.assertRaises(PermissionError):
                verify_seal(lock, 'protocol')
        args = dict(interval_s=[0, 30], preprocessing='a', normalization_source='b', checkpoint='c', code='d', data='e')
        self.assertNotEqual(cache_identity(**args), cache_identity(**{**args, 'interval_s': [0, 60]}))


class ModelContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(2)
        self.stats = dict(neural_mean=[0.]*96, neural_std=[1.]*96)
        self.model = BenchmarkAER(current_model(), self.stats)
        self.c = context()
        self.x = torch.rand(3, 100, 96)

    def test_zero_modulation_recovers_base(self):
        p = self.model.infer(self.c, self.c)
        p = self.model.intervene(p, code=torch.zeros(11), gate=0)
        with torch.no_grad():
            base = self.model.base.velocity_decoder(self.model.base.encoder(self.x)[:, -1])
            torch.testing.assert_close(self.model.predict(self.x, p), base)

    def test_code_replacement_regenerates_operators(self):
        p = self.model.infer(self.c, self.c)
        q = self.model.intervene(p, code=torch.ones(11)*.2)
        self.assertFalse(torch.equal(p.operators['projection'], q.operators['projection']))
        torch.testing.assert_close(q.operators['projection'], self.model.operators(q.a_e)['projection'])
        self.assertFalse(torch.equal(self.model.predict(self.x, p), self.model.predict(self.x, q)))

    def test_freeze_and_actual_gradient(self):
        self.model.train()
        p = self.model.infer(self.c, context())
        self.model.predict(self.x, p).square().mean().backward()
        self.assertTrue(all(v.grad is None for v in self.model.base.parameters()))
        self.assertGreater(self.model.head[-1].weight.grad.abs().sum().item(), 0)
        # At zero initialized codes, basis gradients are expected zero, not missing.
        self.assertIsNotNone(self.model.projection_basis.left.grad)

    def test_future_neural_and_query_call_order_do_not_change_output(self):
        p = self.model.infer(self.c, self.c)
        with torch.no_grad():
            a = self.model.predict(self.x, p)
            self.model.predict(torch.ones_like(self.x)*100, p)
            b = self.model.predict(self.x.flip(0), p).flip(0)
            torch.testing.assert_close(a, b)
            long = torch.rand(1, 150, 96)
            first = self.model.base.encoder(long)[:, :100].clone()
            long[:, 100:] = 500
            torch.testing.assert_close(first, self.model.base.encoder(long)[:, :100])

    def test_context_chunks_reset(self):
        chunks = (torch.rand(120, 96), torch.rand(120, 96))
        a = self.model.initial_latents(context(chunks))
        b = self.model.initial_latents(context((torch.ones(120, 96)*900, chunks[1])))
        torch.testing.assert_close(a[1], b[1])

    def test_neural_only_interface_and_static_independence(self):
        with self.assertRaises(TypeError):
            self.model.infer(self.c, {'neural': self.c, 'labels': torch.zeros(10, 2)})
        static = BenchmarkAER(current_model(), self.stats, mode='static_no_context')
        p, q = static.infer(None, None), static.infer(None, context())
        torch.testing.assert_close(p.a_e, q.a_e)
        torch.testing.assert_close(p.mean, q.mean)
        self.assertEqual(float(p.alpha_o), 0)
        self.assertFalse(hasattr(static, 'qx'))

    def test_20ms_context_warmup_is_parameterized(self):
        model = BenchmarkAER(current_model(), self.stats, history_bins=20)
        c = context((torch.rand(30, 96),))
        self.assertEqual(len(model.initial_latents(c)[0]), 11)
        p = model.infer(c, c)
        self.assertEqual(model.predict(torch.rand(2, 20, 96), p).shape, (2, 2))


class ScoringContracts(unittest.TestCase):
    def test_r2_is_not_squared_correlation_and_zero_variance(self):
        y = np.arange(20).reshape(10, 2)
        m = metrics(y, y+100)
        self.assertLess(m['r2_mean'], 0)
        z = metrics(np.ones((10, 2)), np.ones((10, 2)))
        self.assertIsNone(z['r2_mean'])
        self.assertEqual(z['rmse_mm_s'], 0)

    def test_prediction_contract_and_independent_metric_recompute(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'prediction.npz'
            p = np.asarray([[1, 2], [3, 4], [5, 8.]])
            t = np.asarray([1, 2, 3.])
            contract = dict(model='hash', query='hash')
            save_predictions(path, p, t, np.column_stack((t-.424, t)), contract=contract)
            validate_prediction(path, contract)
            with np.load(path) as values:
                y = np.asarray([[2, 1], [4, 5], [5, 9.]])
                expected = 1-((y-p)**2).sum(0)/((y-y.mean(0))**2).sum(0)
                np.testing.assert_allclose(metrics(y, values['prediction'])['r2_xy'], expected)
            with self.assertRaises(PermissionError):
                validate_prediction(path, dict(model='changed', query='hash'))
            path.write_bytes(b'incomplete')
            with self.assertRaises(PermissionError):
                validate_prediction(path, contract)

    def test_cluster_weighting_multiplicity_and_ni(self):
        a = clustered_pair(np.asarray([0, 0, 3.]), np.asarray(['a', 'a', 'b']), repeats=100,
                           weighting='session_equal')
        b = clustered_pair(np.asarray([0, 0, 3.]), np.asarray(['a', 'a', 'b']), repeats=100,
                           weighting='date_equal')
        self.assertEqual(a['mean'], 1)
        self.assertEqual(b['mean'], 1.5)
        np.testing.assert_allclose(holm([.01, .04], family_size=3), [.03, .08])
        self.assertEqual(noninferiority(-.009), 'supported')
        self.assertEqual(noninferiority(-.01), 'insufficient evidence')
        self.assertEqual(noninferiority(-.02), 'insufficient evidence')


if __name__ == '__main__':
    unittest.main()
