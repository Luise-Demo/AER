"""Semantic controls for the new fold/access boundary and actual GRU paths."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.body.data.reaching_phasec import NeuralContext, write_csv
from src.body.data.reaching_phasec1 import rolling_folds, DevelopmentAccess
from src.body.models.reaching_context_adaptation import ContextGRU
from src.body.models.reaching_decoders import DirectGRUDecoder
from src.body.models.reaching_phasec1_gru import RestrictedContextGRU, knockout, objective_loss
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment


class DevelopmentBoundaryTests(unittest.TestCase):
    def rows(self):
        return ([dict(session_id='source', date='2020-01-01', role='source')] +
            [dict(session_id=f's{i}', date=f'2020-01-{i + 2:02d}', role='meta_train') for i in range(20)] +
            [dict(session_id='same_date', date='2020-01-15', role='meta_val'),
             dict(session_id='old_test', date='2020-02-01', role='meta_test')])

    def test_date_only_folds_ignore_performance_and_keep_dates_together(self):
        rows = self.rows()
        first = rolling_folds(rows)
        for i, row in enumerate(rows):
            row['performance'] = 1000 - i
        self.assertEqual(first, rolling_folds(rows))
        for fold in ('fold1', 'fold2', 'fold3'):
            local = [r for r in first if r['fold_id'] == fold]
            for date in {r['date'] for r in local}:
                self.assertEqual(len({r['role'] for r in local if r['date'] == date}), 1)
            for a, b in (('train', 'validation'), ('validation', 'fold_test')):
                self.assertLess(max(r['date'] for r in local if r['role'] == a),
                                min(r['date'] for r in local if r['role'] == b))
            self.assertGreaterEqual(sum(r['role'] == 'fold_test' for r in local), 3)
            self.assertEqual(next(r['role'] for r in local if r['session_id'] == 'old_test'),
                             'retrospective_reserved')

    def test_fold_test_and_retrospective_cannot_train_or_build_basis(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_csv(root / 'phaseC1_development_folds.csv', rolling_folds(self.rows()))
            access = DevelopmentAccess(root, 'fold1')
            for session in access.sessions('fold_test') + ['old_test']:
                for purpose in ('training', 'basis', 'checkpoint_selection'):
                    with self.assertRaises(PermissionError):
                        access.check(session, purpose)
            with self.assertRaises((FileNotFoundError, PermissionError)):
                access.check('old_test', 'retrospective_evaluation')
            access.check(access.sessions('train')[0], 'training')
            record = json.loads(access.log.read_text().splitlines()[0])
            self.assertIn('at', record)
            self.assertEqual(record['purpose'], 'training')

    def test_cpu_formal_execution_rejected(self):
        exp = DevelopmentExperiment.__new__(DevelopmentExperiment)
        exp.device = torch.device('cpu')
        with self.assertRaises(RuntimeError):
            exp.fit(None, {}, 0)
        with self.assertRaises(RuntimeError):
            exp.evaluate(None, {}, 0)


class ActualGRUPathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.stats = dict(neural_mean=np.zeros(96), neural_std=np.ones(96))
        self.base = DirectGRUDecoder(96, future_steps=96)
        self.reference = NeuralContext((torch.randn(512, 96),), np.array([[0, 512]]), 2.048)
        self.target = NeuralContext((torch.randn(512, 96) + .3,), np.array([[0, 512]]), 2.048)
        self.x = torch.randn(4, 100, 96)

    def test_full_path_exactly_matches_existing_implementation(self):
        old = ContextGRU(copy.deepcopy(self.base), self.stats, 11, hidden=38)
        new = RestrictedContextGRU(copy.deepcopy(self.base), self.stats, 11)
        with torch.no_grad():
            old.head[-1].weight.normal_(0, .02)
        new.load_state_dict(old.state_dict())
        a, b = old.infer(self.reference, self.target), new.infer(self.reference, self.target)
        torch.testing.assert_close(a.a_e, b.a_e, rtol=0, atol=0)
        torch.testing.assert_close(old(self.x, a), new(self.x, b), rtol=0, atol=0)

    def test_both_off_recovers_source_without_mutating_inferred_parameters(self):
        model = RestrictedContextGRU(self.base, self.stats, 11)
        p = model.infer(self.reference, self.target)
        p = replace(p, a_e=torch.ones_like(p.a_e), alpha_e=p.alpha_e + .5)
        off = knockout(p, 'both_off')
        torch.testing.assert_close(model(self.x, off), self.base(self.x), rtol=1e-6, atol=2e-7)
        self.assertGreater(float(p.alpha_o), 0)
        self.assertGreater(float(p.alpha_e), 0)
        torch.testing.assert_close(p.a_e, off.a_e, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            knockout(p, 'minus_recurrent')

    def test_projection_only_is_independent_of_target_moments(self):
        model = RestrictedContextGRU(self.base, self.stats, 11, path='projection_only')
        p = model.infer(self.reference, self.target)
        changed = replace(p, mean=p.mean + 100, std=p.std * 3)
        torch.testing.assert_close(model(self.x, p), model(self.x, changed), rtol=0, atol=0)
        self.assertEqual(p.a_e.numel() + 1, 11)

    def test_observation_only_has_one_active_output_and_frozen_source(self):
        model = RestrictedContextGRU(self.base, self.stats, 11, path='observation_only')
        p = model.infer(self.reference, self.target)
        model(self.x, p).square().mean().backward()
        self.assertEqual(model.nominal_dof, 1)
        self.assertEqual(model.head[-1].out_features, 1)
        self.assertEqual(p.a_e.numel(), 0)
        self.assertTrue(all(v.grad is None for v in model.base.parameters()))
        self.assertTrue(torch.isfinite(model.head[-1].weight.grad).all())
        self.assertGreater(float(model.head[-1].weight.grad.norm()), 0)

    def test_smaller_projection_supported_with_frozen_backbone(self):
        model = RestrictedContextGRU(DirectGRUDecoder(96, 48, 64), self.stats, 6)
        p = model.infer(self.reference, self.target)
        self.assertEqual(model.u.shape, (48, 4))
        output = model(self.x, p)
        self.assertEqual(output.shape, (4, 1, 2))
        output.square().mean().backward()
        self.assertTrue(all(v.grad is None for v in model.base.parameters()))

    def test_unused_horizons_have_zero_objective_gradient(self):
        prediction = torch.randn(3, 97, 2, requires_grad=True)
        truth = torch.randn_like(prediction)
        objective_loss(prediction, truth, 'cross_horizon').backward()
        nonzero = set(torch.where(prediction.grad.abs().sum((0, 2)) > 0)[0].tolist())
        self.assertEqual(nonzero, {16, 32})
        self.assertEqual(float(prediction.grad[:, [48, 64, 96]].abs().max()), 0)


if __name__ == '__main__':
    unittest.main()
