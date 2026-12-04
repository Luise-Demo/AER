"""Meaningful operator, gradient, causality and matching contracts for the AER screen."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.models.reaching_phasec2_aer import AmortizedEncoderAdapter, IndependentLowRankBasis
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment
from src.body.trainers.reaching_phasec2_aer import AERExperiment, aer_arm, base_screen_plan


class AERTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(34)
        self.stats = dict(neural_mean=[.2]*96, neural_std=[1.3]*96)
        self.context = NeuralContext((torch.randn(220, 96) * 1.7 + .4,), np.array([[0, 220]]), .88)

    def model(self, location, rank=2, budget=6):
        return AmortizedEncoderAdapter(LatentVelocityModel(96, dynamics=None), self.stats,
                                       location, 0 if location == 'AER0' else rank, budget)

    def changed(self, model):
        p = model.infer(self.context, self.context)
        a = torch.linspace(-.3, .4, model.count)
        return replace(p, a_e=a, operators=model.operators(a))

    def test_actual_code_budget_and_independent_operator_directions(self):
        for location in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'):
            for budget in (6, 12, 24):
                model = self.model(location, budget=budget)
                audit = model.modulation_audit()
                self.assertEqual(audit['learned_output_count'], budget)
                self.assertEqual(audit['independent_E_direction_count'], budget-1)
                self.assertFalse(audit['alpha_E_scale_redundancy'])
                if location in ('AER0', 'AER1'):
                    self.assertEqual(audit['aggregate_matrix_rank_upper_bound'], 96)

    def test_independent_low_rank_directions_are_not_shared_right_rank(self):
        basis = IndependentLowRankBasis(20, 17, 2, 5)
        for direction in basis.directions():
            self.assertEqual(int(torch.linalg.matrix_rank(direction, atol=1e-6)), 2)
        self.assertEqual(int(torch.linalg.matrix_rank(basis.matrix(torch.ones(5)), atol=1e-6)), 10)

    def test_effective_affine_composes_empirical_O_and_learned_channel_map(self):
        raw = torch.randn(3, 12, 96)
        for location in ('AER0', 'AER1', 'AER2'):
            model = self.model(location)
            p = self.changed(model)
            matrix, bias = model.effective_channel(p)
            direct = F.linear(model.calibration(raw, p.mean, p.std, p.alpha_o),
                              p.operators['M'], p.operators['bias'])
            torch.testing.assert_close(direct, F.linear(model.normalize_source(raw), matrix, bias),
                                       atol=2e-6, rtol=2e-5)
            identity = replace(p, mean=model.calibration.source_mean, std=model.calibration.source_std,
                a_e=torch.zeros(model.count), operators=model.operators(torch.zeros(model.count)))
            self.assertLess(float(model.parameter_penalty(identity).detach()), 1e-12)
            self.assertGreater(float(model.parameter_penalty(p).detach()), 0.)

    def test_channel_factorization_matches_declared_dense_operator(self):
        raw = torch.randn(2, 100, 96)
        for location in ('AER0', 'AER1'):
            model = self.model(location, rank=8)
            p = self.changed(model)
            x = F.linear(model.calibration(raw, p.mean, p.std, p.alpha_o), p.operators['M'], p.operators['bias'])
            torch.testing.assert_close(model.encode(raw, p), model.base.encoder(x), rtol=2e-5, atol=2e-6)
            if location == 'AER1':
                self.assertEqual(model.mix_map.shape, (8, 2))

    def test_two_optimizer_steps_preserve_source_and_gru_cache(self):
        raw = torch.randn(2, 100, 96)
        for location in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'):
            model = self.model(location)
            original = {k: v.clone() for k, v in model.base.state_dict().items()}
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                p = model.infer(self.context, self.context)
                loss = model.base.velocity_decoder(model.encode(raw, p)[:, -1]).square().mean()
                loss = loss + .001 * model.parameter_penalty(p)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertIsNotNone(model.head[-1].weight.grad)
                self.assertTrue(all(v.grad is None for v in model.base.parameters()))
                optimizer.step()
            self.assertTrue(all(torch.equal(v, model.base.state_dict()[k]) for k, v in original.items()))
            self.assertIs(model.base.encoder.gru._flat_weights[0], model.base.encoder.gru.weight_ih_l0)

    def test_current_history_causality_all_locations(self):
        raw = torch.randn(2, 101, 96)
        for location in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'):
            model = self.model(location)
            p = self.changed(model)
            torch.testing.assert_close(model.encode(raw, p)[:, 99], model.encode(raw[:, :100], p)[:, 99])

    def test_source_construction_rng_does_not_change_shared_adapter(self):
        exp = object.__new__(AERExperiment)
        exp.fold, exp.device = 'fold1', torch.device('cpu')
        exp.audit, exp.config = dict(normalization=self.stats), dict(phaseC2=dict(context_width=32, context_head_width=32))
        def base(seed, source):
            if source == 'm6':
                torch.randn(1234)
            return LatentVelocityModel(96, dynamics=None)
        exp.base = base
        for location in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'):
            rank = 0 if location == 'AER0' else 8
            a, b = (exp.model(aer_arm(source, location, rank), 0) for source in ('m3', 'm6'))
            for name, value in a.state_dict().items():
                if not name.startswith('base.'):
                    torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=0)

    def test_screen_and_dispatch_are_current_only(self):
        plan = base_screen_plan()
        self.assertEqual(len(plan), 26)
        self.assertEqual(sum(a['base'] == 'm3' for a in plan), 13)
        exp = object.__new__(AERExperiment)
        with patch.object(EncoderExperiment, 'validation', return_value=None) as call:
            exp.validation(None, aer_arm('m3', 'AER2', 2), 0, None)
            self.assertEqual(call.call_args.args[1]['base'], 'm6')
        with patch.object(EncoderExperiment, 'predict', return_value=None) as call:
            exp.predict(None, None, None, None, None, [0])
            self.assertTrue(call.call_args.kwargs['identity'])
        with self.assertRaises(ValueError):
            exp.predict(None, None, None, None, None, [32])


if __name__ == '__main__':
    unittest.main()
