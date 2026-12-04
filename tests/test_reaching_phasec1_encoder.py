"""Scientific contracts for structured encoder-location comparisons."""
import copy
from dataclasses import replace
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.models.reaching_phasec1_encoder import ContextEncoderAdapter, EncoderParameters


class EncoderContractTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.base = LatentVelocityModel(96, dynamics=nn.Linear(16, 16))
        self.stats = dict(neural_mean=np.zeros(96), neural_std=np.ones(96))
        self.raw = torch.randn(3, 101, 96)
        self.reference = NeuralContext((torch.randn(240, 96),), np.array([[0, 240]]), .96)
        self.target = NeuralContext((torch.randn(240, 96) + .4,), np.array([[0, 240]]), .96)

    def model(self, location='E2', rank=4, budget=6, use_o=True):
        return ContextEncoderAdapter(copy.deepcopy(self.base), self.stats, location, rank, budget, use_o)

    def parameters(self, model, nonzero=False):
        a = torch.linspace(-.6, .8, model.count) if nonzero else torch.zeros(model.count)
        return EncoderParameters(torch.ones(96) * .4, torch.ones(96) * 1.3,
            torch.tensor(.7 if model.use_o else 0.), torch.tensor(.4), a,
            torch.zeros(64), torch.zeros(64), torch.randn(16))

    def test_all_72_grid_arms_preserve_zero_E_identity_and_rank_contract(self):
        for location in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6'):
            for rank in (2, 4, 8):
                for budget in (6, 11):
                    for use_o in (False, True):
                        with self.subTest(location=location, rank=rank, budget=budget, use_o=use_o):
                            model = self.model(location, rank, budget, use_o)
                            p = self.parameters(model)
                            expected = model.base.encoder(model.calibration(self.raw, p.mean, p.std, p.alpha_o))
                            torch.testing.assert_close(model.encode(self.raw, p), expected, rtol=1e-6, atol=1e-7)
                            report = model.modulation_audit()
                            self.assertEqual(report['independent_E_direction_count'], model.count)
                            self.assertEqual(report['effective_modulation_dimension_upper_bound'], budget - 1)
                            weight = model.correction.matrix(torch.randn(model.matrix_count)).double()
                            self.assertLessEqual(int(torch.linalg.matrix_rank(weight, rtol=1e-5)), rank)
                            self.assertEqual(model.head[-1].out_features, budget)

    def test_every_declared_output_has_current_effect_and_source_is_frozen(self):
        for location in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6'):
            for budget in (6, 11):
                for use_o in (False, True):
                    model = self.model(location, 4, budget, use_o)
                    p = self.parameters(model, True)
                    outputs = torch.linspace(-.6, .8, budget, requires_grad=True)
                    offset = int(use_o)
                    p = replace(p, alpha_o=outputs[0].sigmoid() if use_o else outputs.new_zeros(()),
                                alpha_e=outputs[offset].sigmoid(), a_e=outputs[offset + 1:])
                    before = {k: v.clone() for k, v in model.base.state_dict().items()}
                    prediction = model.base.velocity_decoder(model.encode(self.raw[:, :100], p)[:, -1])
                    prediction.square().sum().backward()
                    self.assertTrue(torch.isfinite(outputs.grad).all())
                    self.assertTrue((outputs.grad.abs() > 1e-10).all(), (location, budget, use_o, outputs.grad))
                    self.assertTrue(all(v.grad is None for v in model.base.parameters()))
                    self.assertTrue(all(torch.equal(v, model.base.state_dict()[k]) for k, v in before.items()))

    def test_dynamic_GRU_matches_independent_gate_equations_and_revisiting_context(self):
        for location, name in [('E4', 'weight_ih_l0'), ('E5', 'weight_hh_l0')]:
            model = self.model(location)
            p = self.parameters(model, True)
            enc = model.base.encoder
            projected = enc.projection(model.calibration(self.raw, p.mean, p.std, p.alpha_o))
            weights = dict(enc.gru.named_parameters())
            weights[name] = weights[name] + p.alpha_e * model.correction.matrix(p.a_e)
            hidden, values = projected.new_zeros(len(projected), enc.gru.hidden_size), []
            for t in range(projected.shape[1]):
                ir, iz, inn = F.linear(projected[:, t], weights['weight_ih_l0'], weights['bias_ih_l0']).chunk(3, -1)
                hr, hz, hn = F.linear(hidden, weights['weight_hh_l0'], weights['bias_hh_l0']).chunk(3, -1)
                reset, update = (ir + hr).sigmoid(), (iz + hz).sigmoid()
                new = (inn + reset * hn).tanh()
                hidden = (1 - update) * new + update * hidden
                values.append(hidden)
            expected = enc.output_projection(torch.stack(values, 1))
            first = model.encode(self.raw, p)
            torch.testing.assert_close(first, expected, rtol=2e-5, atol=3e-7)
            other = model.encode(self.raw, replace(p, a_e=-3 * p.a_e))
            self.assertGreater(float((first - other).detach().abs().max()), 1e-6)
            torch.testing.assert_close(model.encode(self.raw, p), first, rtol=0, atol=0)
            self.assertTrue(all(a is b for a, b in zip(enc.gru._flat_weights, enc.gru.parameters())))

    def test_hidden_affine_is_after_recurrence_and_E2_keeps_projection_bias(self):
        for location in ('E2', 'E3'):
            model = self.model(location)
            p = self.parameters(model, True)
            enc = model.base.encoder
            x = model.calibration(self.raw, p.mean, p.std, p.alpha_o)
            if location == 'E2':
                weight = enc.projection[0].weight + p.alpha_e * model.correction.matrix(p.a_e)
                hidden, _ = enc.gru(F.silu(F.linear(x, weight, enc.projection[0].bias)))
            else:
                hidden, _ = enc.gru(enc.projection(x))
                matrix = model.correction.matrix(p.a_e[:model.matrix_count])
                hidden = hidden + p.alpha_e * (hidden @ matrix.T + model.bias_basis @ p.a_e[model.matrix_count:])
            torch.testing.assert_close(model.encode(self.raw, p), enc.output_projection(hidden), rtol=2e-5, atol=4e-7)

    def test_context_family_has_real_latent_input_and_detached_E6_center(self):
        for location in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6'):
            for use_o in (False, True):
                model = self.model(location, use_o=use_o)
                p = model.infer(self.reference, self.target)
                self.assertEqual(model.qz.projection.in_features, 16)
                self.assertEqual(model.head[0].out_features, 32)
                self.assertEqual(len(p.a_e) + 1 + int(use_o), 6)
                if not use_o:
                    self.assertEqual(float(p.alpha_o), 0.)
                if location == 'E6':
                    self.assertEqual(p.center.shape, (16,))
                    self.assertFalse(p.center.requires_grad)
                with torch.no_grad():
                    model.head[-1].weight.normal_(0, .01)
                p = model.infer(self.reference, self.target)
                prediction = model.base.velocity_decoder(model.encode(self.raw, p)[:, 99])
                prediction.square().mean().backward()
                self.assertGreater(float(model.qx.projection.weight.grad.norm()), 0.)
                self.assertGreater(float(model.qz.projection.weight.grad.norm()), 0.)
                self.assertTrue(all(v.grad is None for v in model.base.parameters()))

    def test_future_observation_cannot_change_current_state(self):
        for location in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6'):
            model = self.model(location)
            p = self.parameters(model, True)
            longer = torch.cat((self.raw, torch.randn(3, 20, 96) * 100), 1)
            torch.testing.assert_close(model.encode(longer, p)[:, 99], model.encode(self.raw[:, :100], p)[:, 99],
                                       rtol=2e-5, atol=5e-7)


class EncoderScreenContractTests(unittest.TestCase):
    def test_screen_requires_all_locations_and_exact_budgets(self):
        from src.body.trainers.reaching_phasec1_encoder import encoder_plan
        spec = dict(ranks=[2, 4, 8], budgets=[6, 11], observation_settings=[True, False])
        plan = encoder_plan(spec, ['E2', 'E1', 'E6', 'E3', 'E4', 'E5'])
        self.assertEqual(len({a['id'] for a in plan}), 72)
        self.assertTrue(all(a['objective'] == 'current' and a['base'] == 'm6' for a in plan))
        with self.assertRaises(ValueError):
            encoder_plan(spec, ['E2', 'E1', 'E6', 'E3', 'E4'])

    def test_shortlist_has_both_budgets_and_another_location_without_incomplete_arm(self):
        from src.body.trainers.run_reaching_phasec1_part_b import shortlist_scores
        plan = [dict(id='a', location='E2', dof=6, rank=4), dict(id='b', location='E2', dof=11, rank=4),
                dict(id='c', location='E6', dof=11, rank=2), dict(id='incomplete', location='E5', dof=6, rank=8)]
        rows = [dict(method=a['id'], session_id=s, context_seconds=60, context_style='first',
                     horizon_ms=0, seed=0, mean_r2=score)
                for a, score in zip(plan, [.4, .5, .3, .99]) for s in ('s1', 's2', 's3')
                if not (a['id'] == 'incomplete' and s == 's3')]
        counts = {a['id']: 100 for a in plan}
        selected, records = shortlist_scores(rows, plan, counts, {'s1', 's2', 's3'})
        self.assertEqual([a['id'] for a in selected], ['a', 'b', 'c'])
        self.assertFalse(records[-1]['eligible'])
        polluted = rows + [dict(rows[0], horizon_ms=256, mean_r2=100.)]
        with self.assertRaises(ValueError):
            shortlist_scores(polluted, plan, counts, {'s1', 's2', 's3'})

    def test_CPU_formal_E_training_and_current_evaluation_rejected(self):
        from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment
        exp = EncoderExperiment.__new__(EncoderExperiment)
        exp.device = torch.device('cpu')
        with self.assertRaises(RuntimeError):
            exp.fit(None, {}, 0)
        with self.assertRaises(RuntimeError):
            exp.evaluate_current(None, {}, 0)


if __name__ == '__main__':
    unittest.main()
