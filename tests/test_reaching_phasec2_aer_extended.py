from dataclasses import replace
import unittest
import numpy as np
import torch
from torch.func import functional_call

from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.models.reaching_phasec2_aer_extended import build_extended_aer


def arm(location: str, budget: int = 6, mode: str = 'layer') -> dict:
    return dict(location=location, rank=8, dof=32209 if location == 'FullHyper' else budget,
                code_mode=mode, channel_kind='mixing' if location == 'AER6' else 'none')


class ExtendedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(826)
        self.stats = dict(neural_mean=[0.]*96, neural_std=[1.]*96)
        self.context = NeuralContext((torch.randn(240, 96),), np.array([[0, 240]]), .96)
        self.raw = torch.randn(3, 101, 96)

    def model(self, specification):
        return build_extended_aer(LatentVelocityModel(96, dynamics=None), self.stats,
                                  specification, 32, 32, 128)

    def test_all_registered_budgets_are_independent_and_causal(self):
        for location, mode in [('AER5', 'layer'), ('AER6', 'layer'), ('AER6', 'shared')]:
            for budget in (6, 12, 24):
                model = self.model(arm(location, budget, mode))
                p = model.infer(self.context, self.context)
                audit = model.modulation_audit()
                self.assertEqual(audit['independent_E_direction_count'], budget-1)
                self.assertEqual(audit['learned_output_count'], budget)
                self.assertEqual(sum(audit['operator_code_counts'].values()), (budget-1)*(3 if mode == 'shared' else 1))
                expected = model.base.encoder(model.calibration(self.raw, p.mean, p.std, p.alpha_o))
                torch.testing.assert_close(model.encode(self.raw, p), expected)
                torch.testing.assert_close(model.encode(self.raw[:, :100], p)[:, -1],
                                           model.encode(self.raw, p)[:, 99])

    def test_current_loss_updates_every_combined_operator(self):
        for location, mode in [('AER5', 'layer'), ('AER6', 'layer'), ('AER6', 'shared')]:
            model = self.model(arm(location, 6, mode))
            code = torch.linspace(-.5, .4, 5, requires_grad=True)
            p = replace(model.infer(self.context, self.context), a_e=code, operators=model.operators(code))
            output = model.base.velocity_decoder(model.encode(self.raw[:, :100], p)[:, -1])
            loss = (output-torch.randn_like(output)).square().mean()
            parameters = [code, model.projection_basis.left, model.projection_basis.right,
                          model.ih_basis.left, model.ih_basis.right]
            if location == 'AER6':
                parameters.extend([model.gain_basis, model.bias_basis, model.mix_left, model.mix_right, model.mix_map])
            for gradient in torch.autograd.grad(loss, parameters):
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.norm()), 1e-9)
            self.assertTrue(all(not p.requires_grad for p in model.base.parameters()))

    def test_fullhyper_matches_full_parameter_substitution_and_bias_penalty(self):
        model = self.model(arm('FullHyper'))
        zero = model.infer(self.context, self.context)
        torch.testing.assert_close(model.encode(self.raw, zero),
            model.base.encoder(model.calibration(self.raw, zero.mean, zero.std, zero.alpha_o)))
        code = (.002*torch.randn(32208)).requires_grad_()
        p = replace(zero, a_e=code, operators=model.operators(code))
        actual = model.encode(self.raw, p)
        parameters = {name: value+p.operators[name] for name, value in model.base.encoder.named_parameters()}
        try:
            expected = functional_call(model.base.encoder, parameters,
                                       (model.calibration(self.raw, p.mean, p.std, p.alpha_o),))
        finally:
            model.base.encoder.gru._update_flat_weights()
        torch.testing.assert_close(actual, expected)
        gradient, = torch.autograd.grad(actual[:, -1].square().mean(), (code,))
        start = 0
        for name, _, size in model.parameter_shapes:
            self.assertGreater(float(gradient[start:start+size].norm()), 1e-9, name)
            start += size
        self.assertEqual(start, 32208)
        self.assertGreater(float(model.parameter_penalty(p).detach()), float(model.parameter_penalty(zero).detach()))
        audit = model.modulation_audit()
        self.assertEqual(audit['learned_output_count'], 32209)
        self.assertEqual(audit['encoder_delta_affine_span_upper_bound'], 128)
        self.assertEqual(audit['encoder_delta_affine_span_numerical_rank'], 0)
        self.assertEqual(audit['frozen_base_parameters'], 32242)

    def test_dense_channel_map_matches_factorized_implementation(self):
        model = self.model(arm('AER6', 12, 'shared'))
        code = torch.linspace(-.4, .6, model.count)
        p = replace(model.infer(self.context, self.context), a_e=code, operators=model.operators(code))
        x = model.calibration(self.raw, p.mean, p.std, p.alpha_o)
        op = p.operators
        factorized = x*(1+op['diagonal'])+((x@model.mix_right)*op['mixing_weights'])@model.mix_left.T+op['bias']
        torch.testing.assert_close(factorized, x@op['M'].T+op['bias'], rtol=2e-5, atol=2e-6)
        effective, bias = model.effective_channel(p)
        torch.testing.assert_close(factorized, model.normalize_source(self.raw)@effective.T+bias,
                                   rtol=2e-5, atol=2e-6)


if __name__ == '__main__':
    unittest.main()
