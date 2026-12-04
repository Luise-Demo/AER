"""Ensure current behavior loss actually trains internal weight directions."""
from dataclasses import replace
import unittest
import numpy as np
import torch
from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.models.reaching_phasec2_aer import AmortizedEncoderAdapter


class OperatorGradientTests(unittest.TestCase):
    def test_projection_and_gru_bases_receive_current_loss_gradients(self):
        torch.manual_seed(173)
        stats = dict(neural_mean=[0.]*96, neural_std=[1.]*96)
        context = NeuralContext((torch.randn(220, 96),), np.array([[0, 220]]), .88)
        raw, target = torch.randn(4, 100, 96), torch.randn(4, 2)
        for location in ('AER2', 'AER3', 'AER4'):
            model = AmortizedEncoderAdapter(LatentVelocityModel(96, dynamics=None), stats, location, 4, 6)
            code = torch.linspace(-.4, .5, 5, requires_grad=True)
            inferred = model.infer(context, context)
            p = replace(inferred, a_e=code, operators=model.operators(code))
            state = model.encode(raw, p)
            unchanged = model.base.encoder(model.calibration(raw, p.mean, p.std, p.alpha_o))
            self.assertGreater(float((state-unchanged).detach().abs().max()), 1e-5)
            loss = (model.base.velocity_decoder(state[:, -1])-target).square().mean()
            gradients = torch.autograd.grad(loss, (code, model.correction.left, model.correction.right))
            for gradient in gradients:
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.norm()), 1e-8)
            self.assertTrue(all(not p.requires_grad for p in model.base.parameters()))


if __name__ == '__main__':
    unittest.main()
