"""Protect the source-family comparison from dispatch and matching confounds."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
import torch

from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_decoders import LatentVelocityModel, ResidualMLPLatentDynamics
from src.body.models.reaching_phasec1_encoder import ContextEncoderAdapter
from src.body.trainers.reaching_phasec2_e1 import MatchedE1Experiment, e1_arm
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment


class MatchedE1Tests(unittest.TestCase):
    def test_source_family_does_not_change_adapter_contract(self):
        a, b = e1_arm('m3'), e1_arm('m6')
        self.assertEqual({k: v for k, v in a.items() if k not in ('id', 'base')},
                         {k: v for k, v in b.items() if k not in ('id', 'base')})
        self.assertEqual(a['dof'], 6)
        self.assertEqual(a['rank'], 8)

    def test_m3_validation_is_current_only(self):
        exp = object.__new__(MatchedE1Experiment)
        with patch.object(EncoderExperiment, 'validation', return_value=(.5, [])) as call:
            exp.validation(None, e1_arm('m3'), 0, None)
            self.assertEqual(call.call_args.args[1]['base'], 'm6')

    def test_current_dispatch_never_requests_rollout(self):
        exp = object.__new__(MatchedE1Experiment)
        with patch.object(EncoderExperiment, 'predict', return_value=None) as call:
            exp.predict(None, 'test', None, None, None, [0])
            self.assertTrue(call.call_args.kwargs['identity'])
        with self.assertRaises(ValueError):
            exp.predict(None, 'test', None, None, None, [32])

    def test_no_dynamics_encoder_has_trainable_input_correction(self):
        torch.manual_seed(12)
        base = LatentVelocityModel(96, dynamics=None)
        model = ContextEncoderAdapter(base, dict(neural_mean=[0.]*96, neural_std=[1.]*96),
                                      'E1', 8, 6)
        context = NeuralContext((torch.randn(260, 96),), np.array([[0, 260]]), 1.04)
        p = model.infer(context, context)
        raw = torch.randn(3, 100, 96)
        baseline = model.base.encoder(model.calibration(raw, p.mean, p.std, p.alpha_o))
        torch.testing.assert_close(model.encode(raw, p), baseline)
        changed = replace(p, a_e=torch.ones_like(p.a_e))
        self.assertGreater(float((model.encode(raw, changed)-baseline).detach().abs().max()), 1e-6)
        model.base.velocity_decoder(model.encode(raw, p)[:, -1]).square().mean().backward()
        self.assertIsNotNone(model.head[-1].weight.grad)
        self.assertTrue(all(v.grad is None for v in base.parameters()))

    def test_source_constructor_rng_does_not_change_context_initialization(self):
        exp = object.__new__(MatchedE1Experiment)
        exp.fold, exp.device = 'fold1', torch.device('cpu')
        exp.audit = dict(normalization=dict(neural_mean=[0.]*96, neural_std=[1.]*96))
        exp.encoder_spec = dict(context_width=32, context_head_width=32)
        def base(seed, kind):
            if kind == 'm6':
                torch.randn(1234)
            return LatentVelocityModel(96, dynamics=None)
        exp.base = base
        a, b = exp.model(e1_arm('m3'), 0), exp.model(e1_arm('m6'), 0)
        for name, value in a.state_dict().items():
            if not name.startswith('base.'):
                torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
