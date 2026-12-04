from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import torch

from src.body.data.reaching_phasec import NeuralContext, write_json
from src.body.evaluation.reaching_phasec2_capture_mechanism import capture_mechanism
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.models.reaching_phasec2_aer import AmortizedEncoderAdapter


class CaptureTests(unittest.TestCase):
    def test_saved_codes_are_replayed_without_neural_forward(self):
        torch.manual_seed(907)
        model = AmortizedEncoderAdapter(LatentVelocityModel(96, dynamics=None),
            dict(neural_mean=[0.]*96, neural_std=[1.]*96), 'AER1', 2, 6)
        model.infer = lambda *_: self.fail('Diagnostics must replay the saved inference')
        context = NeuralContext((torch.randn(300, 96)+.2,), np.array([[0, 300]]), 30.)
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            arm = dict(id='m3_AER1_r2_d6_o1', location='AER1', base='m3')
            row = dict(fold_id='fold1', session_id='synthetic', seed=0, method=arm['id'],
                context_seconds=30, context_style='first', repeat=0, location='AER1', rank=2, dof=6)
            marker = output / 'evaluations_current' / arm['id'] / 'seed0/synthetic_30_first_0.json'
            write_json(marker, dict(inference=dict(coefficients=[.1, -.2, .3, .4, -.5], alpha_o=.4)))
            exp = SimpleNamespace(output=output, device=torch.device('cpu'), fold='fold1',
                spec=dict(evaluation_sample_step=1), data=lambda *_: None,
                episode=lambda *_: (context, np.arange(3)))
            first = capture_mechanism(exp, model, arm, 0, [row])
            second = capture_mechanism(exp, model, arm, 0, [row])
            self.assertEqual(first, second)
            self.assertEqual(len(first[0]), 1)
            self.assertEqual({r['coefficient_group'] for r in first[1]},
                {'channel', 'channel_gain', 'channel_mixing', 'channel_bias', 'O_gate'})
            self.assertGreater(first[0][0]['extra_channel_delta_norm'], 0)
            self.assertGreater(first[0][0]['effective_O_composed_delta_norm'], 0)
            write_json(marker, dict(inference=dict(coefficients=[0.]*5, alpha_o=.4)))
            with self.assertRaises(AssertionError):
                capture_mechanism(exp, model, arm, 0, [row])


if __name__ == '__main__':
    unittest.main()
