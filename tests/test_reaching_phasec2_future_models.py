import unittest
import torch
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.models.reaching_context_adaptation import FunctionBasis
from src.body.models.reaching_phasec2_future import (
    LatentDirectFutureSource, AffineHeadBasis, NeuralFutureController,
)


class FutureModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(917)
        self.initial = LatentVelocityModel(96, dynamics=None)
        self.source = LatentDirectFutureSource(self.initial)

    def test_causal_source_capacity_and_initial_encoder_pairing(self):
        self.assertEqual(sum(p.numel() for p in self.source.parameters()), 35506)
        self.assertIsNone(self.source.dynamics)
        for name, value in self.initial.encoder.state_dict().items():
            torch.testing.assert_close(value, self.source.encoder.state_dict()[name], rtol=0, atol=0)
        raw = torch.randn(3, 196, 96)
        changed = raw.clone(); changed[:, 100:] = 100*torch.randn_like(changed[:, 100:])
        first = self.source(raw, current_index=99)
        second = self.source(changed, current_index=99)
        for key in first:
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
        self.assertEqual(first['future_velocity'].shape, (3, 96, 2))

    def test_effective_head_updates_preserve_current_and_have_gradients(self):
        state = torch.randn(7, 16)
        correction = (.01*torch.randn(17, 16)).requires_grad_()
        horizons = [0, 16, 32, 64, 96]
        baseline = self.source.future(state, horizons)
        actual = self.source.future(state, horizons, correction)
        torch.testing.assert_close(actual[:, 0], baseline[:, 0], rtol=0, atol=0)
        weight, bias = self.source.heads(horizons[1:])
        for i in range(4):
            expected = torch.nn.functional.linear(state, weight[i]@(torch.eye(16)+correction[:-1].T),
                                                  bias[i]+weight[i]@correction[-1])
            torch.testing.assert_close(actual[:, i+1], expected)
        torch.testing.assert_close(actual[:, 1:]-baseline[:, 1:],
            self.source.velocity_correction(state, horizons[1:], correction), atol=3e-7, rtol=3e-5)
        gradient, = torch.autograd.grad(actual[:, 1:].square().mean(), correction)
        self.assertGreater(float(gradient.norm()), 0)

    def test_velocity_function_SVD_recovers_exact_head_combinations(self):
        state = torch.randn(80, 16)
        directions = torch.randn(2, 17, 16)*.02
        codes = torch.randn(10, 2)
        oracle = torch.einsum('nk,kij->nij', codes, directions)+torch.randn(17, 16)*.01
        basis, recovered, info = AffineHeadBasis.fit(self.source, state, oracle, [16, 32, 64], 2)
        self.assertEqual(basis.rank, 2)
        self.assertLess(info['callable_distillation_rmse'], 1e-7)
        self.assertGreater(info['function_variance_retained'], .99999)
        for i in range(10):
            torch.testing.assert_close(basis.velocity(self.source, state, [16, 32, 64], recovered[i]),
                self.source.velocity_correction(state, [16, 32, 64], oracle[i]), atol=3e-7, rtol=3e-5)

    def test_common_controller_needs_only_neural_features(self):
        case = dict(cx=torch.randn(64), chunks=[torch.randn(150, 16)])
        reference = [torch.randn(180, 16)]
        f_basis = FunctionBasis(torch.zeros(17, 16), torch.randn(4, 17, 16))
        head_basis = AffineHeadBasis(torch.zeros(17, 16), torch.randn(4, 17, 16))
        torch.manual_seed(919)
        flow = NeuralFutureController(f_basis)
        torch.manual_seed(919)
        direct = NeuralFutureController(head_basis)
        for name, value in flow.state_dict().items():
            if not name.startswith('basis.'):
                torch.testing.assert_close(value, direct.state_dict()[name], rtol=0, atol=0)
        gate, coefficients = direct.infer(case, reference)
        self.assertEqual(float(gate), 1)
        self.assertEqual(coefficients.shape, (4,))
        self.assertFalse(hasattr(direct, 'diagnostic_scale'))


if __name__ == '__main__':
    unittest.main()
