import copy
from types import SimpleNamespace
import unittest
import torch

from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.models.reaching_context_adaptation import FunctionBasis, freeze, predict_flow
from src.body.models.reaching_phasec2_future import LatentDirectFutureSource, NeuralFutureController
from src.body.models.reaching_phasec1_flow import behavior_loss
from src.body.trainers.reaching_phasec2_future_basis import FutureBasisExperiment


class FutureTrainingContractTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(926)
        torch.set_num_threads(1)
        base = LatentVelocityModel(96, dynamics=torch.nn.Sequential(
            torch.nn.Linear(16, 16), torch.nn.Tanh()))
        freeze(base)
        self.exp = object.__new__(FutureBasisExperiment)
        self.exp.device = torch.device('cpu')
        self.exp.branch, self.exp.track, self.exp.horizons = 'm6', 'main', [16, 32, 64]
        self.exp.encoder = SimpleNamespace(base=base)
        self.z = torch.randn(11, 16)

    def test_assembled_flow_matches_callable_and_preserves_h0(self):
        basis = FunctionBasis(torch.randn(17, 16)*.002, torch.randn(4, 17, 16)*.002)
        code = torch.randn(4, requires_grad=True)
        gate = torch.tensor(.7, requires_grad=True)
        horizons = [0, 16, 32, 48, 64, 96]
        actual = self.exp.basis_prediction(basis, self.z, code, horizons, gate)
        old_flow = lambda z: self.exp.encoder.base.dynamics(z)+gate*basis(z, code)
        expected = self.exp.encoder.base.velocity_decoder(predict_flow(old_flow, self.z, horizons))
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(actual[:, 0], self.exp.encoder.base.velocity_decoder(self.z), rtol=0, atol=0)
        gradient = torch.autograd.grad(actual[:, 1:].square().mean(), (code, gate))
        self.assertTrue(all(torch.isfinite(g).all() and g.norm() > 0 for g in gradient))
        self.assertTrue(all(p.grad is None for p in self.exp.encoder.base.parameters()))

    def test_both_oracles_train_on_behavior_without_teacher_arrays(self):
        for branch in ('m6', 'ldf'):
            exp = copy.copy(self.exp)
            exp.branch = branch
            if branch == 'ldf':
                exp.encoder = SimpleNamespace(base=freeze(LatentDirectFutureSource(self.exp.encoder.base)))
            oracle = exp.new_oracle()
            target = torch.randn(len(self.z), 3, 2)
            loss = behavior_loss(exp.oracle_prediction(oracle, self.z), target, 'main')
            loss.backward()
            gradients = [p.grad for p in oracle.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(float(g.norm()) for g in gradients), 0)
            self.assertTrue(all(p.grad is None for p in exp.encoder.base.parameters()))

    def test_nonzero_controller_ignores_future_labels_and_queries(self):
        basis = FunctionBasis(torch.zeros(17, 16), torch.randn(4, 17, 16))
        model = NeuralFutureController(basis).eval()
        torch.nn.init.normal_(model.head[-1].weight, std=.1)
        case = dict(cx=torch.randn(64), chunks=[torch.randn(170, 16)],
                    y=torch.randn(10, 6, 2), z=torch.randn(10, 16))
        reference = [torch.randn(160, 16)]
        changed = dict(case, y=1000*torch.randn_like(case['y']), z=1000*torch.randn_like(case['z']))
        expected = model.infer(case, reference)[1]
        self.assertGreater(float(expected.detach().norm()), 0)
        torch.testing.assert_close(expected, model.infer(changed, reference)[1], rtol=0, atol=0)
        neural_change = dict(case, cx=case['cx']+2)
        self.assertGreater(float((expected-model.infer(neural_change, reference)[1]).detach().norm()), 0)


if __name__ == '__main__':
    unittest.main()
