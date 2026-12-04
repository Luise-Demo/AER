"""Scientific contracts for new-E function construction and horizon isolation."""
import copy
import unittest
from unittest.mock import patch
import torch
from torch import nn

from src.body.models.reaching_context_adaptation import FunctionBasis, predict_flow
from src.body.models.reaching_phasec1_flow import (
    ContextFlowAdapter, track_horizons, behavior_loss, oracle_loss,
    neural_flow_features, normalized_function_loss,
)
from src.body.trainers.reaching_phasec1_basis import select_rank
from src.body.trainers.reaching_phasec_basis import fit_coefficients


class FlowContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(114)
        torch.set_num_threads(2)

    def test_actual_config_loader_and_experiment_initialization(self):
        from src.body.data.odoherty_reaching import load_config
        from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment
        config, path = load_config('configs/reaching/phaseC1_part_c.yaml')
        self.assertTrue(path.is_file())
        self.assertEqual(config['phaseC1_partC']['tracks'], ['main', 'cross'])
        exp = EncoderExperiment(config, 'fold1', torch.device('cpu'))
        self.assertEqual(len(exp.access.sessions('train')), 9)
        self.assertEqual(exp.reference.chunks[0].shape[-1], 96)

    def test_callable_reconstructs_affine_oracles_on_new_states(self):
        bank = torch.randn(80, 16)
        left = torch.randn(2, 17, 16)*.002
        mean = torch.randn(17, 16)*.001
        coefficients = torch.randn(9, 2)
        weights = mean[None]+torch.einsum('nk,kij->nij', coefficients, left)
        corrections = torch.einsum('ni,kij->knj', torch.cat((bank, torch.ones(80, 1)), 1), weights)
        basis, _, info = FunctionBasis.fit(bank, corrections, 2)
        base = nn.Identity()
        query = torch.randn(19, 16)
        for w in weights:
            flow = lambda z: z + z @ w[:-1] + w[-1]
            a = fit_coefficients(basis, flow, base, bank)
            torch.testing.assert_close(basis(query, a), flow(query)-query, rtol=2e-4, atol=1e-6)
        self.assertGreater(info['function_variance_retained'], .99999)

    def test_no_gate_has_exact_K_outputs_and_all_receive_gradients(self):
        basis = FunctionBasis(torch.randn(17, 16)*.001, torch.randn(4, 17, 16)*.001)
        chunks = [torch.randn(100, 16), torch.randn(130, 16)]
        for track in ('main', 'cross'):
            case = dict(chunks=chunks, cx=torch.randn(64), diagnostic_delta=torch.randn(4*len(track_horizons(track))))
            for kind in ('context', 'gate', 'shared'):
                model = ContextFlowAdapter(copy.deepcopy(basis), track, kind)
                gate, a = model.infer(case, chunks[::-1])
                self.assertEqual(len(a), 4)
                if kind != 'gate':
                    self.assertEqual(float(gate), 1.)
                if kind != 'shared':
                    self.assertEqual(model.head[-1].out_features, 4+int(kind == 'gate'))
                bank = torch.randn(22, 16)
                target = torch.randn_like(bank)*.001
                normalized_function_loss(model.basis, gate, a, bank, target, torch.tensor(.001)).backward()
                gradient = model.coefficients.grad if kind == 'shared' else model.head[-1].bias.grad
                self.assertTrue(torch.all(gradient.abs()>1e-9))
                self.assertEqual(list(model.basis.parameters()), [])

    def test_cross_objective_rejects_heldout_horizon_arrays(self):
        pred = torch.randn(12, 2, 2, requires_grad=True)
        truth = torch.randn_like(pred)
        behavior_loss(pred, truth, 'cross').backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        with self.assertRaises(ValueError):
            behavior_loss(torch.randn(12, 3, 2), torch.randn(12, 3, 2), 'cross')

    def test_cross_diagnostics_rollout_only_permitted_horizons(self):
        with patch('src.body.models.reaching_phasec1_flow.predict_flow', wraps=predict_flow) as function:
            result = neural_flow_features([torch.randn(200, 16)], nn.Identity(), nn.Linear(16, 2), 'cross')
        self.assertEqual(result.shape, (8,))
        self.assertEqual([call.args[2] for call in function.call_args_list], [[16], [32]])
        torch.testing.assert_close(result, torch.zeros(8))

    def test_F_has_no_current_path_and_frozen_decoder_gets_no_gradients(self):
        base = nn.Linear(16, 16)
        with torch.no_grad():
            base.weight.copy_(torch.eye(16)); base.bias.zero_()
        decoder = nn.Linear(16, 2).requires_grad_(False)
        z = torch.randn(14, 16)
        batch = dict(z=z, teacher=torch.randn(14, 2, 16), y=torch.randn(14, 2, 2))
        oracle_loss(base, decoder, batch, 'cross').backward()
        self.assertIsNotNone(base.weight.grad)
        self.assertTrue(all(p.grad is None for p in decoder.parameters()))
        torch.testing.assert_close(predict_flow(base, z, [0])[:, 0], z, rtol=0, atol=0)

    def test_K_selection_is_session_balanced_seed0_and_horizon_limited(self):
        rows = []
        for k, value in [(2, .4), (4, .403), (8, .402)]:
            for fold in ('fold1', 'fold2', 'fold3'):
                for h in (64, 128):
                    rows.append(dict(track='cross', seed=0, K=k, fold_id=fold,
                                     session_id=fold+'s', horizon_ms=h, reconstructed_r2=value))
                rows.append(dict(track='cross', seed=0, K=k, fold_id=fold,
                                 session_id=fold+'s', horizon_ms=256, reconstructed_r2=10*k))
                rows.append(dict(track='cross', seed=1, K=k, fold_id=fold,
                                 session_id=fold+'s', horizon_ms=64, reconstructed_r2=10*k))
        k, scores = select_rank(rows, 'cross', .005)
        self.assertEqual(k, 2)
        self.assertAlmostEqual(scores[4], .403)
        with self.assertRaises(ValueError):
            select_rank(rows[1:], 'cross', .005)


if __name__ == '__main__':
    unittest.main()
