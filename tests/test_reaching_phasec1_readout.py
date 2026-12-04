"""Readout diagnostic identities and supervised-fit data boundary."""
import unittest

import torch
from torch import nn

from src.body.models.reaching_phasec1_readout import ContextReadoutCorrection, fit_target_ridge, predict_target_ridge


class ReadoutDiagnosticTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(18)

    def test_zero_correction_preserves_source_and_four_coefficients_are_active(self):
        source = nn.Linear(16, 2)
        model = ContextReadoutCorrection(source)
        state = torch.randn(30, 16)
        torch.testing.assert_close(model(state, torch.zeros(4)), source(state), rtol=0, atol=0)
        a = torch.randn(4, requires_grad=True)
        model(state, a).square().sum().backward()
        self.assertTrue((a.grad.abs() > 1e-8).all())
        self.assertTrue(all(p.grad is None for p in model.decoder.parameters()))
        weight = model.correction.matrix(a[:2]).detach().double()
        self.assertEqual(int(torch.linalg.matrix_rank(weight, rtol=1e-5)), 1)

    def test_target_oracle_only_fits_train_and_has_unpenalized_intercept(self):
        state = torch.randn(1200, 16)
        matrix = torch.randn(16, 2)
        truth = state @ matrix + torch.tensor([3., -7.])
        fit = fit_target_ridge(state, truth, .01, role='target_train')
        torch.testing.assert_close(predict_target_ridge(state, fit).mean(0), truth.double().mean(0), rtol=0, atol=1e-10)
        target = torch.randn(500, 16) + .3
        error = (predict_target_ridge(target, fit) - (target @ matrix + torch.tensor([3., -7.]))).square().mean()
        self.assertLess(float(error), .01)
        for role in ('target_validation', 'target_test', 'fold_test'):
            with self.assertRaises(PermissionError):
                fit_target_ridge(state, truth, .01, role=role)

    def test_diagnostic_entry_imports_without_triggering_fitting(self):
        from src.body.evaluation.run_reaching_phasec1_decoder_diagnostics import cached_states, fit_readout
        self.assertTrue(callable(cached_states) and callable(fit_readout))


if __name__ == '__main__':
    unittest.main()
