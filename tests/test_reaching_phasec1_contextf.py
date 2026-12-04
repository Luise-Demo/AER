"""Cross-horizon information boundaries and matched context contracts."""
from __future__ import annotations
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn

from src.body.models.reaching_context_adaptation import FunctionBasis
from src.body.models.reaching_phasec1_flow import ContextFlowAdapter, normalized_function_loss
from src.body.trainers.reaching_phasec1_contextf import (
    FlowAdaptationExperiment, training_schedule, training_context_seed,
)


class LabelGuard:
    def __init__(self, count: int):
        self.count, self.seen = count, []

    def __getitem__(self, index):
        horizons = index[1]
        if horizons != [16, 32]:
            raise AssertionError(f'Cross adaptation touched other horizons: {horizons}')
        self.seen.append(horizons)
        return torch.zeros(self.count, 2, 2)


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(96, 16)
        self.base = nn.Module()
        self.base.dynamics = nn.Identity()
        self.base.velocity_decoder = nn.Linear(16, 2)
        self.requires_grad_(False)

    def infer(self, reference, context):
        return SimpleNamespace(cx=torch.zeros(64), alpha_o=torch.tensor(.5),
                               alpha_e=torch.tensor(.1), a_e=torch.zeros(4))

    def context_latents(self, context, parameters):
        return [self.projection(context.chunks[0])]

    def encode(self, raw, parameters):
        return self.projection(raw)


class ContextFlowContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(103)
        torch.set_num_threads(2)

    def test_inference_cannot_observe_behavior_query_labels(self):
        basis = FunctionBasis(torch.zeros(17, 16), torch.randn(4, 17, 16)*.001)
        model = ContextFlowAdapter(basis, 'cross')
        with torch.no_grad():
            model.head[-1].weight.normal_(0, .1)
        ref = [torch.randn(200, 16)]
        case = dict(chunks=[torch.randn(300, 16)], cx=torch.randn(64), diagnostic_delta=torch.randn(8),
                    y=torch.randn(200, 2, 2))
        gate, coefficients = model.infer(case, ref)
        case['y'] = torch.full_like(case['y'], float('nan'))
        gate2, coefficients2 = model.infer(case, ref)
        torch.testing.assert_close(gate, gate2, rtol=0, atol=0)
        torch.testing.assert_close(coefficients, coefficients2, rtol=0, atol=0)

    def test_function_supervision_invariant_to_orthogonal_basis_coordinates(self):
        bank, target = torch.randn(21, 16), torch.randn(21, 16)
        weights, mean, a = torch.randn(4, 17, 16), torch.randn(17, 16), torch.randn(4)
        q, _ = torch.linalg.qr(torch.randn(4, 4))
        first = FunctionBasis(mean, weights)
        second = FunctionBasis(mean, torch.einsum('jk,kab->jab', q, weights))
        one = normalized_function_loss(first, torch.tensor(.7), a, bank, target, torch.tensor(.5))
        two = normalized_function_loss(second, torch.tensor(.7), q@a, bank, target, torch.tensor(.5))
        torch.testing.assert_close(one, two)

    def test_revisited_context_and_model_schedules_are_identical(self):
        for epoch in range(6):
            for sid in ('one', 'two'):
                for repeat in range(2):
                    a = training_schedule('fold1', 0, epoch, sid, repeat)
                    b = training_schedule('fold1', 0, epoch, sid, repeat)
                    self.assertEqual(a, b)
                    self.assertIn(a[0], (30, 60)); self.assertIn(a[1], (0, 1, 2))
                    self.assertEqual(training_context_seed('fold1', sid, *a), training_context_seed('fold1', sid, *b))

    def test_case_cache_reads_only_cross_labels_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = FlowAdaptationExperiment.__new__(FlowAdaptationExperiment)
            exp.output, exp.device = Path(tmp), torch.device('cpu')
            exp.adaptation_contract, exp.horizons, exp.track = {'test': True}, [16, 32], 'cross'
            exp.flow_spec = {'diagnostic_stride': 16}
            exp.spec = dict(training_sample_step=4, validation_sample_step=8, evaluation_sample_step=1,
                            query_batch_size=8, evaluation_batch_size=8)
            exp.reference, exp.reference_diagnostics = None, torch.zeros(8)
            exp.encoder = FakeEncoder()
            exp.access = SimpleNamespace(check=lambda sid, purpose: None)
            context = SimpleNamespace(chunks=[torch.randn(300, 96)], intervals=np.array([[0, 100]]))
            labels = LabelGuard(8)
            exp.data = lambda sid, purpose: SimpleNamespace(query=lambda split, origins, device:
                                                           (torch.randn(8, 196, 96), labels))
            exp.episode = lambda *args: (context, np.arange(8)+500)
            with patch('torch.cuda.synchronize'):
                case = exp.case('train1', 'training', 'train', 30, 12, 'random', 'train1')
                cached = exp.case('train1', 'training', 'train', 30, 12, 'random', 'train1')
                self.assertEqual(labels.seen, [[16, 32]])
                torch.testing.assert_close(case['z'], cached['z'], rtol=0, atol=0)
                self.assertEqual(case['y'].shape, (8, 2, 2))
                self.assertFalse(case['z'].requires_grad)
                path = Path(tmp) / 'adaptation_cases/train1.pt'
                with path.open('ab') as handle:
                    handle.write(b'changed')
                with self.assertRaises(RuntimeError):
                    exp.case('train1', 'training', 'train', 30, 12, 'random', 'train1')


if __name__ == '__main__':
    unittest.main()
