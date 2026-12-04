"""E extraction hooks, causal states, and diagnostic selection contracts."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from src.body.data.reaching_phasec import NeuralContext
from src.body.evaluation.run_reaching_phasec1_diagnostics import extract
from src.body.evaluation.run_reaching_phasec1_encoder_diagnostics import representation_plan, current_modulation_jacobian
from src.body.models.reaching_phasec1_encoder import ContextEncoderAdapter
from src.body.models.reaching_decoders import LatentVelocityModel


class EncoderDiagnosticTests(unittest.TestCase):
    def test_all_locations_export_causal_state_and_earlier_hidden_with_sealed_resume(self):
        torch.manual_seed(13)
        context = NeuralContext((torch.randn(128, 96),), np.array([[0, 135]]), .54)
        raw, truth, origins = torch.randn(8, 196, 96), torch.randn(8, 97, 2), np.arange(106, 138, 4)
        data = SimpleNamespace(session='synthetic', query=lambda split, ids, device:
            (raw[np.searchsorted(origins, ids)].to(device), truth[np.searchsorted(origins, ids)].to(device)))
        exp = SimpleNamespace(device=torch.device('cpu'), spec=dict(evaluation_batch_size=4), fold='synthetic', reference=context)
        def episode(*args):
            Path(args[-1]).write_text('synthetic indices')
            return context, origins
        exp.episode = episode
        for location in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6'):
            model = ContextEncoderAdapter(LatentVelocityModel(96, 16, 16, dynamics=nn.Identity()),
                dict(neural_mean=np.zeros(96), neural_std=np.ones(96)), location, 4, 6).eval()
            with torch.no_grad():
                model.head[-1].bias[2:] = torch.linspace(-.5, .5, model.count)
            arm = dict(id=location, family='encoder')
            spec = dict(probe_horizons_ms=[0, 64, 128, 256], query_stride=4)
            with tempfile.TemporaryDirectory() as name:
                path = Path(name)
                first = extract(exp, model, arm, data, 60, 'test', path, 'test_hash', spec)
                second = extract(exp, model, arm, data, 60, 'test', path, 'test_hash', spec)
                np.testing.assert_array_equal(first['current'], second['current'])
                self.assertEqual(first['current'].shape, (8, 16))
                self.assertEqual(first['auxiliary_layer'].shape, (8, 16))
                with torch.no_grad():
                    p = model.infer(context, context)
                    expected = model.encode(raw[:, :100], p)[:, 99].numpy()
                np.testing.assert_allclose(first['current'], expected, rtol=2e-5, atol=2e-6)

    def test_actual_output_jacobian_accounts_for_gate_scale_redundancy(self):
        torch.manual_seed(31)
        model = ContextEncoderAdapter(LatentVelocityModel(96, 16, 16, dynamics=nn.Identity()),
            dict(neural_mean=np.zeros(96), neural_std=np.ones(96)), 'E4', 4, 11)
        with torch.no_grad():
            model.head[-1].bias[2:] = torch.linspace(-.5, .5, model.count)
        model.requires_grad_(False)
        context = NeuralContext((torch.randn(130, 96),), np.array([[0, 137]]), .548)
        p = model.infer(context, context)
        report = current_modulation_jacobian(model, torch.randn(16, 100, 96), p)
        self.assertLessEqual(report['observed_current_jacobian_rank'], 10)
        self.assertGreaterEqual(report['observed_current_jacobian_rank'], 8)
        self.assertTrue(all(v > 1e-8 for v in report['nominal_output_column_norms']))
        self.assertTrue(all(v.grad is None for v in model.base.parameters()))

    def test_representation_plan_preserves_seed_coverage_and_all_locations(self):
        arms = [dict(id=f'a{i}', location=f'E{i}', dof=6, rank=4) for i in range(1, 7)]
        shortlist = dict(arms=arms[:3], scores=[dict(arm=a, eligible=True, mean_current_r2=.1,
            shared_adapter_parameters=100) for a in arms])
        plan = representation_plan(shortlist)
        self.assertEqual({p['arm']['location'] for p in plan}, {f'E{i}' for i in range(1, 7)})
        self.assertEqual([len(p['seeds']) for p in plan], [3, 3, 3, 1, 1, 1])

    def test_final_E_rule_uses_three_seed_current_only_and_registered_tolerance(self):
        import pandas as pd
        from src.body.evaluation.report_reaching_phasec1_part_b import choose_final_E
        arms = [dict(id='small', location='E2', dof=6, rank=4),
                dict(id='medium', location='E2', dof=11, rank=4), dict(id='third', location='E6', dof=11, rank=2)]
        shortlist = dict(arms=arms, scores=[dict(arm=a, shared_adapter_parameters=100) for a in arms])
        rows = [dict(method=a['id'], seed=seed, session_id=sid, horizon_ms=0,
                     context_seconds=60, context_style='first', mean_r2=score)
                for a, score in zip(arms, [.397, .4, .39]) for sid in ('s1', 's2') for seed in (0, 1, 2)]
        frame = pd.DataFrame(rows)
        selected, _ = choose_final_E(frame, shortlist, {'s1', 's2'}, .005)
        self.assertEqual(selected['id'], 'small')
        selected, _ = choose_final_E(frame, shortlist, {'s1', 's2'}, .001)
        self.assertEqual(selected['id'], 'medium')
        with self.assertRaises(RuntimeError):
            choose_final_E(frame.iloc[1:], shortlist, {'s1', 's2'}, .005)
        polluted = pd.concat([frame, frame.iloc[:1].assign(horizon_ms=256, mean_r2=100)], ignore_index=True)
        with self.assertRaises(ValueError):
            choose_final_E(polluted, shortlist, {'s1', 's2'}, .005)

    def test_gap_closure_resamples_paired_numerator_and_denominator(self):
        import pandas as pd
        from src.body.evaluation.report_reaching_phasec1_part_b import gap_closure
        rows = []
        for i in range(7):
            baseline, gap = .1 + .02 * i, .15 + .01 * i
            for method, value in [('old_oe', baseline), ('selected', baseline + gap / 2), ('gru_current_full_11', baseline + gap)]:
                rows.append(dict(fold_id='fold1', session_id=f's{i}', method=method, context_seconds=60,
                                 context_style='first', horizon_ms=0, mean_r2=value))
        report = gap_closure(pd.DataFrame(rows), 'selected', samples=100, seed=1)
        self.assertAlmostEqual(report['fraction'], .5)
        self.assertAlmostEqual(report['ci_low'], .5)
        self.assertAlmostEqual(report['ci_high'], .5)


if __name__ == '__main__':
    unittest.main()
