from __future__ import annotations
from pathlib import Path
import dataclasses
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from src.body.data.reaching_phasec import (
    NeuralContext, context_intervals, make_context, query_origins, assert_disjoint,
    SessionAccess, resolve_secondary,
)
from src.body.models.reaching_context_adaptation import (
    ContextOE, ContextF, ContextGRU, FunctionBasis, predict_flow, flow_diagnostics,
    ObservationCalibration, match_gru_budget, trainable_count,
)
from src.body.models.reaching_decoders import LatentVelocityModel, ResidualMLPLatentDynamics, DirectGRUDecoder


def setup():
    torch.manual_seed(12)
    base = LatentVelocityModel(96, latent_dim=16, dynamics=ResidualMLPLatentDynamics(16))
    stats = dict(neural_mean=np.zeros(96), neural_std=np.ones(96))
    raw = np.random.default_rng(1).poisson(.8, (20000, 96)).astype(np.float32)
    context = make_context(raw, context_intervals(len(raw), 5, 1, 'random'), 5)
    reference = make_context(raw, context_intervals(len(raw), 5, 2, 'random'), 5)
    return base, stats, context, reference


def test_exact_context_budgets_and_raw_support_isolation():
    for seconds in (5, 15, 30, 60, 120):
        for style in ('first', 'random'):
            intervals = context_intervals(60000, seconds, 12, style)
            assert (intervals[:, 1] - intervals[:, 0]).sum() == seconds * 250
            assert np.all(intervals[1:, 0] >= intervals[:-1, 1])
            origins = query_origins(60000, intervals)
            assert_disjoint(origins, intervals)
            for start, stop in intervals:
                assert not np.any((origins - 106 < stop) & (origins + 111 >= start))
    with unittest.TestCase().assertRaises(AssertionError):
        assert_disjoint(np.array([150]), np.array([[100, 200]]))


def test_context_type_has_no_behavior_or_session_id_features():
    assert {f.name for f in dataclasses.fields(NeuralContext)} == {'chunks', 'intervals', 'duration_seconds'}


def test_resumed_episode_preserves_verified_indices_and_rejects_changes():
    from src.body.data.reaching_phasec import save_episode, digest
    _, _, context, _ = setup()
    origins = query_origins(20000, context.intervals, step=16)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'episode.npz'
        save_episode(path, context, origins, 'train', 'synthetic_session')
        original_hash, original_mtime = digest(path), path.stat().st_mtime_ns
        save_episode(path, context, origins, 'train', 'synthetic_session')
        assert digest(path) == original_hash and path.stat().st_mtime_ns == original_mtime
        assert not path.with_suffix('.npz.tmp').exists()
        for modified_context, modified_origins, split, session in (
            (context, origins[1:], 'train', 'synthetic_session'),
            (context, origins, 'validation', 'synthetic_session'),
            (context, origins, 'train', 'different_session'),
            (dataclasses.replace(context, duration_seconds=15.), origins, 'train', 'synthetic_session'),
        ):
            with unittest.TestCase().assertRaises(ValueError):
                save_episode(path, modified_context, modified_origins, split, session)
        assert digest(path) == original_hash


def test_oe_frozen_base_receives_no_grad_and_query_is_causal():
    base, stats, context, reference = setup()
    model = ContextOE(base, stats)
    p = model.infer(reference, context)
    x = torch.randn(3, 196, 96)
    z = model.encode(x, p)
    changed = x.clone()
    changed[:, 100:] += 50
    torch.testing.assert_close(z[:, 99], model.encode(changed, p)[:, 99])
    loss = model.base.velocity_decoder(z[:, 99]).square().mean()
    loss.backward()
    assert all(q.grad is None for q in base.parameters())
    assert model.head[-1].weight.grad.abs().sum() > 0
    assert model.qx.projection.weight.requires_grad


def test_gate_zero_and_target_stat_endpoints_are_exact():
    cal = ObservationCalibration(np.arange(3), np.ones(3) * 2)
    x = torch.randn(2, 3)
    tm, ts = torch.ones(3) * 10, torch.ones(3) * 3
    torch.testing.assert_close(cal(x, tm, ts, 0.), (x - cal.source_mean) / cal.source_std)
    torch.testing.assert_close(cal(x, tm, ts, 1.), (x - tm) / ts)


def test_function_basis_recovers_known_affine_function_family_off_bank():
    torch.manual_seed(17)
    states = torch.randn(400, 16)
    functions = torch.randn(3, 17, 16) * .001
    coef = torch.randn(12, 2)
    coeff = torch.cat((torch.ones(12, 1), coef), 1)
    design = torch.cat((states, torch.ones(len(states), 1)), 1)
    correction = torch.einsum('si,kij,nk->nsj', design, functions, coeff)
    basis, a, info = FunctionBasis.fit(states, correction, 2)
    other = torch.randn(20, 16)
    true = torch.einsum('si,kij,nk->nsj', torch.cat((other, torch.ones(20, 1)), 1), functions, coeff)
    predicted = torch.stack([basis(other, c) for c in a])
    torch.testing.assert_close(predicted, true, atol=1e-7, rtol=1e-4)
    assert info['function_variance_retained'] > .999


def test_neural_flow_diagnostics_identity_null():
    _, _, context, _ = setup()
    chunks = [torch.randn(len(c), 16) for c in context.chunks]
    diagnostics = flow_diagnostics(chunks, torch.nn.Identity(), torch.nn.Linear(16, 2))
    assert torch.isfinite(diagnostics).all()
    torch.testing.assert_close(diagnostics[[0, 6, 12]], torch.zeros(3))
    torch.testing.assert_close(diagnostics[[1, 7, 13]], torch.zeros(3))


def test_context_f_and_gru_gradient_steps_preserve_frozen_base():
    base, stats, context, reference = setup()
    oe = ContextOE(base, stats)
    p = oe.infer(reference, context)
    basis = FunctionBasis(torch.randn(17, 16) * .001, torch.randn(4, 17, 16) * .001)
    cf = ContextF(basis)
    gate, a = cf.infer(p.cx.detach(), p.cz.detach(), torch.randn(18), torch.randn(18))
    z = torch.randn(3, 16)
    pred = predict_flow(cf.flow(base.dynamics, gate, a), z, [16, 32, 64])
    loss = pred.square().mean()
    loss.backward()
    assert cf.head[-1].weight.grad.abs().sum() > 0
    assert all(v.grad is None for v in base.parameters())
    assert all(not b.requires_grad for b in basis.buffers())
    gru = ContextGRU(DirectGRUDecoder(96, future_steps=96), stats, 11)
    gp = gru.infer(reference, context)
    prediction = gru(torch.randn(3, 100, 96), gp)
    assert prediction.shape == (3, 97, 2)
    prediction.square().mean().backward()
    assert gru.head[-1].weight.grad.abs().sum() > 0
    assert all(v.grad is None for v in gru.base.parameters())


def test_seeded_initialization_and_context_query_schedule_are_reproducible():
    first = context_intervals(40000, 30, 617, 'random')
    second = context_intervals(40000, 30, 617, 'random')
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, context_intervals(40000, 30, 618, 'random'))


def test_global_f_control_is_context_independent_and_only_trains_shared_coefficients():
    from src.body.models.reaching_context_adaptation import ConstantContextF
    from src.body.trainers.reaching_phasec import Experiment
    base, stats, context, reference = setup()
    oe = ContextOE(base, stats)
    cf = ConstantContextF(FunctionBasis(torch.randn(17, 16)*.001, torch.randn(4,17,16)*.001))
    exp = Experiment.__new__(Experiment)
    gate, a, _ = exp.infer_f(oe, cf, context)
    other_gate, other_a, _ = exp.infer_f(oe, cf, reference)
    torch.testing.assert_close(gate, other_gate, rtol=0, atol=0)
    torch.testing.assert_close(a, other_a, rtol=0, atol=0)
    assert trainable_count(cf) == 5
    z = torch.randn(3,16)
    predicted = predict_flow(cf.flow(base.dynamics, gate, a), z, [0,16])
    torch.testing.assert_close(predicted[:,0], z, rtol=0, atol=0)
    predicted[:,1].square().mean().backward()
    assert cf.coefficients.grad[1:].abs().sum() > 0
    assert all(p.grad is None for p in base.parameters())
    assert all(not value.requires_grad for value in cf.basis.buffers())


def test_gru_parameter_budget_and_dof_match():
    base, stats, _, _ = setup()
    oe = ContextOE(base, stats)
    cf = ContextF(FunctionBasis(torch.zeros(17, 16), torch.zeros(4, 17, 16)))
    gru, info = match_gru_budget(DirectGRUDecoder(96), stats, 11,
                                  trainable_count(oe) + trainable_count(cf))
    assert abs(info['parameter_ratio'] - 1) <= .05
    assert gru.rank + 2 == 11


def test_session_access_denies_heldout_for_training_basis_and_unlocked_eval():
    temporary = tempfile.TemporaryDirectory()
    tmp_path = Path(temporary.name)
    (tmp_path / 'phaseC_session_split.csv').write_text('session_id,role\na,source\nb,meta_train\nc,meta_val\nd,meta_test\n')
    access = SessionAccess(tmp_path)
    for purpose in ('training', 'basis', 'selection', 'development_baseline', 'final_evaluation'):
        with unittest.TestCase().assertRaises(PermissionError):
            access.check('d', purpose)
    access.check('b', 'basis')
    access.check('d', 'final_evaluation', final_locked=True)
    temporary.cleanup()


def test_secondary_split_keeps_date_groups_together_and_every_stratum_covered():
    rows = []
    for lower in (0, 30, 120, 220):
        for day in range(lower + 1, lower + 7):
            for run in range(2):
                rows.append(dict(session_id=f'{day}_{run}', role='meta_train', date=str(day), elapsed_days=day))
    resolved = resolve_secondary(rows)
    for lower, upper in ((0, 30), (30, 120), (120, 220), (220, 1000)):
        assert {r['role'] for r in resolved if lower < r['elapsed_days'] <= upper} == {'meta_train', 'meta_val', 'meta_test'}
    for date in {r['date'] for r in resolved}:
        assert len({r['role'] for r in resolved if r['date'] == date}) == 1


def test_paired_statistics_handle_exact_zero_and_bh_adjustment():
    from src.body.evaluation.analyze_reaching_phasec import paired_stats, bh
    result = paired_stats([0.] * 12, 0, 100)
    assert result['wilcoxon_p'] == 1.
    assert result['bootstrap_95ci'] == [0., 0.]
    q = bh([.01, .04, .03])
    np.testing.assert_allclose(q, [.03, .04, .04])


def test_result_aggregation_and_all_twelve_figures_on_synthetic_fixture():
    import pandas as pd
    from src.body.data.reaching_phasec import write_json
    from src.body.evaluation.analyze_reaching_phasec import derived_tables, statistics, figures
    temporary = tempfile.TemporaryDirectory(prefix='phasec_synthetic_test_')
    root = Path(temporary.name) / 'chronological'
    root.mkdir()
    sessions = [f'indy_202001{i:02d}_01' for i in range(1, 13)]
    methods = {'Frozen M6': 0., 'Frozen M6 identity': .02, 'Target-stat': .1,
               'Context-OE': .12, 'Context-OE+F': .15, 'Context-OE+F identity': .10,
               'Context-GRU-current': .13, 'Context-GRU-future-MH-dense-[0:4:384ms]': .14,
               'Neural-only F-TTA 20 steps': .11, 'Context-OEF_no_gates': .13,
               'Global F correction (OE)': .13, 'OEF diagnostics full': .17,
               'OEF K2': .16, 'OEF K8': .18}
    rows, oracle, coefficients = [], [], []
    for n, sid in enumerate(sessions):
        for seed in range(3):
            for horizon in (0, 64, 128, 256):
                oracle.append(dict(session_id=sid, seed=seed, horizon_ms=horizon,
                                    method='Full supervised M6 fine-tune',
                                    mean_r2=.105 + seed*.01 if n == 0 and seed > 0 else .8,
                                    analysis_only=True))
                oracle.append(dict(session_id=sid, seed=seed, horizon_ms=horizon,
                                    method='Target F oracle (canonical 60s OE)', mean_r2=.7,
                                    pure_f_gain=.25, analysis_only=True))
                for seconds in (5, 15, 30, 60, 120):
                    for method, delta in methods.items():
                        if method == 'Context-GRU-current' and horizon != 0:
                            continue
                        if method in ('Context-OEF_no_gates', 'OEF diagnostics full', 'OEF K2', 'OEF K8') and seed > 0:
                            continue
                        rows.append(dict(protocol='chronological', session_id=sid, seed=seed, method=method,
                                         horizon_ms=horizon, horizon_steps=horizon//4, context_seconds=seconds,
                                         context_style='first', context_repeat=0,
                                         mean_r2=.1 + n * .002 + delta + seconds * .0001 + seed*.01))
        coefficients.append(dict(session_id=sid, seed=0, method='Context-OE+F', context_seconds=60,
                                  context_style='first', a_F=[n*.1]*4, alpha_O=.8, alpha_E=.2, alpha_F=.3))
    pd.DataFrame(oracle).to_csv(root / 'supervised_oracle_references.csv', index=False)
    write_json(root / 'context_F_coefficients.json', coefficients)
    pd.DataFrame([dict(session_id=sid, role='meta_test', test_distance_group='near' if n < 6 else 'far')
                  for n, sid in enumerate(sessions)]).to_csv(root.parent / 'phaseC_session_split.csv', index=False)
    bdir = root / 'C2/C1_OE_rank4/seed0'; bdir.mkdir(parents=True)
    pd.DataFrame([dict(K=k, seed=0, horizon_ms=h, function_rmse=1/k, recovery=k/(k+1), reconstructed_r2=.1+k*.01)
                   for k in (2, 4, 8) for h in (128, 256)]).to_csv(bdir / 'F_basis_reconstruction.csv', index=False)
    spec = dict(primary_context_seconds=[30,60], bootstrap_seed=0, bootstrap_samples=100,
                 recovery_denominator_min=.01)
    summary, pure, recovery, references = derived_tables(root, pd.DataFrame(rows), spec)
    result = statistics(summary, spec)
    assert len(result['comparisons']) == 18
    assert all(r['n_sessions'] == 12 for r in result['comparisons'])
    from src.body.evaluation.analyze_reaching_phasec import global_f_statistics
    specificity = global_f_statistics(summary, spec)
    assert len(specificity) == 4
    np.testing.assert_allclose([r['mean_difference'] for r in specificity], .02)
    np.testing.assert_allclose(pure.pure_F_gain, .05)
    ablation = pd.read_csv(root / 'phaseC_ablation_paired_differences.csv')
    assert set(ablation.seed) == {0}
    np.testing.assert_allclose(ablation['Context-OEF_no_gates'], -.02)
    ratio = pd.read_csv(root / 'phaseC_recovery_ratio_session_summary.csv')
    ratio = ratio[(ratio.method == 'Context-OE+F') & (ratio.context_seconds == 60) & (ratio.horizon_ms == 128)]
    expected_ratios = [.15 / (.8 - .106)] + [
        np.mean([.15 / (.8 - (.106 + n*.002 + seed*.01)) for seed in range(3)])
        for n in range(1, 12)]
    np.testing.assert_allclose(ratio.ARR.mean(), np.mean(expected_ratios))
    figures(root, summary, pure, recovery, references)
    assert len(list(root.glob('C*.png'))) == 12
    # Execute the entire report in /tmp so synthetic values never become formal artifacts.
    import os
    from src.body.evaluation.analyze_reaching_phasec import report
    pd.DataFrame(rows).to_csv(root / 'phaseC_runs_long.csv', index=False)
    write_json(root.parent / 'provenance_audit.json', {'source_session': 'indy_20160411_02'})
    write_json(root / 'C3_selection.json', dict(selected_rank_E=4, selected_K=4, selected_features='full'))
    write_json(root / 'C1_success_gate.json', dict(interpretation='synthetic unit test', later_stages_status='unit_test'))
    c0 = root / 'C0/seed0'; c0.mkdir(parents=True)
    write_json(c0 / 'unit_test.json', [dict(session_id='synthetic', mean_r2=.1)])
    pd.DataFrame([dict(session_id='synthetic', seed=0, role='meta_train')]).to_csv(bdir / 'F_basis_oracle_models.csv', index=False)
    coefficients, oracle_coefficients, costs = [], [], []
    for n, sid in enumerate(sessions):
        for seed in range(3):
            oracle_coefficients.append(dict(session_id=sid, seed=seed, a_F_oracle=[n*.1]*4))
            for seconds in (5,15,30,60,120):
                for style in ('first', 'random'):
                    for repeat in range(1 if style == 'first' else 3):
                        coefficients.append(dict(session_id=sid, seed=seed, method='Context-OE+F',
                            context_seconds=seconds, context_style=style, context_repeat=repeat,
                            a_F=[n*.1+repeat*.001]*4, alpha_O=.8, alpha_E=.2, alpha_F=.3,
                            input_mean_shift=.1, input_log_scale_shift=.1))
            costs.append(dict(session_id=sid, seed=seed, method='Context-OE+F', context_seconds=60,
                               context_style='first', context_inference_seconds=.1))
    write_json(root / 'context_F_coefficients.json', coefficients)
    write_json(root / 'oracle_coefficients.json', oracle_coefficients)
    pd.DataFrame(costs).to_csv(root / 'context_inference_cost.csv', index=False)
    previous_cwd = Path.cwd()
    try:
        os.chdir(root.parent)
        report(root, {'phaseC': spec})
        assert '37. ' in (root / 'INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md').read_text()
        dimension = pd.read_csv(root / 'phaseC_K_dimension_comparison.csv')
        assert set(dimension.feature_set) == {'full'}
        np.testing.assert_allclose(dimension[dimension.K == 2].paired_delta_r2, -.01)
        np.testing.assert_allclose(dimension[dimension.K == 8].paired_delta_r2, .01)
    finally:
        os.chdir(previous_cwd)
    temporary.cleanup()


if __name__ == '__main__':
    suite = unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in sorted(globals().items())
                               if name.startswith('test_') and callable(fn))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
