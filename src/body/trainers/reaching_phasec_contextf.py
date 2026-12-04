"""Context-F learning and the matched black-box GRU controls."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.body.data.reaching_phasec import read_json, write_json, stable_seed
from src.body.models.reaching_context_adaptation import (
    ContextF, ConstantContextF, FunctionBasis, freeze, trainable_count, match_gru_budget, predict_flow,
)
from src.body.trainers.reaching_phasec import Experiment, load_base, restore
from src.body.trainers.reaching_phasec_basis import c2, load_basis
from src.body.trainers.reaching import set_seed


def load_oe(exp: Experiment, rank: int, seed: int, label: str | None = None):
    label = label or f'C1_OE_rank{rank}'
    oe = exp.oe(seed, rank, use_o=label not in ('C1_E', 'C1_frozen'),
               use_e=label not in ('C1_O', 'C1_frozen'), gates=label != 'C1_OE_no_gates')
    if label != 'C1_frozen':
        restore(exp.output / label / f'seed{seed}/best_checkpoint.pt', oe, exp.device)
    else:
        # Keep learned context features when isolating F-only adaptation.
        restore(exp.output / f'C1_OE_rank{rank}/seed{seed}/best_checkpoint.pt', oe, exp.device)
        oe.use_o = oe.use_e = False
    return oe


def train_cf(exp: Experiment, rank_e: int, k: int, seed: int, basis_root: Path,
             name: str, label: str | None = None, features: str = 'full', gates: bool = True,
             stable_weight: float | None = None):
    oe = load_oe(exp, rank_e, seed, label)
    freeze(oe)
    set_seed(stable_seed('CF_initialization', seed, k, features, gates))
    cf = ContextF(load_basis(basis_root, k, exp.device), exp.spec['context_width'],
                   exp.spec['hidden_width'], features, gates).to(exp.device)
    with torch.no_grad():
        differences = []
        for sid in exp.access.sessions('meta_train'):
            data = exp.data(sid, 'training')
            context = data.context(60, stable_seed('canonical', sid)).to(exp.device)
            _, _, extra = exp.infer_f(oe, cf, context)
            differences.append((extra['target_diagnostics'] - extra['reference_diagnostics'])[cf.feature_indices])
        if len(cf.feature_indices):
            cf.diagnostic_scale.copy_(torch.stack(differences).square().mean(0).sqrt().clamp_min(.05))
    teachers = read_json(basis_root / f'teacher_coefficients_K{k}.json')
    exp.fit_context(oe, name, seed, cf, teachers, stable_weight)
    return oe, cf


def c3(exp: Experiment, rank_e: int) -> dict:
    final = exp.output / 'C3_selection.json'
    if final.exists():
        return read_json(final)
    basis0 = c2(exp, rank_e, 0)
    k = basis0['selected_K']
    candidates = []
    for features in ('none', 'gain', 'full'):
        name = f'C3_OEF_K{k}_{features}'
        train_cf(exp, rank_e, k, 0, Path(basis0['basis_root']), name, features=features)
        result = read_json(exp.output / name / 'seed0/completed.json')
        candidates.append(dict(features=features, name=name, validation_r2=result['best_validation_r2']))
    # Prefer the smaller feature set within a predeclared R2 tolerance.
    best = max(r['validation_r2'] for r in candidates)
    winner = next(r for r in candidates if best - r['validation_r2'] <= exp.spec['selection_tolerance_r2'])
    primary_name = winner['name']
    basis_seeds, budgets = {}, []
    for seed in exp.spec['seeds']:
        b = c2(exp, rank_e, seed)
        # K is selected by seed0 validation, then fixed for the other seeds.
        basis_seeds[str(seed)] = b['basis_root']
        oe, cf = train_cf(exp, rank_e, k, seed, Path(b['basis_root']), primary_name,
                           features=winner['features'])
        # Frozen OE still has learned shared parameters; count its original trainable definition.
        template = exp.oe(seed, rank_e)
        shared = trainable_count(template) + trainable_count(cf) + sum(v.numel() for v in cf.basis.buffers())
        dof = rank_e + k + 3
        for kind in ('gru_current', 'gru_future'):
            set_seed(stable_seed('ContextGRU_initialization', seed, kind))
            base = load_base(exp.audit, exp.config, seed, kind, exp.device)
            gru, budget = match_gru_budget(base, exp.audit['normalization'], dof, shared,
                                            exp.spec['context_width'])
            gru.to(exp.device)
            name = 'Context_GRU_current' if kind == 'gru_current' else 'Context_GRU_future_MH_dense'
            exp.fit_context(gru, name, seed)
            if kind == 'gru_future' and seed == 0:
                set_seed(stable_seed('ContextGRU_initialization', seed, kind))
                control, _ = match_gru_budget(base, exp.audit['normalization'], dof, shared,
                                               exp.spec['context_width'])
                exp.fit_context(control.to(exp.device), 'Context_GRU_future_dense_outer_control', seed,
                                 dense_gru_outer=True)
            budgets.append(dict(seed=seed, model=name, learned_oe_parameters=trainable_count(template),
                                 learned_f_context_parameters=trainable_count(cf),
                                 learned_f_basis_parameters=sum(v.numel() for v in cf.basis.buffers()), **budget))
    # Non-selected K and diagnostics are predeclared evaluation arms, never reselected on test.
    for other_k in exp.spec['ranks_F']:
        if other_k != k:
            train_cf(exp, rank_e, other_k, 0, Path(basis0['basis_root']),
                       f'C3_OEF_K{other_k}_full', features='full')
    train_cf(exp, rank_e, k, 0, Path(basis0['basis_root']), 'C3_no_stability',
               features=winner['features'], stable_weight=0.)
    # Full affine correction (272 context coefficients), independent capacity diagnostic.
    oe = freeze(load_oe(exp, rank_e, 0))
    full_basis = FunctionBasis(torch.zeros(17, 16, device=exp.device),
                               torch.eye(272, device=exp.device).reshape(272, 17, 16) * .004)
    set_seed(stable_seed('CF_full_affine', 0))
    full_cf = ContextF(full_basis, exp.spec['context_width'], exp.spec['hidden_width'],
                       winner['features']).to(exp.device)
    # Isolate correction capacity while preserving the primary seed0 input scaling.
    primary_state = load_checkpoint(exp.output / primary_name / 'seed0/best_checkpoint.pt',
                               map_location=exp.device, weights_only=False)['model_state']
    full_cf.diagnostic_scale.copy_(primary_state['diagnostic_scale'])
    exp.fit_context(oe, 'C3_full_affine_F', 0, full_cf)
    # Each structural ablation gets its own OE-matched oracle/basis construction.
    ablations = []
    for label, name in [('C1_O', 'OF'), ('C1_E', 'EF'), ('C1_frozen', 'F'),
                         ('C1_OE_no_gates', 'OEF_no_gates')]:
        b = c2(exp, rank_e, 0, label)
        train_cf(exp, rank_e, k, 0, Path(b['basis_root']), f'C3_{name}', label,
                   features=winner['features'], gates=name != 'OEF_no_gates')
        ablations.append(dict(name=name, label=label, basis_root=b['basis_root']))
    result = dict(selected_K=k, selected_rank_E=rank_e, primary_name=primary_name,
                   selected_features=winner['features'], feature_candidates=candidates,
                   basis_roots=basis_seeds, parameter_budgets=budgets, ablations=ablations,
                   decision_split='meta_val', meta_test_used=False,
                   basis_parameter_accounting='all learned basis entries counted in shared budget')
    write_json(final, result)
    return result


def train_global_f_controls(exp: Experiment, selection: dict) -> None:
    """Run the pre-test context-specificity control before creating any final lock."""
    name = 'C3_global_F_control'
    ready = all((exp.output / name / f'seed{seed}/completed.json').exists()
                for seed in exp.spec['seeds'])
    if (exp.output / 'FINAL_MODEL_LOCK.json').exists() and not ready:
        raise RuntimeError('Global F controls cannot be introduced after the final test lock')
    if not (exp.root / 'CONSTANT_F_CONTROL_AMENDMENT.json').exists():
        raise RuntimeError('Pre-test registration of the global F control is required')
    for seed in exp.spec['seeds']:
        oe = freeze(load_oe(exp, selection['selected_rank_E'], seed))
        root = Path(selection['basis_roots'][str(seed)])
        k = selection['selected_K']
        cf = ConstantContextF(load_basis(root, k, exp.device)).to(exp.device)
        teachers = read_json(root / f'teacher_coefficients_K{k}.json')
        # A handful of direct scalar parameters use the pre-existing coefficient-optimization rate.
        exp.fit_context(oe, name, seed, cf, teachers, learning_rate=exp.spec['tta_learning_rate'])


def neural_tta(exp: Experiment, oe, cf, context, steps: int):
    """Neural-only coefficient optimization, reset separately for every episode."""
    with torch.no_grad():
        p = oe.infer(exp.reference, context)
        chunks = oe.context_latents(context, p)
        horizons = [16, 32, 64]
        z = torch.cat([c[:-64:16] for c in chunks]).detach()
        teacher = torch.cat([torch.stack([c[h:len(c) - 64 + h:16] for h in horizons], 1)
                              for c in chunks]).detach()
    a = torch.zeros(cf.basis.rank, device=exp.device, requires_grad=True)
    gate = a.new_tensor(1.)
    optimizer = torch.optim.Adam([a], lr=exp.spec['tta_learning_rate'])
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            prediction = predict_flow(cf.flow(oe.base.dynamics, gate, a), z, horizons)
            loss = F.mse_loss(prediction, teacher)
            loss.backward()
            optimizer.step()
    return gate, a.detach()
