"""CUDA contracts for new source, current adapter, and paired future controllers."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, stable_seed
from src.body.models.reaching_context_adaptation import FunctionBasis, freeze
from src.body.models.reaching_phasec1_flow import behavior_loss
from src.body.models.reaching_phasec2_future import AffineHeadBasis, NeuralFutureController
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_ldf_source import initial_ldf, SOURCE_CONFIG, require_future_selection
from src.body.trainers.reaching_phasec2_future_basis import FutureBasisExperiment


def gpu_contract(config: dict, proof: Path) -> dict:
    root, _ = require_future_selection(config)
    cpu = read_json(proof)
    assert cpu['status'] == 'passed'
    verify_hashes(cpu['artifact_hashes'])
    path = root / 'FUTURE_GPU_VERIFICATION.json'
    if path.exists():
        saved = read_json(path)
        assert saved['status'] == 'passed' and saved['cpu_proof_sha256'] == digest(proof)
        return saved
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA verification needs the allocated GPU')
    device = torch.device('cuda')
    source_config, _ = load_config(SOURCE_CONFIG)
    direct, initial = initial_ldf(source_config, 0, device)
    raw = torch.randn(4, 196, 96, device=device)
    target = torch.randn(4, 96, 2, device=device)
    optimizer = torch.optim.AdamW(direct.parameters(), lr=.001)
    direct.train()
    losses = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        out = direct(raw, current_index=99)
        loss = out['current_velocity'].square().mean()+F.mse_loss(out['future_velocity'], target)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in direct.parameters())
        torch.nn.utils.clip_grad_norm_(direct.parameters(), 1.)
        optimizer.step(); losses.append(float(loss.detach()))
    freeze(direct)
    with torch.no_grad():
        changed = raw.clone(); changed[:, 100:] = 1000*torch.randn_like(changed[:, 100:])
        first, second = direct(raw, current_index=99), direct(changed, current_index=99)
        for key in first:
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    # Use the actual registered F architecture, paired with the same synthetic state width.
    from src.body.trainers.reaching_dynamics import _arm_dynamics
    flow_source = copy.deepcopy(direct)
    flow_source.dynamics = _arm_dynamics(source_config, 'm6_nonlinear_future', 16).to(device)
    freeze(flow_source)
    checks = []
    for branch, source in (('m6', flow_source), ('ldf', direct)):
        frozen = {key: value.clone() for key, value in source.state_dict().items()}
        for track in ('main', 'cross'):
            exp = object.__new__(FutureBasisExperiment)
            exp.branch, exp.track, exp.device = branch, track, device
            exp.horizons = [16, 32, 64] if track == 'main' else [16, 32]
            exp.encoder = SimpleNamespace(base=source)
            z = torch.randn(4, 16, device=device)
            oracle = exp.new_oracle()
            loss = behavior_loss(exp.oracle_prediction(oracle, z), torch.randn(4, len(exp.horizons), 2, device=device), track)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in oracle.parameters())
            assert sum(float(p.grad.norm()) for p in oracle.parameters()) > 0
            for kind in (('shared', 'context', 'gate') if (branch, track) == ('m6', 'main') else ('shared', 'context')):
                set_seed(stable_seed('phaseC2_future_GPU', track, kind))
                basis_class = FunctionBasis if branch == 'm6' else AffineHeadBasis
                basis = basis_class(torch.randn(17, 16, device=device)*.0001,
                                    torch.randn(4, 17, 16, device=device)*.0001)
                model = NeuralFutureController(basis, kind).to(device)
                case = dict(cx=torch.randn(64, device=device), chunks=[torch.randn(120, 16, device=device)],
                            y=torch.randn(4, len(exp.horizons), 2, device=device), z=z)
                reference = [torch.randn(130, 16, device=device)]
                trainable = [p for p in model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(trainable, lr=.001)
                gradient_norms = []
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    gate, code = model.infer(case, reference)
                    prediction = exp.basis_prediction(model.basis, z, code, exp.horizons, gate)
                    value = behavior_loss(prediction, case['y'], track)
                    value.backward()
                    norm = torch.nn.utils.clip_grad_norm_(trainable, 1.)
                    assert torch.isfinite(value) and torch.isfinite(norm) and norm > 0
                    gradient_norms.append(float(norm)); opt.step()
                model.eval()
                with torch.no_grad():
                    gate, code = model.infer(case, reference)
                    altered = dict(case, y=case['y']*1e5, z=-case['z']*1e5)
                    gate2, code2 = model.infer(altered, reference)
                    torch.testing.assert_close(code, code2, rtol=0, atol=0)
                    torch.testing.assert_close(gate, gate2, rtol=0, atol=0)
                    prediction = exp.basis_prediction(model.basis, z, code, [0, 16, 32, 48, 64, 96], gate)
                    assert torch.isfinite(prediction).all()
                    torch.testing.assert_close(prediction[:, 0], source.velocity_decoder(z), rtol=0, atol=0)
                checks.append(dict(branch=branch, track=track, kind=kind, step_gradient_norms=gradient_norms,
                    h0_preserved_bitwise=True, neural_only_context=True, teacher_state_loss=False))
        assert all(torch.equal(value, source.state_dict()[key]) for key, value in frozen.items())
    record = dict(status='passed', at=timestamp(), cpu_proof_sha256=digest(proof), device=torch.cuda.get_device_name(),
        synthetic_only=True, source_initialization=initial, source_training_losses=losses,
        source_causal=True, checks=checks, own_LDF_current_adapter_checked_separately=True)
    write_json(path, record)
    return record


def ldf_current_contract(exp, arm: dict, seed: int) -> None:
    path = exp.root / exp.fold / 'partC' / f'LDF_CURRENT_GPU_VERIFICATION_seed{seed}.json'
    source_path = exp.root / 'ldf_source' / f'seed{seed}/best_checkpoint.pt'
    expected = dict(arm=arm, seed=seed, source_sha256=digest(source_path),
                    implementation_sha256=digest(Path(__file__)))
    if path.exists():
        saved = read_json(path)
        assert saved['status'] == 'passed' and saved['expected'] == expected
        return
    sid = exp.access.sessions('train')[0]
    data = exp.data(sid, 'training')
    context, origins = exp.episode(data, 30, stable_seed('phaseC2_LDF_current_GPU', exp.fold, seed),
        'first', 'train', 4, path.parent / f'ldf_gpu_indices_seed{seed}.npz', sample=4)
    raw, truth = data.query('train', origins, exp.device)
    model = exp.model(arm, seed)
    frozen = {key: value.clone() for key, value in model.base.state_dict().items()}
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=.001)
    model.train(); model.base.eval(); model.base.encoder.gru.train(True)
    losses = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        p = model.infer(exp.reference, context)
        prediction = model.base.velocity_decoder(model.encode(raw[:, :100], p)[:, -1])
        loss = F.mse_loss(prediction, truth[:, 0])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
        assert torch.isfinite(norm) and norm > 0 and torch.isfinite(loss)
        assert all(v.grad is None for v in model.base.parameters())
        optimizer.step(); losses.append(float(loss.detach()))
    assert all(torch.equal(value, model.base.state_dict()[key]) for key, value in frozen.items())
    write_json(path, dict(status='passed', at=timestamp(), expected=expected, losses=losses,
        all_source_heads_frozen=True, independent_own_LDF_encoder=True, smoke_model_discarded=True))
