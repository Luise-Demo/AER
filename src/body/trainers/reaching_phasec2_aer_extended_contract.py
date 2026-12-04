"""Actual-data CUDA contracts before any extended AER fit."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.reaching_phasec import digest, read_json, write_json, stable_seed
from src.body.evaluation.reaching_phasec2_aer_plan import retained_plan
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec2_aer import AERExperiment


def gpu_contract(config: dict, root: Path, proof: Path) -> None:
    destination = root / 'AER_EXTENDED_GPU_VERIFICATION.json'
    if destination.exists():
        saved = read_json(destination)
        assert saved['status'] == 'passed' and saved['cpu_proof_sha256'] == digest(proof)
        return
    exp = AERExperiment(config, 'fold1', torch.device('cuda'))
    data = exp.data(exp.access.sessions('train')[0], 'training')
    context, origins = exp.episode(data, 30, stable_seed('phaseC2_AER_extended_smoke'),
        'first', 'train', 4, root / 'smoke/aer_extended_indices.npz', sample=4)
    raw, truth = data.query('train', origins, exp.device)
    plan = retained_plan(read_json(root / 'AER_BASE_SCREEN_SELECTION.json'))
    candidates = [a for a in plan if a['base'] == 'm3' and
        ((a['location'] in ('AER5', 'AER6') and a['dof'] in (6, 24)) or a['location'] == 'FullHyper')]
    reports = []
    for template in candidates:
        shared = None
        for source in ('m3', 'm6'):
            arm = dict(template, base=source, id=source+'_'+template['id'].split('_', 1)[1])
            model = exp.model(arm, 0)
            tensors = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith('base.')}
            if shared is None:
                shared = tensors
            else:
                assert shared.keys() == tensors.keys() and all(torch.equal(shared[k], v) for k, v in tensors.items())
            frozen = {k: v.clone() for k, v in model.base.state_dict().items()}
            parameters = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(parameters, lr=.001)
            losses, code_gradients, internal_gradients = [], [], []
            model.train(); model.base.eval(); model.base.encoder.gru.train(True)
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                inferred = model.infer(exp.reference, context)
                p = replace(inferred, operators=model.operators(inferred.a_e))
                current = F.mse_loss(model.base.velocity_decoder(model.encode(raw[:, :100], p)[:, -1]), truth[:, 0])
                gradient, = torch.autograd.grad(current, p.a_e, retain_graph=True)
                assert torch.isfinite(gradient).all() and float(gradient.norm()) > 0
                code_gradients.append(float(gradient.norm()))
                if arm['location'] == 'FullHyper':
                    start = 0
                    for name, _, size in model.parameter_shapes:
                        assert float(gradient[start:start+size].norm()) > 0, name
                        start += size
                if step == 1 and arm['location'] != 'FullHyper':
                    bases = [model.projection_basis.left, model.projection_basis.right, model.ih_basis.left, model.ih_basis.right]
                    if arm['location'] == 'AER6':
                        bases.extend([model.gain_basis, model.bias_basis, model.mix_left, model.mix_right, model.mix_map])
                    gradients = torch.autograd.grad(current, bases, retain_graph=True)
                    assert all(torch.isfinite(g).all() and float(g.norm()) > 0 for g in gradients)
                    internal_gradients = [float(g.norm()) for g in gradients]
                weight = .01 if arm['location'] == 'FullHyper' else 1e-4
                loss = current+weight*(model.parameter_penalty(p)+model.parameter_penalty(model.infer(exp.reference, exp.reference)))
                loss.backward()
                norm = nn.utils.clip_grad_norm_(parameters, 1.)
                assert torch.isfinite(loss) and torch.isfinite(norm)
                assert all(v.grad is None for v in model.base.parameters())
                optimizer.step(); losses.append(float(loss.detach()))
            assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in frozen.items())
            model.eval()
            with torch.no_grad():
                p = model.infer(exp.reference, context)
                torch.testing.assert_close(model.encode(raw[:, :100], p)[:, 99],
                    model.encode(raw[:, :101], p)[:, 99], rtol=2e-5, atol=2e-6)
                assert torch.isfinite(model.encode(raw[:, :100], p)).all()
            reports.append(dict(method=arm['id'], losses=losses, current_loss_code_gradient_norm=code_gradients,
                current_loss_internal_basis_gradient_norm=internal_gradients, frozen_source=True,
                causal_current=True, audit=model.modulation_audit()))
            del model, optimizer
    write_json(destination, dict(status='passed', at=timestamp(), cpu_proof_sha256=digest(proof),
        checks=reports, identical_shared_initialization=True, device=torch.cuda.get_device_name(),
        no_formal_fit_before_check=True))
    print('Extended AER CUDA contracts passed', flush=True)
