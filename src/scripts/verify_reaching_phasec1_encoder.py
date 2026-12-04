"""Seal CPU contracts and verify actual-data CUDA gradients before the E grid."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, stable_seed
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment, encoder_plan
from src.body.trainers.run_reaching_phasec1_part_b import require_part_a_review


FILES = ['configs/reaching/phaseC1_part_b.yaml', 'src/body/models/reaching_phasec1_encoder.py',
         'src/body/trainers/reaching_phasec1_encoder.py', 'src/body/trainers/run_reaching_phasec1_part_b.py',
         'src/scripts/verify_reaching_phasec1_encoder.py', 'src/scripts/arm_reaching_phasec1_part_b.py',
         'src/scripts/run_reaching_phasec1_part_b.sh', 'tests/test_reaching_phasec1_encoder.py']


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('cpu', 'gpu'), required=True)
    parser.add_argument('--proof', default='CPU_ENCODER_VERIFICATION.v1.json')
    args = parser.parse_args()
    config, _ = load_config('configs/reaching/phaseC1_part_b.yaml')
    root = Path(config['outputs']['phaseC1_root']).resolve()
    if args.mode == 'cpu':
        hashes = require_part_a_review(root)
        suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_reaching_phasec1_encoder')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful() or result.testsRun != 9:
            raise RuntimeError('All nine E contract tests must pass')
        hashes.update({str(Path(p).resolve()): digest(Path(p)) for p in FILES})
        proof = root / args.proof
        if proof.exists():
            raise FileExistsError('Preserve prior CPU proof; use a new version')
        write_json(proof, dict(status='passed', at=timestamp(), tests_run=result.testsRun,
                              grid_arms_checked=72, artifact_hashes=hashes))
        print(f'CPU E contracts passed: {proof}', flush=True)
        return
    proof = read_json(root / args.proof)
    if proof['status'] != 'passed' or proof['tests_run'] != 9:
        raise RuntimeError('CPU proof is required')
    for path, expected in proof['artifact_hashes'].items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f'CPU-verified E artifact changed: {path}')
    if not torch.cuda.is_available():
        raise RuntimeError('Formal GPU contract check needs CUDA')
    destination = root / 'smoke' / 'ENCODER_GPU_VERIFICATION.v1.json'
    if destination.exists():
        old = read_json(destination)
        if old['status'] == 'passed' and old['CPU_proof_sha256'] == digest(root / args.proof):
            print('Reusing sealed CUDA E contract proof with matching CPU/code hashes.', flush=True)
            return
        raise RuntimeError('Prior GPU proof changed; preserve it and use a versioned recovery')
    exp = EncoderExperiment(config, 'fold1', torch.device('cuda'))
    sid = exp.access.sessions('train')[0]
    data = exp.data(sid, 'training')
    context, origins = exp.episode(data, 30, stable_seed('phaseC1_E_GPU_smoke'), 'first', 'train', 4,
                                  root / 'smoke' / 'encoder_query_indices.npz', sample=4)
    raw, truth = data.query('train', origins, exp.device)
    source_raw = exp.identity_queries()[:4]
    results = []
    plan = encoder_plan(config['phaseC1_partB'], read_json(root / 'PART_A_DECISIONS.json')['priority'])
    for arm in plan:
        model = exp.model(arm, 0)
        source_before = {k: v.detach().clone() for k, v in model.base.state_dict().items()}
        model.train(); model.base.eval(); model.base.encoder.gru.train(True)
        p = model.infer(exp.reference, context)
        with torch.no_grad():
            baseline = model.base.encoder(model.calibration(raw[:, :100], p.mean, p.std, p.alpha_o))
            zero = model.encode(raw[:, :100], replace(p, a_e=torch.zeros_like(p.a_e)))
            difference = float((baseline - zero).abs().max())
            torch.testing.assert_close(zero, baseline, rtol=2e-5, atol=2e-6)
            source_state = model.base.encoder(model.normalize_source(source_raw))[:, -1]
        trainable = [v for v in model.parameters() if v.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=.001)
        losses = []
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            p = model.infer(exp.reference, context)
            state = model.encode(raw[:, :100], p)[:, -1]
            source_p = model.infer(exp.reference, exp.reference)
            identity = F.mse_loss(model.encode(source_raw, source_p)[:, -1], source_state)
            loss = F.mse_loss(model.base.velocity_decoder(state), truth[:, 0]) + .0001 * identity
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise FloatingPointError(f'CUDA gradient failure: {arm["id"]}')
            if any(v.grad is not None for v in model.base.parameters()):
                raise AssertionError('Frozen source received CUDA gradients')
            optimizer.step(); losses.append(float(loss.detach()))
        if not all(torch.equal(value, model.base.state_dict()[key]) for key, value in source_before.items()):
            raise AssertionError('CUDA fitting changed source tensors')
        model.eval()
        with torch.no_grad():
            p = model.infer(exp.reference, context)
            first = model.encode(raw[:, :100], p)
            model.encode(raw[:, :100], replace(p, a_e=p.a_e + .3))
            torch.testing.assert_close(model.encode(raw[:, :100], p), first, rtol=0, atol=0)
            torch.testing.assert_close(model.encode(raw[:, :101], p)[:, 99], first[:, 99], rtol=2e-5, atol=2e-6)
        results.append(dict(arm=arm['id'], zero_E_max_difference=difference,
                            current_identity_losses=losses, frozen_source=True, context_revisit_exact=True))
        print(f'CUDA E contract passed: {arm["id"]}', flush=True)
        del optimizer, model
    write_json(destination, dict(status='passed', at=timestamp(), device=torch.cuda.get_device_name(),
        CUDA_proof='72 actual-data arms; two current/identity optimizer steps each', arms=results,
        CPU_proof_sha256=digest(root / args.proof), indices_sha256=digest(root / 'smoke' / 'encoder_query_indices.npz'),
        source_identity_indices_sha256=digest(exp.output / 'source_identity_indices.npz')))
    print(f'CUDA E contracts completed: {destination}', flush=True)


if __name__ == '__main__':
    main()
