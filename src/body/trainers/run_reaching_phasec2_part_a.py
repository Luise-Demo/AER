"""Run the registered matched-E1 comparison only on development groups."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_e1 import MatchedE1Experiment, e1_arm


def gpu_contract(exp: MatchedE1Experiment, proof: Path) -> None:
    destination = exp.root / 'PART_A_GPU_VERIFICATION.json'
    if destination.exists():
        record = read_json(destination)
        if record['status'] != 'passed' or record['cpu_proof_sha256'] != digest(proof):
            raise RuntimeError('Prior GPU verification does not match CPU proof')
        return
    sid = exp.access.sessions('train')[0]
    data = exp.data(sid, 'training')
    context, origins = exp.episode(data, 30, stable_seed('phaseC2_E1_smoke'), 'first', 'train', 4,
                                   exp.root / 'smoke/e1_indices.npz', sample=4)
    raw, truth = data.query('train', origins, exp.device)
    reports, shared = [], None
    for family in ('m3', 'm6'):
        model = exp.model(e1_arm(family), 0)
        current = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith('base.')}
        if shared is None:
            shared = current
        else:
            assert all(torch.equal(shared[k], v) for k, v in current.items())
        before = {k: v.clone() for k, v in model.base.state_dict().items()}
        params = [v for v in model.parameters() if v.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=.001)
        model.train(); model.base.eval(); model.base.encoder.gru.train(True)
        losses = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            p = model.infer(exp.reference, context)
            loss = F.mse_loss(model.base.velocity_decoder(model.encode(raw[:, :100], p)[:, -1]), truth[:, 0])
            loss.backward()
            norm = nn.utils.clip_grad_norm_(params, 1.)
            assert torch.isfinite(loss) and torch.isfinite(norm)
            assert all(v.grad is None for v in model.base.parameters())
            optimizer.step(); losses.append(float(loss.detach()))
        assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in before.items())
        model.eval()
        with torch.no_grad():
            y, prediction, _ = exp.predict(data, 'train', origins, model, context, [0])
            assert y.shape == prediction.shape == (len(origins), 1, 2)
            assert np.isfinite(prediction).all()
            p = model.infer(exp.reference, context)
            torch.testing.assert_close(model.encode(raw[:, :101], p)[:, 99],
                                       model.encode(raw[:, :100], p)[:, 99], rtol=2e-5, atol=2e-6)
        reports.append(dict(source=family, losses=losses, source_frozen=True, current_only=True))
    write_json(destination, dict(status='passed', at=timestamp(), cpu_proof_sha256=digest(proof),
        identical_shared_initialization=True, checks=reports, device=torch.cuda.get_device_name()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC2_aer.yaml')
    parser.add_argument('--proof', default='PART_A_CPU_VERIFICATION.json')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    root = Path(config['outputs']['phaseC2_root']).resolve()
    proof_path = root / args.proof
    proof = read_json(proof_path)
    if proof['status'] != 'passed' or proof['tests_run'] < 5:
        raise RuntimeError('CPU comparison contracts must pass before GPU work')
    verify_hashes(proof['artifact_hashes'])
    verify_hashes(read_json(root / 'PHASEC2_PROVENANCE_AUDIT.json')['artifact_hashes'])
    if not torch.cuda.is_available():
        raise RuntimeError('Formal Phase C.2 fitting and predictions require CUDA')
    device = torch.device('cuda')
    smoke = MatchedE1Experiment(config, 'fold1', device)
    gpu_contract(smoke, proof_path)
    del smoke
    rows, hashes = [], {}
    for fold in ('fold1', 'fold2', 'fold3'):
        exp = MatchedE1Experiment(config, fold, device)
        for seed in config['phaseC1']['seeds']:
            for family in config['phaseC2']['source_families']:
                for frozen in (False, True):
                    arm = e1_arm(family, frozen=frozen)
                    model = exp.model(arm, seed)
                    path = exp.fit(model, arm, seed)
                    local = exp.evaluate_current(model, arm, seed)
                    rows.extend(dict(**r, source_family=family, trained_adapter=not frozen) for r in local)
                    hashes[str(path)] = digest(path)
                    write_csv(root / 'm3_m6_e1_control.csv', rows)
                    write_json(root / 'PART_A_PROGRESS.json', dict(at=timestamp(), fold=fold,
                        seed=seed, method=arm['id'], model_evaluations_complete=len(hashes),
                        total_model_evaluations=36, formal_adapter_fits=18))
                    print(f'Part A evaluation complete: {fold} seed={seed} {arm["id"]}', flush=True)
                    del model
        del exp
        torch.cuda.empty_cache()
    assert len(rows) == 11 * 3 * 4 * 8
    write_json(root / 'PART_A_TRAINING_COMPLETED.json', dict(status='completed', at=timestamp(),
        formal_adapter_fits=18, frozen_evaluations=18, rows=len(rows),
        table_sha256=digest(root / 'm3_m6_e1_control.csv'), checkpoint_hashes=hashes,
        old_meta_test_used=False, Loco_used=False, current_only=True))
    print('Part A matched E1 GPU fitting and prediction complete; representation diagnostics and review remain', flush=True)


if __name__ == '__main__':
    main()
