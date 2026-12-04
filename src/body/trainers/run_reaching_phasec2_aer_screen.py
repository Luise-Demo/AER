"""Run the complete seed0 base screen before any combination is built."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.evaluation.reaching_phasec2_selection import base_selection
from src.body.trainers.reaching_phasec import restore
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_aer import AERExperiment, aer_arm, base_screen_plan
from src.body.trainers.reaching_phasec2_e1 import MatchedE1Experiment, e1_arm


def gpu_contract(exp: AERExperiment, proof: Path) -> None:
    destination = exp.root / 'AER_BASE_GPU_VERIFICATION.json'
    if destination.exists():
        record = read_json(destination)
        if record['status'] != 'passed' or record['cpu_proof_sha256'] != digest(proof):
            raise RuntimeError('The prior AER CUDA smoke check has changed')
        return
    sid = exp.access.sessions('train')[0]
    data = exp.data(sid, 'training')
    context, origins = exp.episode(data, 30, stable_seed('phaseC2_AER_smoke'), 'first', 'train', 4,
        exp.root / 'smoke/aer_base_indices.npz', sample=4)
    raw, truth = data.query('train', origins, exp.device)
    reports = []
    for location in ('AER0', 'AER1', 'AER2', 'AER3', 'AER4'):
        shared = None
        for source in ('m3', 'm6'):
            model = exp.model(aer_arm(source, location, 0 if location == 'AER0' else 8), 0)
            tensors = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith('base.')}
            if shared is None:
                shared = tensors
            else:
                assert all(torch.equal(shared[k], v) for k, v in tensors.items())
            frozen = {k: v.clone() for k, v in model.base.state_dict().items()}
            parameters = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(parameters, lr=.001)
            losses = []
            model.train(); model.base.eval(); model.base.encoder.gru.train(True)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                p = model.infer(exp.reference, context)
                loss = F.mse_loss(model.base.velocity_decoder(model.encode(raw[:, :100], p)[:, -1]), truth[:, 0])
                loss = loss + 1e-4*(model.parameter_penalty(p) + model.parameter_penalty(model.infer(exp.reference, exp.reference)))
                loss.backward()
                norm = nn.utils.clip_grad_norm_(parameters, 1.)
                assert torch.isfinite(loss) and torch.isfinite(norm)
                assert all(v.grad is None for v in model.base.parameters())
                optimizer.step(); losses.append(float(loss.detach()))
            assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in frozen.items())
            model.eval()
            with torch.no_grad():
                p = model.infer(exp.reference, context)
                torch.testing.assert_close(model.encode(raw[:, :101], p)[:, 99],
                    model.encode(raw[:, :100], p)[:, 99], rtol=2e-5, atol=2e-6)
                actual, predicted, _ = exp.predict(data, 'train', origins, model, context, [0])
                assert actual.shape == predicted.shape == (4, 1, 2) and np.isfinite(predicted).all()
            reports.append(dict(location=location, source=source, losses=losses, frozen=True, causal=True))
    write_json(destination, dict(status='passed', at=timestamp(), cpu_proof_sha256=digest(proof),
        checks=reports, identical_shared_initialization=True, device=torch.cuda.get_device_name()))


def main() -> None:
    config, _ = load_config('configs/reaching/phaseC2_part_b.yaml')
    root = Path(config['outputs']['phaseC2_root']).resolve()
    proof = root / 'AER_BASE_CPU_VERIFICATION_V2.json'
    record = read_json(proof)
    if record['status'] != 'passed':
        raise RuntimeError('CPU AER contracts are required')
    verify_hashes(record['artifact_hashes'])
    verify_hashes(read_json(root / 'PHASEC2_PROVENANCE_AUDIT.json')['artifact_hashes'])
    if not torch.cuda.is_available():
        raise RuntimeError('Formal AER screen requires CUDA')
    device = torch.device('cuda')
    exp = AERExperiment(config, 'fold1', device)
    gpu_contract(exp, proof)
    del exp
    rows, frozen_rows, hashes, val_hashes = [], [], {}, {}
    for fold in ('fold1', 'fold2', 'fold3'):
        exp = AERExperiment(config, fold, device)
        original = MatchedE1Experiment(config, fold, device)
        for source in ('m3', 'm6'):
            arm = e1_arm(source, frozen=True)
            model = original.model(arm, 0)
            source_path = original.output / 'models' / arm['id'] / 'seed0/best_checkpoint.pt'
            restore(source_path, model, device)
            directory = exp.output / 'validation_controls' / arm['id']
            path, marker = directory / 'validation.csv', directory / 'completed.json'
            if marker.exists():
                previous = read_json(marker)
                assert previous['checkpoint_sha256'] == digest(source_path)
                assert previous['validation_sha256'] == digest(path)
                local = pd.read_csv(path).to_dict('records')
            else:
                _, local = original.validation(model, arm, 0, directory)
                write_csv(path, local)
                write_json(marker, dict(status='completed', at=timestamp(),
                    checkpoint_sha256=digest(source_path), validation_sha256=digest(path)))
            frozen_rows.extend(dict(**r, fold_id=fold, source_family=source, seed=0,
                method=arm['id'], selection_split='validation') for r in local)
            val_hashes[str(path)] = digest(path)
            val_hashes[str(marker)] = digest(marker)
            del model
        for arm in base_screen_plan():
            model = exp.model(arm, 0)
            path = exp.fit(model, arm, 0)
            validation = path.parent / 'best_validation.csv'
            local = pd.read_csv(validation).to_dict('records')
            rows.extend(dict(**r, fold_id=fold, source_family=arm['base'], seed=0,
                method=arm['id'], location=arm['location'], rank=arm['rank'], dof=arm['dof'],
                selection_split='validation') for r in local)
            hashes[str(path)] = digest(path)
            val_hashes[str(validation)] = digest(validation)
            write_csv(root / 'aer_screen_runs.csv', rows)
            write_csv(root / 'aer_frozen_validation.csv', frozen_rows)
            write_json(root / 'AER_BASE_SCREEN_PROGRESS.json', dict(at=timestamp(),
                completed_fits=len(hashes), total_fits=78, fold=fold, method=arm['id'],
                fold_test_evaluations=0))
            del model
        del exp, original
        torch.cuda.empty_cache()
    decision = base_selection(pd.DataFrame(rows), pd.DataFrame(frozen_rows))
    for name in ('aer_screen_runs.csv', 'aer_frozen_validation.csv', 'AER_BASE_CPU_VERIFICATION_V2.json',
                 'AER_BASE_GPU_VERIFICATION.json', 'AER_EXECUTION_PROTOCOL.md'):
        val_hashes[str(root / name)] = digest(root / name)
    write_json(root / 'AER_BASE_SCREEN_SELECTION.json', dict(status='locked', at=timestamp(),
        **decision, artifact_hashes=val_hashes, checkpoint_hashes=hashes))
    write_json(root / 'AER_BASE_SCREEN_COMPLETED.json', dict(status='completed', at=timestamp(),
        fits=len(hashes), selection_sha256=digest(root / 'AER_BASE_SCREEN_SELECTION.json'),
        checkpoint_hashes=hashes, next_required='review registered component gate; implement only eligible combinations'))
    print('AER base screen complete; combination gate:', decision['combination_eligible'], flush=True)


if __name__ == '__main__':
    main()
