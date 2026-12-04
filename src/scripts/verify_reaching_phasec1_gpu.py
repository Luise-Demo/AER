"""Four-query CUDA semantic smoke; runs only inside the idle-GPU launch queue."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

import copy
from pathlib import Path

import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.models.reaching_context_adaptation import ContextGRU
from src.body.models.reaching_phasec1_gru import RestrictedContextGRU, knockout
from src.body.trainers.reaching_phasec import restore, restore_rng
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment, timestamp


def main() -> None:
    config, _ = load_config('configs/reaching/phaseC1_encoder_adapter.yaml')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    exp = DevelopmentExperiment(config, 'fold1', torch.device('cuda:0'))
    output = exp.root / 'smoke'
    output.mkdir(exist_ok=True)
    target = output / 'GPU_VERIFICATION.json'
    if target.exists():
        raise FileExistsError('Do not overwrite the prior CUDA smoke record')
    data = exp.data(exp.access.sessions('train')[0], 'training')
    context, origins = exp.episode(data, 30, 20260909, 'random', 'train', 4,
                                   output / 'episode.npz', 4)
    x, _ = data.query('train', origins, exp.device)
    records = read_json(exp.root / 'context_gru_module_map.json')['records']
    comparisons = []
    for kind in ('gru_current', 'gru_future'):
        base = exp.base(0, kind)
        old = ContextGRU(copy.deepcopy(base), exp.audit['normalization'], 11, hidden=38).to(exp.device)
        model = RestrictedContextGRU(base, exp.audit['normalization'], 11).to(exp.device)
        record = next(r for r in records if r['seed'] == 0 and
                      (r['future_heads'] == 1) == (kind == 'gru_current'))
        restore(Path(record['context_checkpoint']), old, exp.device)
        model.load_state_dict(old.state_dict())
        old.eval(); model.eval()
        with torch.no_grad():
            p = model.infer(exp.reference, context)
            a, b = old(x[:, :100], p), model(x[:, :100], p)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            off = model(x[:, :100], knockout(p, 'both_off'))
            normalized = (x[:, :100] - model.calibration.source_mean) / model.calibration.source_std
            torch.testing.assert_close(off, base(normalized), rtol=1e-5, atol=1e-6)
            comparisons.append(dict(kind=kind, max_old_new_difference=float((a-b).abs().max())))
        model.train(); model.base.eval(); model.base.encoder.gru.train(True)
        p = model.infer(exp.reference, context)
        model(x[:, :100], p).square().mean().backward()
        assert all(v.grad is None for v in model.base.parameters())
        assert torch.isfinite(model.head[-1].weight.grad).all()
        assert float(model.head[-1].weight.grad.norm()) > 0
        del model, old, base
    rng_path = output / 'rng_checkpoint.pt'
    torch.save(dict(torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), rng_path)
    expected_cpu, expected_cuda = torch.randn(16), torch.randn(16, device=exp.device)
    restore_rng(load_checkpoint(rng_path, map_location=exp.device, weights_only=False), exp.device)
    assert torch.equal(expected_cpu, torch.randn(16))
    assert torch.equal(expected_cuda, torch.randn(16, device=exp.device))
    write_json(target, dict(status='passed', at=timestamp(), device='cuda:0',
        gpu=torch.cuda.get_device_name(), real_queries=4, comparisons=comparisons,
        source_checkpoint_frozen=True, rng_checkpoint_roundtrip=True,
        episode_sha256=digest(output / 'episode.npz'), verifier_sha256=digest(Path(__file__))))
    print('Phase C.1 CUDA smoke passed: old/new predictions, knockout identity, frozen source and RNG.', flush=True)


if __name__ == '__main__':
    main()
