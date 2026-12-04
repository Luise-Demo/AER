"""CPU evidence/contract audit, followed by an actual-data CUDA smoke at launch."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import unittest
import numpy as np
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, write_json
from src.body.models.reaching_context_adaptation import FunctionBasis, predict_flow
from src.body.models.reaching_phasec1_flow import oracle_loss, normalized_function_loss
from src.body.trainers.reaching_phasec1_basis import require_e_lock, FlowBasisExperiment
from src.body.trainers.reaching_phasec1 import timestamp


FILES = ['configs/reaching/phaseC1_part_c.yaml', 'src/body/models/reaching_phasec1_flow.py',
    'src/body/trainers/reaching_phasec1_basis.py', 'src/body/trainers/run_reaching_phasec1_basis.py',
    'src/scripts/verify_reaching_phasec1_basis.py', 'src/scripts/run_reaching_phasec1_basis.sh',
    'tests/test_reaching_phasec1_flow.py']


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--proof', default='CPU_F_BASIS_VERIFICATION.v1.json')
    args = parser.parse_args()
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    config, _ = load_config('configs/reaching/phaseC1_part_c.yaml')
    if not args.gpu:
        suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_reaching_phasec1_flow')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful() or result.testsRun != 7:
            raise RuntimeError('All seven flow contracts must pass')
        lock = require_e_lock(root)
        hashes = dict(lock['artifact_hashes'])
        hashes.update(lock['checkpoint_hashes'])
        for p in [*[Path(name).resolve() for name in FILES], root / 'E_ADAPTER_V2_SELECTION.json',
                  root / 'PART_B_REVIEW.md', root / 'PART_C_EXECUTION_PROTOCOL.md']:
            hashes[str(p)] = digest(p)
        path = root / args.proof
        if path.exists():
            raise FileExistsError('Preserve previous CPU proof; use a new version')
        write_json(path, dict(status='passed', at=timestamp(), tests_run=7, artifact_hashes=hashes))
        print(f'CPU F basis verification passed: {path}', flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA smoke requires GPU')
    torch.set_num_threads(4)
    results = []
    for track in ('main', 'cross'):
        exp = FlowBasisExperiment(config, 'fold1', 0, track, torch.device('cuda'))
        sid = exp.access.sessions('train')[0]
        arrays = exp.oracle_arrays(sid, 'basis')
        batch = {k: v[:32] for k, v in arrays['train'].items()}
        frozen = {k: v.clone() for k, v in exp.encoder.state_dict().items()}
        flow = copy.deepcopy(exp.encoder.base.dynamics).requires_grad_(True)
        optimizer = torch.optim.AdamW(flow.parameters(), lr=.001)
        losses = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = oracle_loss(flow, exp.encoder.base.velocity_decoder, batch, track)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite actual-data oracle smoke')
            optimizer.step(); losses.append(float(loss.detach()))
        if any(p.grad is not None for p in exp.encoder.parameters()):
            raise AssertionError('Frozen model received gradients')
        if not all(torch.equal(value, exp.encoder.state_dict()[key]) for key, value in frozen.items()):
            raise AssertionError('Frozen E changed')
        with torch.no_grad():
            z = batch['z']
            torch.testing.assert_close(predict_flow(flow, z, [0])[:, 0], z, rtol=0, atol=0)
            shifts = torch.stack([((i+1)/10)*(flow(z)-exp.encoder.base.dynamics(z)) for i in range(9)])
            basis, _, _ = FunctionBasis.fit(z, shifts, 2)
        coefficients = torch.zeros(2, device='cuda', requires_grad=True)
        normalized_function_loss(basis, z.new_tensor(1.), coefficients, z, shifts[0], z.new_tensor(.01)).backward()
        if not torch.isfinite(coefficients.grad).all():
            raise AssertionError('Callable basis gradient is nonfinite')
        results.append(dict(track=track, sid=sid, losses=losses, frozen_source=True,
                            h0_identity_exact=True, horizons_ms=[h*4 for h in exp.horizons]))
        del exp, flow
        torch.cuda.empty_cache()
    write_json(root / 'smoke/F_BASIS_GPU_VERIFICATION.v1.json', dict(status='passed', at=timestamp(),
        device=torch.cuda.get_device_name(), cases=results))
    print('Actual-data CUDA F oracle and callable-basis smoke passed', flush=True)


if __name__ == '__main__':
    main()
