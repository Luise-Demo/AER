"""Verify frozen-E flow integration before arming its dependent GPU campaign."""
from __future__ import annotations
import argparse
from pathlib import Path
import unittest
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.models.reaching_phasec1_flow import ContextFlowAdapter, behavior_loss, normalized_function_loss
from src.body.trainers.reaching_phasec1_contextf import FlowAdaptationExperiment
from src.body.models.reaching_context_adaptation import predict_flow
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


FILES = ['src/body/trainers/reaching_phasec1_contextf.py', 'src/body/trainers/reaching_phasec1_flow_gru.py',
    'src/body/trainers/run_reaching_phasec1_contextf.py', 'src/scripts/verify_reaching_phasec1_contextf.py',
    'src/scripts/run_reaching_phasec1_contextf.sh', 'tests/test_reaching_phasec1_contextf.py']


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--proof', default='CPU_CONTEXT_F_VERIFICATION.v1.json')
    args = parser.parse_args()
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    if not args.gpu:
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(
            ['tests.test_reaching_phasec1_flow', 'tests.test_reaching_phasec1_contextf']))
        if not result.wasSuccessful() or result.testsRun != 11:
            raise RuntimeError('All eleven Context-F contracts must pass')
        hashes = dict(read_json(root / 'CPU_F_BASIS_VERIFICATION.v2.json')['artifact_hashes'])
        verify_hashes(hashes)
        for path in [*[Path(p).resolve() for p in FILES], root / 'PART_C_GRU_COMPARISON_PROTOCOL.md']:
            hashes[str(path)] = digest(path)
        path = root / args.proof
        if path.exists():
            raise FileExistsError('Preserve previous proof; use a new version')
        write_json(path, dict(status='passed', at=timestamp(), tests_run=11, artifact_hashes=hashes))
        print(f'Context-F CPU verification passed: {path}', flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    config, _ = load_config('configs/reaching/phaseC1_part_c.yaml')
    torch.set_num_threads(4)
    results = []
    for track in ('main', 'cross'):
        exp = FlowAdaptationExperiment(config, 'fold1', 0, track, torch.device('cuda'))
        sid = exp.access.sessions('train')[0]
        cases = exp.training_cases()
        case = cases[sid, 30, 0]
        frozen = {k: v.clone() for k, v in exp.encoder.state_dict().items()}
        for kind in ('context', 'shared', 'gate'):
            model = ContextFlowAdapter(exp.basis, track, kind).to(exp.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            optimizer.zero_grad(set_to_none=True)
            gate, a = model.infer(case, exp.reference_chunks)
            predicted = exp.encoder.base.velocity_decoder(predict_flow(
                model.flow(exp.encoder.base.dynamics, gate, a), case['z'], exp.horizons))
            loss = behavior_loss(predicted, case['y'], track) + .1*normalized_function_loss(
                model.basis, gate, a, exp.bank[:128], exp.targets[sid][:128], exp.function_scale)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise FloatingPointError('Actual-data Context-F smoke diverged')
            optimizer.step()
            if any(p.grad is not None for p in exp.encoder.parameters()):
                raise AssertionError('Frozen E/F0/D0 got gradients')
            results.append(dict(track=track, kind=kind, loss=float(loss.detach()), gradients_finite=True))
        if not all(torch.equal(v, exp.encoder.state_dict()[k]) for k, v in frozen.items()):
            raise AssertionError('Frozen E/F0/D0 changed')
        del exp, cases
        torch.cuda.empty_cache()
    write_json(root / 'smoke/CONTEXT_F_GPU_VERIFICATION.v1.json', dict(status='passed', at=timestamp(), results=results))
    print('Actual-data Context-F CUDA smoke passed', flush=True)


if __name__ == '__main__':
    main()
