"""Verify the isolated post-screen E diagnostics without touching a GPU."""
from __future__ import annotations

import argparse
from pathlib import Path
import unittest

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp


FILES = ['src/body/models/reaching_phasec1_readout.py',
    'src/body/evaluation/run_reaching_phasec1_decoder_diagnostics.py',
    'src/body/evaluation/run_reaching_phasec1_encoder_diagnostics.py',
    'src/body/evaluation/reaching_phasec1_encoder_costs.py',
    'src/body/evaluation/report_reaching_phasec1_part_b.py',
    'src/body/evaluation/run_reaching_phasec1_diagnostics.py',
    'src/body/evaluation/reaching_phasec1_probes.py',
    'src/body/evaluation/reaching_phasec1_costs.py',
    'src/body/evaluation/report_reaching_phasec1_part_a.py',
    'src/scripts/verify_reaching_phasec1_part_b_diagnostics.py',
    'src/scripts/watch_reaching_phasec1_part_b_diagnostics.py',
    'src/scripts/run_reaching_phasec1_part_b_diagnostics.sh',
    'tests/test_reaching_phasec1_readout.py', 'tests/test_reaching_phasec1_encoder_diagnostics.py',
    'configs/reaching/phaseC1_diagnostics.yaml',
    'outputs/reaching/phaseC1_encoder_adapter/PART_B_DIAGNOSTIC_PROTOCOL.md']


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--proof', default='CPU_E_DIAGNOSTIC_VERIFICATION.v1.json')
    args = parser.parse_args()
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        'tests.test_reaching_phasec1_readout', 'tests.test_reaching_phasec1_encoder_diagnostics'])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun != 8:
        raise RuntimeError('All eight E diagnostic contracts must pass')
    hashes = dict(read_json(root / 'queues/partB_training_v1/FORMAL_RUN_READY.json')['artifact_hashes'])
    for path, expected in hashes.items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f'Running E training artifact changed: {path}')
    hashes.update({str(Path(p).resolve()): digest(Path(p)) for p in FILES})
    proof = root / args.proof
    if proof.exists():
        raise FileExistsError('Preserve previous diagnostic verification; use a new version')
    write_json(proof, dict(status='passed', tests_run=result.testsRun, at=timestamp(), artifact_hashes=hashes))
    print(f'E diagnostic verification completed: {proof}', flush=True)


if __name__ == '__main__':
    main()
