"""Persist CPU numerical verification of the isolated representation diagnostics."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import unittest

from src.body.data.reaching_phasec import digest, write_json
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',default='CPU_PROBE_VERIFICATION.json')
    args = parser.parse_args()
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    path = root/args.output
    if path.exists():
        raise FileExistsError('Use a new versioned verification filename')
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(
        'tests',pattern='test_reaching_phasec1_probes.py'))
    files = [Path('tests/test_reaching_phasec1_probes.py'),Path('configs/reaching/phaseC1_diagnostics.yaml'),
             Path('src/body/evaluation/reaching_phasec1_probes.py'),
             Path('src/body/evaluation/run_reaching_phasec1_diagnostics.py'),
             Path('src/body/evaluation/report_reaching_phasec1_part_a.py'),
             Path('src/body/evaluation/reaching_phasec1_costs.py'),
             Path('src/scripts/watch_reaching_phasec1_diagnostics.py')]
    write_json(path,dict(status='passed' if result.wasSuccessful() else 'failed',at=timestamp(),
        tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),device='cpu',
        artifact_hashes={str(p.resolve()):digest(p) for p in files}))
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == '__main__':
    main()
