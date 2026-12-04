"""Run bounded CPU implementation checks before any Phase C.1 GPU campaign."""
from __future__ import annotations

import datetime as dt
import argparse
from src.body.utils import artifact_json as json
from pathlib import Path
import sys
import unittest

from src.body.data.reaching_phasec import digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='CPU_VERIFICATION.json')
    args = parser.parse_args()
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    target = root / args.output
    if target.exists():
        raise FileExistsError('Preserve the prior verification; use a versioned record for new code')
    suite = unittest.defaultTestLoader.discover('tests', pattern='test_reaching_phasec1.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    files = [Path('tests/test_reaching_phasec1.py'), Path('configs/reaching/phaseC1_encoder_adapter.yaml'),
        Path('src/body/data/reaching_phasec1.py'), Path('src/body/models/reaching_phasec1_gru.py'),
        Path('src/body/trainers/reaching_phasec1.py'),
        Path('src/body/trainers/run_reaching_phasec1_part_a.py')]
    record = dict(status='passed' if result.wasSuccessful() else 'failed',
        at=dt.datetime.now(dt.timezone.utc).isoformat(), tests_run=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), device='cpu',
        files_sha256={str(p.resolve()): digest(p) for p in files})
    with target.open('x') as handle:
        json.dump(record, handle, indent=2)
    print(json.dumps(record, indent=2), flush=True)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == '__main__':
    main()
