"""Run Phase C invariants and reused reaching regressions without new dependencies."""
from pathlib import Path
import sys
import runpy
import unittest

import hashlib
import datetime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.body.utils import artifact_json as json
paths = [ROOT / 'tests' / name for name in (
    'test_reaching_phasec.py', 'test_odoherty_reaching.py', 'test_reaching_models_metrics.py',
    'test_reaching_consistency_attribution.py', 'test_indy_phaseB.py',
    'test_reaching_dynamics_controls.py', 'test_reaching_drift_metrics.py')]
suite = unittest.TestSuite()
source_paths = list((ROOT / 'src/body/trainers').glob('*reaching_phasec*.py'))
source_paths += list((ROOT / 'src/body/evaluation').glob('*reaching_phasec*.py'))
source_paths += [ROOT / p for p in ('src/body/data/reaching_phasec.py',
    'src/body/models/reaching_context_adaptation.py', 'src/body/data/odoherty_reaching.py',
    'src/body/models/reaching_decoders.py', 'src/scripts/run_reaching_phasec_formal.sh',
    'configs/reaching/phaseC_context_adaptation.yaml')]
source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
for path in paths:
    values = runpy.run_path(str(path), run_name='phasec_test_collection')
    for name, function in sorted(values.items()):
        if name.startswith('test_') and callable(function):
            suite.addTest(unittest.FunctionTestCase(function, description=f'{path.name}::{name}'))
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha for p, sha in source_hashes.items()), 'Source changed during verification'
output = ROOT / 'outputs/reaching/phaseC/cpu_verification.json'
output.write_text(json.dumps(dict(status='passed' if result.wasSuccessful() else 'failed',
                                 tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                                 device='cpu', formal_experiment=False,
                                 completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                 tested_source_hashes=source_hashes,
                                 test_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}), indent=2))
sys.exit(0 if result.wasSuccessful() else 1)
