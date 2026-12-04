"""Hash the tested final-transfer implementation without opening reserved data."""
from pathlib import Path
import unittest
from src.body.data.reaching_phasec import digest, write_json
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('tests.test_reaching_phasec1_final_transfer'))
    if not result.wasSuccessful() or result.testsRun != 3:
        raise RuntimeError('All final-transfer access contracts must pass')
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    files = [Path('src/body/evaluation/run_reaching_phasec1_final_transfer.py').resolve(),
             Path('tests/test_reaching_phasec1_final_transfer.py').resolve(), Path(__file__).resolve(),
             root / 'FINAL_EVALUATION_PROTOCOL.md']
    path = root / 'FINAL_TRANSFER_CPU_VERIFICATION.v1.json'
    if path.exists():
        raise FileExistsError('Preserve prior verification')
    write_json(path, dict(status='passed', at=timestamp(), tests_run=3,
        reserved_behavior_arrays_used=False, artifact_hashes={str(p): digest(p) for p in files}))


if __name__ == '__main__':
    main()
