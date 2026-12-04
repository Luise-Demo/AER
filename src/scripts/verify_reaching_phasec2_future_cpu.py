"""CPU-only future preflight; sealing additionally requires the real AER review."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import unittest

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    modules = ['tests.test_reaching_phasec2_future_models', 'tests.test_reaching_phasec2_ldf_source',
        'tests.test_reaching_phasec2_future_selection', 'tests.test_reaching_phasec2_future_training_contract',
        'tests.test_reaching_phasec2_future_statistics', 'tests.test_reaching_phasec2_future_audit']
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromName(name) for name in modules))
    if not result.wasSuccessful() or result.testsRun != 13:
        raise RuntimeError('All13 future preflight tests must pass')
    components = [
        'src.body.models.reaching_phasec2_future',
        'src.body.trainers.reaching_phasec2_ldf_source',
        'src.body.trainers.reaching_phasec2_ldf_adapter',
        'src.body.trainers.reaching_phasec2_future_basis',
        'src.body.trainers.reaching_phasec2_future_adaptation',
        'src.body.trainers.reaching_phasec2_future_gpu_contract',
        'src.body.trainers.run_reaching_phasec2_future',
        'src.body.evaluation.reaching_phasec2_frozen_future',
        'src.body.evaluation.reaching_phasec2_future_benchmark',
        'src.body.evaluation.reaching_phasec2_future_costs',
        'src.body.evaluation.reaching_phasec2_future_selection',
        'src.body.evaluation.reaching_phasec2_future_statistics',
        'src.body.evaluation.report_reaching_phasec2_future',
        'src.scripts.audit_reaching_phasec2_future',
        'src.scripts.run_reaching_phasec2_final_evaluations',
        'src.scripts.audit_reaching_phasec2_final_evaluations',
        'src.scripts.arm_reaching_phasec2_future',
        'src.scripts.watch_reaching_phasec2_future',
    ]
    files = [Path(__file__).resolve()]
    for name in components+modules:
        module = importlib.import_module(name)
        files.append(Path(module.__file__).resolve())
    for name in ('PART_C_PROTOCOL_LOCK.json', 'AER_EXTENDED_CPU_VERIFICATION.json'):
        record = read_json(root / name)
        verify_hashes(record['artifact_hashes'])
        files.append(root / name)
    if args.seal:
        for name in ('AER_SELECTION.json', 'AER_READY_FOR_REVIEW.json', 'PART_B_REPORT_COMPLETED.json', 'PART_B_REVIEW.md',
                     'ROLLING_SELECTION_SCOPE_AUDIT.json', 'ROLLING_SELECTION_SCOPE.md', 'F_GATE_INTERPRETATION.md'):
            path = root / name
            if not path.exists():
                raise PermissionError(f'Complete actual current-stage results/review before sealing: {name}')
            files.append(path)
        selection = read_json(root / 'AER_SELECTION.json')
        assert selection['status'] == 'locked' and selection['selection_horizon_ms'] == 0
        verify_hashes(selection['artifact_hashes']); verify_hashes(selection['checkpoint_hashes'])
    record = dict(status='passed', at=timestamp(), tests_run=result.testsRun, imported_components=len(components),
        artifact_hashes={str(path): digest(path) for path in files},
        real_AER_review_required_for_seal=True, sealed=args.seal, formal_future_data_used=False)
    destination = root / ('FUTURE_CPU_VERIFICATION.json' if args.seal else 'FUTURE_PREPARATION_CHECK.json')
    if destination.exists() and args.seal:
        assert read_json(destination)['artifact_hashes'] == record['artifact_hashes']
    else:
        write_json(destination, record)
    print(f'Future CPU preflight passed; sealed={args.seal}; no formal future fit launched', flush=True)


if __name__ == '__main__':
    main()
