"""Lock tested followup selection and complete diagnostic families before AER test access."""
from pathlib import Path
import unittest
from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('tests.test_reaching_phasec2_aer_plan'))
    if not result.wasSuccessful() or result.testsRun != 3:
        raise RuntimeError('Followup selection tests must pass')
    files = [Path('src/body/evaluation/reaching_phasec2_aer_plan.py').resolve(),
             Path('tests/test_reaching_phasec2_aer_plan.py').resolve(), Path(__file__).resolve(),
             root / 'AER_REPRESENTATION_STATISTICAL_PLAN.md', root / 'AER_SECONDARY_STATISTICAL_PROTOCOL.md',
             root / 'AER_SECONDARY_STATISTICAL_LOCK.json', root / 'PART_A_REVIEW.md']
    hashes = {str(p): digest(p) for p in files}
    proof = root / 'AER_FOLLOWUP_PLAN_CPU_VERIFICATION.json'
    if proof.exists():
        assert read_json(proof)['artifact_hashes'] == hashes
        return
    if any(root.glob('fold*/partB/evaluations_current/*/seed*/*.json')):
        raise RuntimeError('This plan must be fixed before AER fold-test prediction')
    write_json(proof, dict(status='passed', at=timestamp(), tests_run=3, artifact_hashes=hashes,
        AER_fold_test_predictions_exist=False, Part_A_E1_diagnostics_already_observed=True,
        diagnostic_family_sizes=dict(geometry=16, current_source_probe=8, representation_shape=24),
        future_and_primary_current_statistical_families_unchanged=True))
    print('Followup plan and complete diagnostic families verified before AER fold-test access', flush=True)


if __name__ == '__main__':
    main()
