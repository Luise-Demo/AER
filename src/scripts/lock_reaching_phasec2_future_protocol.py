"""Freeze future-control decisions before any new LDF/F result exists."""
from pathlib import Path

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    destination = root / 'PART_C_PROTOCOL_LOCK.json'
    if destination.exists():
        verify_hashes(read_json(destination)['artifact_hashes'])
        return
    if any(root.glob('fold*/partC/**/best_checkpoint.pt')) or any((root / 'ldf_source').glob('**/best_checkpoint.pt')):
        raise RuntimeError('Future protocol must precede new future/source fits')
    config, _ = load_config('configs/reaching/phaseC2_part_c.yaml')
    assert config['phaseC1_partC']['teacher_state_weight'] == 0
    assert config['phaseC2_partC']['K_candidates'] == [2, 4, 8]
    assert config['phaseC2_partC']['cross_uses_main_K'] is True
    assert config['phaseC2_partC']['extra_context_seconds'] == [5, 15, 120]
    assert config['phaseC2']['optional_joint_refinement'] is False
    assert config['phaseC2']['optional_loco'] is False
    verify_hashes(read_json(root / 'PHASEC2_PROTOCOL_LOCK.json')['artifact_hashes'])
    resolved = root / 'resolved_part_c_config.json'
    write_json(resolved, config)
    files = [resolved, Path('configs/reaching/phaseC2_part_c.yaml').resolve(), Path(__file__).resolve()]
    files.extend(root / name for name in ('PART_C_EXECUTION_PROTOCOL.md', 'REQUEST.md',
        'PHASEC2_DESIGN_REVIEW.md', 'PHASEC2_STATISTICAL_PROTOCOL.md', 'PHASEC2_PROTOCOL_LOCK.json',
        'AER_BASE_REVIEW.md', 'AER_BASE_SCREEN_SELECTION.json'))
    write_json(destination, dict(status='locked', at=timestamp(),
        artifact_hashes={str(path): digest(path) for path in files},
        Part_A_and_base_AER_validation_already_observed=True,
        new_LDF_or_F_performance_observed=False,
        formal_future_execution_requires_actual_AER_selection=True,
        main_K_common_between_F_and_direct=True, oracle_teacher_weight=0,
        historical_M6_source_latent_loss_unchanged=True, secondary_contexts=[5, 15, 120]))
    print('Future protocol locked before new LDF/F results; formal execution still awaits AER selection', flush=True)


if __name__ == '__main__':
    main()
