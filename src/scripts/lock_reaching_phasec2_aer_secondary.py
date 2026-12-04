"""Timestamp the additional mechanism families before the first AER GPU command."""
from pathlib import Path
from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    target = root / 'AER_SECONDARY_STATISTICAL_LOCK.json'
    protocol = root / 'AER_SECONDARY_STATISTICAL_PROTOCOL.md'
    if target.exists():
        assert read_json(target)['protocol_sha256'] == digest(protocol)
        return
    if (root / 'queues/aer_base_screen_v1/formal.log').exists():
        raise RuntimeError('The additional statistical protocol must precede the first AER GPU command')
    write_json(target, dict(status='locked_before_first_AER_GPU_command', at=timestamp(),
        protocol=str(protocol), protocol_sha256=digest(protocol), location_family_size=32,
        shared_code_family_size=12, primary_families_unchanged=True,
        base_ready_sha256=digest(root / 'queues/aer_base_screen_v1/FORMAL_RUN_READY.json')))
    print('Additional AER mechanism families locked before the first GPU command', flush=True)


if __name__ == '__main__':
    main()
