"""Create a hash-locked Part B command for the unchanged GPU idle waiter."""
from __future__ import annotations

import argparse
import ast
from src.body.utils import artifact_json as json
from pathlib import Path
import subprocess

from src.body.data.reaching_phasec import digest, read_json
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--verification', default='CPU_ENCODER_VERIFICATION.v1.json')
    parser.add_argument('--queue-name', default='partB_training_v1')
    args = parser.parse_args()
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    proof = read_json(root / args.verification)
    if proof['status'] != 'passed' or proof['tests_run'] != 9:
        raise RuntimeError('Nine E contract tests must pass')
    hashes = dict(proof['artifact_hashes'])
    hashes.update(read_json(root / 'queues/partA/FORMAL_RUN_READY.json')['artifact_hashes'])
    hashes[str(root / args.verification)] = digest(root / args.verification)
    for path, expected in hashes.items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f'Verified E dependency changed: {path}')
        if path.endswith('.py'):
            ast.parse(Path(path).read_text(), filename=path)
    subprocess.run(['bash', '-n', 'src/scripts/run_reaching_phasec1_part_b.sh'], check=True)
    if Path(args.queue_name).name != args.queue_name:
        raise ValueError('Queue name must be one path component')
    queue = root / 'queues' / args.queue_name
    queue.mkdir(parents=True, exist_ok=True)
    ready = dict(tests_passed=True, cwd=str(Path.cwd().resolve()), artifact_hashes=hashes,
        command=['bash', str(Path('src/scripts/run_reaching_phasec1_part_b.sh').resolve()), args.verification],
        created_at=timestamp(), scope='72-arm E seed-0 screen across three folds, plus three finalists seeds 1/2; '
        'representation/decoder diagnostics, final E lock, Part C and final evaluations remain required',
        idle_poll_seconds=1800, progress_poll_seconds=1200)
    with (queue / 'FORMAL_RUN_READY.json').open('x') as handle:
        json.dump(ready, handle, indent=2)
    print(json.dumps(dict(status='armed', queue=str(queue), hashes=len(hashes)), indent=2))


if __name__ == '__main__':
    main()
