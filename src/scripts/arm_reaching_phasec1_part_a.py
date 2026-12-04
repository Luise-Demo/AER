"""Seal the reviewed Part A command for the existing 30-minute GPU waiter."""
from __future__ import annotations

import ast
import argparse
import datetime as dt
from src.body.utils import artifact_json as json
from pathlib import Path
import subprocess

from src.body.data.reaching_phasec import digest, read_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--verification', default='CPU_VERIFICATION.json')
    args = parser.parse_args()
    work = Path.cwd().resolve()
    root = work / 'outputs/reaching/phaseC1_encoder_adapter'
    queue = root / 'queues/partA'
    verification = read_json(root / args.verification)
    if verification['status'] != 'passed' or verification['tests_run'] != 9:
        raise RuntimeError('CPU semantic checks must pass before arming')
    hashes = dict(verification['files_sha256'])
    audit = read_json(root / 'context_gru_module_map.json')
    hashes.update(audit['checkpoint_hashes'])
    for name, expected in hashes.items():
        if digest(Path(name)) != expected:
            raise RuntimeError(f'Verified artifact changed: {name}')
    extras = [
        'src/scripts/verify_reaching_phasec1_gpu.py', 'src/scripts/run_reaching_phasec1_part_a.sh',
        'src/scripts/wait_phasec_gpu.py', 'src/body/data/odoherty_reaching.py',
        'src/body/models/reaching_context_adaptation.py', 'src/body/models/reaching_decoders.py',
        'src/body/trainers/reaching.py', 'src/body/trainers/reaching_dynamics.py',
        'src/body/trainers/reaching_phasec.py', 'src/body/data/reaching_phasec.py',
        'outputs/reaching/phaseC/provenance_audit.json', 'outputs/reaching/phaseC/phaseC_reference_context.npz',
        'outputs/reaching/phaseC1_encoder_adapter/context_gru_module_map.json',
        'outputs/reaching/phaseC1_encoder_adapter/phaseC1_development_folds.csv',
        'outputs/reaching/phaseC1_encoder_adapter/' + args.verification,
        'outputs/reaching/phaseC1_encoder_adapter/PHASEC1_DESIGN_REVIEW.md',
    ]
    for name in extras:
        path = work / name
        hashes[str(path)] = digest(path)
    for filename in hashes:
        if filename.endswith('.py'):
            ast.parse(Path(filename).read_text(), filename=filename)
    subprocess.run(['bash', '-n', str(work / 'src/scripts/run_reaching_phasec1_part_a.sh')], check=True)
    # Import the campaign definition too; this must not start any training.
    from src.body.trainers.run_reaching_phasec1_part_a import model_plan
    plan = model_plan()
    if len(plan) != 17 or len({arm['id'] for arm in plan}) != 17:
        raise RuntimeError('Incomplete or duplicate Part A training conditions')
    result = dict(tests_passed=True, artifact_hashes=hashes, cwd=str(work),
        command=['bash', str(work / 'src/scripts/run_reaching_phasec1_part_a.sh')],
        scope='Part A GPU smoke, historical knockout and 153 development-fold adapter fits; '
              'diagnostics, Part A report, Part B and Part C remain required',
        created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        idle_poll_seconds=1800, runtime_progress_poll_seconds=600)
    path = queue / 'FORMAL_RUN_READY.json'
    with path.open('x') as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(dict(status='armed', path=str(path), artifacts=len(hashes),
                         adapter_conditions=len(plan), fold_seed_fits=len(plan)*9), indent=2))


if __name__ == '__main__':
    main()
