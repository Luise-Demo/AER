"""Verify actual joint-training exposure and the amended checkpoint identities."""
import json
from collections import Counter
from pathlib import Path

from src.body.data.reaching_aer_benchmark.contracts import digest, timestamp, write_json


def audit_joint_training(root: Path):
    registered = json.loads((root/'manifests/joint_context_training_identities.json').read_text())
    rows = {r['session']: r for r in json.loads((root/'manifests/data_qc.json').read_text())}
    cfg = json.loads((root/'protocol/base.resolved.json').read_text())
    lock_sha = digest(root/'locks/JOINT_CONTEXT_TRAINING_LOCK.json')
    results = []
    for job_id, entry in registered['jobs'].items():
        job = entry['registered_job']
        task = root/'runs/core'/job_id
        for stage in ('base', 'aer'):
            complete = json.loads((task/stage/'complete.json').read_text())
            contract = complete['contract']
            if (contract['effective_training_identity'] != entry['effective_training_identity'] or
                    contract['technical_training_lock_sha256'] != lock_sha or contract['job'] != job or
                    complete['checkpoint_sha256'] != digest(task/stage/'best.pt')):
                raise PermissionError('Amended joint checkpoint identity mismatch: ' + job_id)
        updates = cfg['training']['adapter_updates'] * job['update_multiplier']
        unique = {}
        attempts = 0
        for line in (task/'aer_sampling.jsonl').read_text().splitlines():
            row = json.loads(line)
            attempts += 1
            step = row['step']
            if step in unique and unique[step] != row:
                raise PermissionError('Joint resumed step changed its sampled exposure')
            unique[step] = row
        if set(unique) != set(range(updates)):
            raise AssertionError('Joint effective update coverage is incomplete')
        counts = Counter()
        for step, row in unique.items():
            animal = rows[row['session']]['animal']
            if (row['session'] not in job['train'] or animal != ('indy', 'loco')[step % 2] or
                    row['training_context_seconds'] != (30, 60)[(step // 2) % 2]):
                raise AssertionError('Joint animal/context schedule mismatch')
            counts[animal, row['training_context_seconds']] += 1
        if len(counts) != 4 or set(counts.values()) != {updates // 4}:
            raise AssertionError('Unequal per-animal context exposure')
        results.append(dict(job_id=job_id, effective_training_identity=entry['effective_training_identity'],
                            effective_adapter_updates=updates, attempted_adapter_updates=attempts,
                            per_animal_context_updates={a+'_'+str(s): n for (a, s), n in sorted(counts.items())}))
    report = dict(status='passed', jobs=results, joint_jobs=len(results),
                  supplemental_training_lock_sha256=lock_sha)
    path = root/'runs/joint_context_training_audit.json'
    if path.exists():
        old = json.loads(path.read_text())
        if {k: v for k, v in old.items() if k != 'at_utc'} != report:
            raise PermissionError('Previously audited joint-training exposure changed')
    else:
        write_json(path, dict(report, at_utc=timestamp()), exclusive=True)
    return report
