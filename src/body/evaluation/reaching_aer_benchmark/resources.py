"""Bounded CPU wall-time accounting, with one record per occupied worker."""
from __future__ import annotations
from datetime import datetime,timezone
import json
from pathlib import Path


def usage(root:Path):
    patterns=['runs/core/*/status.json','runs/external/*/fit_status.json',
              'runs/external/*/predict_status.json','runs/postprocess_workers/*/status.json']
    seconds=0.;running=0;records=0
    for pattern in patterns:
        for path in root.glob(pattern):
            row=json.loads(path.read_text());records+=1
            if row['status']=='running':
                running+=1
                seconds+=max(0.,(datetime.now(timezone.utc)-datetime.fromisoformat(row['at_utc'])).total_seconds())
            else:
                seconds+=row.get('elapsed_s',row.get('seconds',0.))
    return dict(worker_hours=seconds/3600,running_workers=running,worker_records=records)


def guard(root:Path):
    contract=json.loads((root/'protocol/CPU_RESOURCE_CONTRACT.json').read_text())
    measured=usage(root)
    # Reserve sufficient capacity for all already running tasks to finish. This
    # is an admission gate, never an abrupt termination of unrelated processes.
    reserve=(measured['running_workers']+1)*contract['maximum_job_reserve_hours']
    if measured['worker_hours']+reserve>contract['maximum_formal_worker_hours']:
        raise RuntimeError('Registered CPU admission ceiling reached; no new scientific job admitted')
    return measured
