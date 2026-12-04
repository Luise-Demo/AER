"""Advance completed F training through extraction and deterministic main summaries.

The watcher uses filesystem events while training is active.  It never polls GPU
utilization itself; the existing extraction waiter performs the next permitted
availability query after the global 30-minute interval.
"""
from __future__ import annotations
import ctypes
import datetime as dt
import os
from pathlib import Path
import select
import subprocess
import sys
import time

from src.body.data.reaching_phasec import read_json, write_json
from src.body.data.reaching_phasec3 import configuration


def run_logged(command: list[str], log: Path, env: dict[str, str]) -> None:
    with log.open('a') as handle:
        subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def main() -> None:
    _, root = configuration()
    source_state = root/'queues'/'sources_F_parallel_v1'/'gpu_waiter_state.json'
    destination = root/'MAIN_STAGE_WATCHER.json'
    libc = ctypes.CDLL(None, use_errno=True)
    descriptor = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    mask = 0x00000008 | 0x00000080  # CLOSE_WRITE and MOVED_TO
    for directory in (root, source_state.parent):
        if descriptor < 0 or libc.inotify_add_watch(descriptor, os.fsencode(directory), mask) < 0:
            raise OSError(ctypes.get_errno(), 'Cannot watch F-stage completion events')
    first = True
    next_fallback = time.monotonic() + 3600
    while True:
        if not first:
            available, _, _ = select.select([descriptor], [], [], max(0, next_fallback-time.monotonic()))
            if available:
                events = os.read(descriptor, 1024*1024)
                if b'gpu_waiter_state.json' not in events and b'SOURCE_F_TRAINING_COMPLETE.json' not in events:
                    continue
            elif time.monotonic() >= next_fallback:
                next_fallback = time.monotonic() + 3600
        first = False
        if not source_state.exists():
            continue
        state = read_json(source_state)
        if state['status'] == 'failed':
            write_json(destination, dict(status='source_F_training_failed', source_state=state))
            return
        if state['status'] != 'completed':
            write_json(destination, dict(status='waiting_for_source_F_training',
                at=dt.datetime.now(dt.timezone.utc).isoformat(), progress_read_interval_seconds=3600))
            continue
        complete = read_json(root/'SOURCE_F_TRAINING_COMPLETE.json')
        assert complete['status'] == 'completed' and complete['fits'] == 72
        break

    from src.scripts.wait_reaching_phasec3_gpus import latest_query
    earliest = dt.datetime.fromtimestamp(latest_query(root)+1800, dt.timezone.utc)
    earliest = max(earliest, dt.datetime.now(dt.timezone.utc))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               MPLCONFIGDIR='/tmp/phasec3-mpl', PYTHONUNBUFFERED='1')
    run_logged([sys.executable, '-u', '-m', 'src.scripts.wait_phasec_gpu',
        '--root', str(root/'queues'/'extract_F_v1'), '--first-query-at', earliest.isoformat()],
        root/'logs'/'extract_F_waiter_v1.log', env)
    extraction = read_json(root/'queues'/'extract_F_v1'/'gpu_waiter_state.json')
    if extraction['status'] != 'completed':
        write_json(destination, dict(status='source_F_extraction_failed', extraction_state=extraction))
        return
    commands = [
        ([sys.executable, '-u', '-m', 'src.scripts.diagnose_reaching_phasec3_sources',
          '--family', 'F'], root/'logs'/'diagnose_F_v1.log'),
        ([sys.executable, '-u', '-m', 'src.scripts.summarize_reaching_phasec3_evidence',
          '--stage', 'main'], root/'logs'/'main_evidence_v1.log'),
        ([sys.executable, '-u', '-m', 'src.scripts.plot_reaching_phasec3',
          '--stage', 'flow'], root/'logs'/'main_plots_v1.log'),
    ]
    try:
        for command, log in commands:
            run_logged(command, log, env)
    except subprocess.CalledProcessError as error:
        write_json(destination, dict(status='main_artifact_generation_failed',
            returncode=error.returncode, command=error.cmd,
            at=dt.datetime.now(dt.timezone.utc).isoformat()))
        return
    write_json(destination, dict(status='ready_for_actual_main_review',
        at=dt.datetime.now(dt.timezone.utc).isoformat(), F_fits=72,
        extraction_status='completed', deterministic_summaries_completed=True,
        scientific_review_and_lock_created=False))


if __name__ == '__main__':
    main()
