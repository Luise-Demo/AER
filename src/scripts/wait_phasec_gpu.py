"""Poll every 30 minutes; launch once only after tests and a ready manifest."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import io
from src.body.utils import artifact_json as json
import os
from pathlib import Path
import subprocess
import time


def snapshot() -> list[dict]:
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total',
                                      '--format=csv,noheader,nounits'], text=True, timeout=30)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                    '--format=csv,noheader,nounits'], text=True, timeout=30)
    occupied = {r[0].strip() for r in csv.reader(io.StringIO(apps)) if r}
    records = []
    for row in csv.reader(io.StringIO(output)):
        index, uuid, name, util, used, total = [v.strip() for v in row]
        records.append(dict(index=int(index), uuid=uuid, name=name, utilization=int(util),
                            used_mb=int(used), total_mb=int(total), compute_process=uuid in occupied))
    return records


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs/reaching/phaseC')
    parser.add_argument('--first-query-at', required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'gpu_waiter.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    next_query = dt.datetime.fromisoformat(args.first_query_at).timestamp()
    state_path = root / 'gpu_waiter_state.json'
    while True:
        if time.time() < next_query:
            time.sleep(min(30, next_query - time.time()))
            continue
        now = time.time()
        state = dict(checked_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                     next_query_at=dt.datetime.fromtimestamp(now + 1800, dt.timezone.utc).isoformat())
        next_query = now + 1800
        try:
            state['gpus'] = snapshot()
            idle = [g for g in state['gpus'] if g['utilization'] <= 10 and g['used_mb'] <= 2048
                    and g['total_mb'] - g['used_mb'] >= 20000 and not g['compute_process']]
            ready_path = root / 'FORMAL_RUN_READY.json'
            state['status'] = 'waiting_for_gpu' if not idle else 'idle_waiting_for_verified_code'
            if idle and ready_path.exists():
                ready = json.loads(ready_path.read_text())
                for path, expected in ready['artifact_hashes'].items():
                    if sha(Path(path)) != expected:
                        raise RuntimeError(f'Launch readiness hash changed: {path}')
                if ready.get('tests_passed') is not True:
                    raise RuntimeError('Verified CPU tests required before formal launch')
                gpu = idle[0]
                state.update(status='running', selected_gpu=gpu)
                state_path.write_text(json.dumps(state, indent=2))
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=gpu['uuid'], OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           MPLCONFIGDIR='/tmp/phasec-mpl', PYTHONUNBUFFERED='1')
                with (root / 'formal.log').open('a') as handle:
                    result = subprocess.run(ready['command'], cwd=ready['cwd'], env=env,
                                            stdout=handle, stderr=subprocess.STDOUT)
                state.update(status='completed' if result.returncode == 0 else 'failed',
                             returncode=result.returncode,
                             finished_at=dt.datetime.now(dt.timezone.utc).isoformat())
                state_path.write_text(json.dumps(state, indent=2))
                return
        except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as exc:
            state.update(status='query_or_readiness_error', error=str(exc))
        state_path.write_text(json.dumps(state, indent=2))
        with (root / 'gpu_queries.jsonl').open('a') as handle:
            handle.write(json.dumps(state) + '\n')
        print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
