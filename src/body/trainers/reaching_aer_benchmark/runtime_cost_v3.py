"""Use the sealed source scheduler with corrected descriptive cost accounting."""
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

from src.body.data.reaching_aer_benchmark.contracts import timestamp, verify_seal, write_json


def main():
    root = Path(sys.argv[sys.argv.index('--root') + 1])
    verify_seal(root/'locks/COST_ACCOUNTING_ANALYSIS_LOCK.json', 'analysis')
    from src.body.evaluation.reaching_aer_benchmark import costs
    from src.body.evaluation.reaching_aer_benchmark.cost_accounting_v2 import collect
    from .runtime_context_v2 import main as registered_scheduler
    # Replace only our derived-table collection boundary in the parent process.
    # Source fitting, target adaptation, predictions and statistical tests retain
    # their already sealed implementations.
    original = costs.collect
    costs.collect = collect
    try:
        registered_scheduler()
    finally:
        costs.collect = original


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--root' in sys.argv:
            root = Path(sys.argv[sys.argv.index('--root') + 1])
            path = root/'runs/postprocess_workers/aggregation/status.json'
            if path.exists():
                row = json.loads(path.read_text())
                if row['status'] == 'running':
                    elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(row['at_utc'])).total_seconds()
                    row.update(status='failed', exitcode=1, elapsed_s=elapsed, error=repr(error), at_utc=timestamp())
                    write_json(path, row)
            write_json(root/'runs/runtime_scheduler_status.json', dict(status='failed', error=repr(error), at_utc=timestamp()))
        raise
