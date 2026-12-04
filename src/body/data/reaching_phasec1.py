"""Development-only rolling folds and explicit Phase C.1 access provenance."""
from __future__ import annotations

import csv
import datetime as dt
from src.body.utils import artifact_json as json
from pathlib import Path
from typing import Any

from src.body.data.reaching_phasec import digest, read_json, write_csv, write_json


def rolling_folds(rows: list[dict[str, str]], folds: int = 3,
                  validation_dates: int = 2, test_dates: int = 3) -> list[dict[str, Any]]:
    """Date-only expanding origins; never split sessions from the same date."""
    eligible = [r for r in rows if r['role'] in ('meta_train', 'meta_val')]
    dates = sorted({r['date'] for r in eligible})
    if len(dates) < folds * test_dates + validation_dates + 3:
        raise ValueError('Insufficient date groups for the requested rolling folds')
    result = []
    for fold in range(folds):
        test_start = len(dates) - (folds - fold) * test_dates
        val_start = test_start - validation_dates
        local = []
        for row in rows:
            old_role = row['role']
            if old_role == 'source':
                role = 'source'
            elif old_role == 'meta_test':
                role = 'retrospective_reserved'
            elif old_role == 'excluded':
                role = 'excluded'
            else:
                rank = dates.index(row['date'])
                role = ('train' if rank < val_start else 'validation' if rank < test_start
                        else 'fold_test' if rank < test_start + test_dates else 'unused_future')
            local.append(dict(fold_id=f'fold{fold + 1}', session_id=row['session_id'],
                              date=row['date'], old_phaseC_role=old_role, role=role,
                              selection_scope='development_only_date_rank_boundaries'))
        for earlier, later in (('train', 'validation'), ('validation', 'fold_test')):
            if max(r['date'] for r in local if r['role'] == earlier) >= min(
                    r['date'] for r in local if r['role'] == later):
                raise AssertionError('Rolling date order violated')
        if sum(r['role'] == 'fold_test' for r in local) < 3:
            raise ValueError('Each fold-test requires at least three sessions')
        result.extend(local)
    return result


class DevelopmentAccess:
    """Log every access with time; exposed retrospective labels need a real lock."""
    ALLOWED = {
        'reference': {'source'}, 'training': {'train'},
        'source_training': {'source'}, 'checkpoint_selection': {'validation'},
        'architecture_selection': {'fold_test'}, 'basis': {'source', 'train'},
        'development_diagnostic': {'source', 'train', 'validation', 'fold_test'},
        'historical_knockout': {'source', 'train', 'validation', 'fold_test', 'unused_future'},
        'retrospective_evaluation': {'retrospective_reserved'},
    }

    def __init__(self, root: Path, fold: str) -> None:
        self.root, self.fold = root, fold
        with (root / 'phaseC1_development_folds.csv').open() as handle:
            self.rows = [r for r in csv.DictReader(handle) if r['fold_id'] == fold]
        if not self.rows:
            raise ValueError(f'Unknown fold {fold}')
        self.roles = {r['session_id']: r['role'] for r in self.rows}
        self.log = root / 'session_access.jsonl'

    def sessions(self, role: str) -> list[str]:
        return [r['session_id'] for r in self.rows if r['role'] == role]

    def check(self, session: str, purpose: str) -> None:
        role = self.roles[session]
        if role not in self.ALLOWED.get(purpose, set()):
            raise PermissionError(f'{self.fold}: {purpose} forbidden for {session} ({role})')
        lock_hash = None
        if role == 'retrospective_reserved':
            path = self.root / 'RETROSPECTIVE_MODEL_LOCK.json'
            lock = read_json(path)
            if lock.get('status') != 'locked' or not lock.get('artifact_hashes'):
                raise PermissionError('A completed design/model lock is required')
            for filename, expected in lock['artifact_hashes'].items():
                if digest(Path(filename)) != expected:
                    raise PermissionError(f'Retrospective lock changed: {filename}')
            lock_hash = digest(path)
        with self.log.open('a') as handle:
            handle.write(json.dumps(dict(at=dt.datetime.now(dt.timezone.utc).isoformat(),
                fold_id=self.fold, session_id=session, role=role, purpose=purpose,
                retrospective_lock_sha256=lock_hash)) + '\n')


def prepare_folds(old_root: Path, root: Path, spec: dict) -> list[dict]:
    with (old_root / 'phaseC_session_split.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    result = rolling_folds(rows, spec['rolling_folds'], spec['validation_date_blocks'],
                           spec['fold_test_date_blocks'])
    target = root / 'phaseC1_development_folds.csv'
    if target.exists():
        with target.open() as handle:
            existing = list(csv.DictReader(handle))
        if existing != [{k: str(v) for k, v in r.items()} for r in result]:
            raise ValueError('Refuse to change established rolling folds')
    else:
        write_csv(target, result)
    return result
