"""Reproducible initialization, QC, split manifests, and external source inventory."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

from src.body.data.reaching_aer_benchmark.contracts import (
    digest, five_folds, load_config, seal, timestamp, verify_seal, write_json)
from src.body.data.reaching_aer_benchmark.io import inventory

PROJECT = Path(__file__).resolve().parents[4]


def initialize() -> Path:
    name = 'aer_cross_animal_benchmark_20261012'
    root = PROJECT/'outputs/reaching'/name
    if root.exists():
        root = root.with_name(name+'_'+timestamp().replace(':', '').replace('.', '_'))
    root.mkdir(parents=True, exist_ok=False)
    for name in ('protocol', 'manifests', 'locks', 'cache', 'runs', 'predictions', 'scores', 'tables', 'figures', 'report'):
        (root/name).mkdir()
    config_root = PROJECT/'configs/reaching/aer_benchmark'
    shutil.copyfile(config_root/'PROTOCOL.md', root/'protocol/PREREGISTRATION.md')
    paths = [root/'protocol/PREREGISTRATION.md']
    for p in sorted(config_root.glob('*.yaml')):
        target = root/'protocol'/f'{p.stem}.resolved.json'
        write_json(target, load_config(p), exclusive=True)
        paths.append(target)
    seal(root/'locks/PROTOCOL_LOCK.json', 'protocol', paths,
         outer_test_scores_read=False, final_training_contract_pending_pilot=True,
         historical_results_previously_read=True)
    print(root, flush=True)
    return root


def external_inventory(root: Path) -> None:
    rows = []
    for name in ('nomad', 'mpa'):
        p = PROJECT/'third_party'/f'{name}_aer_20261012'
        if not p.exists():
            rows.append(dict(name=name, status='source_missing'))
            continue
        def git(*args: str) -> str:
            return subprocess.check_output(['git', '-C', str(p), *args], text=True).strip()
        relevant = [q for q in p.rglob('*') if q.is_file() and '.git' not in q.parts and
                    (q.suffix in ('.py', '.yaml', '.toml', '.lock') or q.name in ('LICENSE', '.gitmodules'))]
        rows.append(dict(name=name, commit=git('rev-parse', 'HEAD'), remote=git('remote', 'get-url', 'origin'),
                         submodules=git('submodule', 'status'), status='source_pinned_not_reproduced',
                         local_modifications=git('status', '--porcelain'),
                         files={str(q.relative_to(p)): digest(q) for q in relevant},
                         license_path=str(p/'LICENSE')))
    write_json(root/'manifests/external_sources.json', rows)


def qc(root: Path) -> None:
    verify_seal(root/'locks/PROTOCOL_LOCK.json', 'protocol')
    records = inventory(PROJECT, root)
    folds = five_folds(records)
    write_json(root/'manifests/five_folds.json', folds, exclusive=True)
    chronological = []
    cross = []
    for animal in ('indy', 'loco'):
        eligible = [r for r in records if r['animal'] == animal and r['eligible']]
        dates = sorted({r['date'] for r in eligible})
        a, b = (5, 7) if animal == 'loco' and len(dates) == 10 else (int(.6*len(dates)), int(.8*len(dates)))
        nval = max(2, round(.2*len(dates)))
        for row in eligible:
            d = dates.index(row['date'])
            chronological.append(dict(animal=animal, session=row['session'], date=row['date'],
                role='train' if d < a else 'validation' if d < b else 'test'))
            cross.append(dict(direction=animal+'_to_'+('loco' if animal == 'indy' else 'indy'),
                session=row['session'], date=row['date'], animal=animal,
                role='train' if d < len(dates)-nval else 'validation'))
        for row in records:
            if row['animal'] != animal and row['eligible']:
                cross.append(dict(direction=animal+'_to_'+row['animal'], session=row['session'],
                                  date=row['date'], animal=row['animal'], role='test'))
    write_json(root/'manifests/chronological.json', chronological, exclusive=True)
    write_json(root/'manifests/cross_roles.json', cross, exclusive=True)
    external_inventory(root)
    summary = {a: dict(files=sum(r['animal']==a for r in records),
                        dates=len({r['date'] for r in records if r['animal']==a}),
                        eligible_sessions=sum(r['animal']==a and r['eligible'] for r in records),
                        eligible_dates=len({r['date'] for r in records if r['animal']==a and r['eligible']}))
               for a in ('indy', 'loco')}
    write_json(root/'manifests/QC_SUMMARY.json', summary)
    print(json.dumps(summary), flush=True)


def source_fingerprint(root: Path) -> None:
    files = [q for base in ('src/body/data/reaching_aer_benchmark', 'src/body/trainers/reaching_aer_benchmark',
                           'src/body/evaluation/reaching_aer_benchmark', 'src/body/benchmarks/aer_benchmark')
             for q in (PROJECT/base).glob('*.py')]
    files += [PROJECT/p for p in ('src/body/models/reaching_aer_benchmark.py',
        'src/body/models/reaching_phasec2_aer.py', 'src/body/models/reaching_phasec2_aer_extended.py',
        'src/body/models/reaching_phasec1_encoder.py', 'src/body/models/reaching_context_adaptation.py',
        'src/body/models/reaching_decoders.py', 'src/body/data/odoherty_reaching.py',
        'src/scripts/run_reaching_aer_benchmark.py')]
    write_json(root/'manifests/code_fingerprint.json', {str(p): digest(p) for p in files})
