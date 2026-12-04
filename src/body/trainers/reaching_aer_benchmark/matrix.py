"""Candidate DAG with explicit training identities and no fake execution status."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import numpy as np

from src.body.data.reaching_aer_benchmark.contracts import digest, identity, verify_seal, write_json
from .preflight import source_fingerprint


def build_matrix(root: Path) -> list[dict]:
    verify_seal(root/'locks/PROTOCOL_LOCK.json', 'protocol')
    source_fingerprint(root)
    code = digest(root/'manifests/code_fingerprint.json')
    base_cfg = json.loads((root/'protocol/base.resolved.json').read_text())
    records = json.loads((root/'manifests/data_qc.json').read_text())
    inventory = {r['session']: r for r in records if r['eligible']}
    folds = json.loads((root/'manifests/five_folds.json').read_text())
    chrono = json.loads((root/'manifests/chronological.json').read_text())
    cross = json.loads((root/'manifests/cross_roles.json').read_text())
    tasks: dict[str, dict] = {}

    def add(stage: str, contract: dict, dependencies: list[str] = ()) -> str:
        value = dict(stage=stage, contract=contract, dependencies=sorted(dependencies))
        key = identity(value)
        tasks.setdefault(key, dict(id=key, **value, status='not_run',
                         reason='training_contract_and_pilot_pending', code_fingerprint=code))
        return key

    def group(rows: list[dict], role: str) -> list[str]:
        return sorted(r['session'] for r in rows if r['role']==role)

    def permitted(sessions: list[str]) -> list[dict]:
        return [dict(session=s, data_sha256=inventory[s]['sha256'],
                     interval_s=[inventory[s]['metadata']['recording_start_s'],
                         min(inventory[s]['metadata']['recording_start_s']+300,
                             inventory[s]['metadata']['recording_end_s'])]) for s in sessions]

    def fit(scope: str, train: list[str], val: list[str], seed: int, model: str,
            *, multiplier: int = 1, external: bool = False) -> str:
        return add('base_training', dict(scope=scope, train=permitted(train), validation=permitted(val),
            seed=seed, model=model, objective='current_only', training=base_cfg['training'],
            update_multiplier=multiplier, code=code, preprocessing=base_cfg['data'],
            dependency_gate='external_native_and_time_feasibility' if external else 'gpu_pilot'))

    def adapter(scope: str, train: list[str], val: list[str], seed: int, model: str,
                base: str, multiplier: int = 1) -> str:
        return add('shared_adapter_training', dict(scope=scope, train=permitted(train),
            validation=permitted(val), seed=seed, model=model, base_training_id=base,
            objective='current_only', update_multiplier=multiplier, code=code,
            training=base_cfg['training'], context=base_cfg['context']), [base])

    def evaluate(scope: str, test: list[str], seed: int, methods: dict[str, str],
                 contexts: tuple[int, ...] = (30, 60), extra: dict | None = None) -> None:
        for sid in test:
            for seconds in contexts:
                for name, checkpoint in methods.items():
                    attrs = dict(scope=scope, session=sid, date=inventory[sid]['date'], animal=inventory[sid]['animal'],
                        seed=seed, method=name, context_seconds=0 if name=='frozen' else seconds,
                        reported_context_seconds=seconds, common_query_context_seconds=60,
                        query_step_ms=20, data_sha256=inventory[sid]['sha256'], **(extra or {}))
                    deps = [checkpoint]
                    if name not in ('frozen', 'multisession_gru', 'static_no_context', 'snn', 'lfads'):
                        target = add('target_adaptation', {**attrs, 'checkpoint_task': checkpoint,
                            'target_labels': False, 'target_gradient_steps': 'pending_external_lock' if name in ('mpa', 'nomad') else 0}, deps)
                        deps.append(target)
                    pred = add('prediction', {**attrs, 'checkpoint_task': checkpoint, 'requires_final_model_lock': True}, deps)
                    add('scoring', {**attrs, 'prediction_task': pred, 'requires_final_model_lock': True}, [pred])

    # A. Five folds + one chronological split; independent sources selected per split.
    for split in [*range(5), 'chronological']:
        for animal in ('indy', 'loco'):
            rows = [r for r in (chrono if split=='chronological' else folds)
                    if r['animal']==animal and (split=='chronological' or r['fold']==split)]
            train, val, test = (group(rows, r) for r in ('train', 'validation', 'test'))
            scope = f'A/{animal}/{split}'
            for seed in (0, 1, 2):
                b = fit(scope, train[:1], val, seed, 'M3_single_source')
                methods = dict(frozen=b, moments=b)
                for m in ('e1', 'aer', 'static_moments', 'static_no_context'):
                    methods[m] = adapter(scope, train, val, seed, m, b)
                methods['multisession_gru'] = fit(scope, train, val, seed, 'M3_multisession')
                if split != 'chronological':
                    for m in ('mean_code', 'donor_code', 'fixed_gate', 'fixed_code', 'fixed_both', 'no_moments'):
                        methods[m] = methods['aer']
                evaluate(scope, test, seed, methods)

    # B. Direction-specific source labels; diagnostic budgets only natural branch.
    for direction in ('indy_to_loco', 'loco_to_indy'):
        rows = [r for r in cross if r['direction']==direction]
        natural_train, natural_val, test = (group(rows, r) for r in ('train', 'validation', 'test'))
        for budget in ('natural', 'matched'):
            rng = np.random.default_rng(int(identity([20261012, direction])[:8], 16))
            train = natural_train if budget=='natural' else sorted(rng.choice(natural_train, 6, replace=False).tolist())
            val = natural_val if budget=='natural' else sorted(rng.choice(natural_val, 2, replace=False).tolist())
            scope = f'B/{direction}/{budget}'
            for seed in (0, 1, 2):
                b = fit(scope, train[:1], val, seed, 'M3_single_source')
                a = adapter(scope, train, val, seed, 'aer', b)
                evaluate(scope, test, seed, dict(frozen=b, moments=b, aer=a))
                if budget=='natural':
                    for sid in test:
                        for seconds in (5, 30, 60):
                            for route in ('readout', 'input', 'both'):
                                d = add('target_supervised_diagnostic', dict(scope=scope, session=sid,
                                    seed=seed, label_budget_seconds=seconds, validation_in_budget=True,
                                    route=route, target_query_common_seconds=60,
                                    requires_bidirectional_lock=True), [a])
                                pred = add('prediction', dict(scope=scope+'/diagnostic', session=sid, seed=seed,
                                    method=route, labeled_context_seconds=seconds, requires_final_model_lock=True), [d])
                                add('scoring', dict(prediction_task=pred, separate_supervised_table=True), [pred])

    # C. Specialists are reused between budgets only when every contract matches.
    for fold in range(5):
        for seed in (0, 1, 2):
            selected, validation, tests = {}, {}, {}
            for animal in ('indy', 'loco'):
                rows = [r for r in folds if r['fold']==fold and r['animal']==animal]
                rng = np.random.default_rng(int(identity([20261012, fold, animal, 'joint'])[:8], 16))
                selected[animal] = sorted(rng.choice(group(rows, 'train'), 6, replace=False).tolist())
                validation[animal], tests[animal] = group(rows, 'validation'), group(rows, 'test')
                scope = f'C/{fold}/specialist_{animal}'
                b = fit(scope, selected[animal], validation[animal], seed, 'M3_multisession')
                a = adapter(scope, selected[animal], validation[animal], seed, 'aer', b)
                evaluate(scope, tests[animal], seed, dict(frozen=b, aer=a))
            for budget, n, mult in [('fixed_total', 3, 1), ('fixed_per_animal', 6, 2)]:
                train = sorted(selected['indy'][:n]+selected['loco'][:n])
                val = sorted(validation['indy']+validation['loco'])
                test = sorted(tests['indy']+tests['loco'])
                for design in ('shared_joint', 'animal_input_joint'):
                    scope = f'C/{fold}/{budget}/{design}'
                    b = fit(scope, train, val, seed, design, multiplier=mult)
                    a = adapter(scope, train, val, seed, 'aer', b, multiplier=mult)
                    evaluate(scope, test, seed, dict(frozen=b, aer=a))

    # D. All implementations remain gated on native checks and time-chain review.
    for name in ('mpa', 'nomad'):
        add('native_reproduction_check', dict(method=name, official_seed_setting=True,
                                            source_only_development=True, external_version_manifest=digest(root/'manifests/external_sources.json')))
    for fold in range(5):
        rows = [r for r in folds if r['fold']==fold and r['animal']=='indy']
        all_train, validation, test = (group(rows, r) for r in ('train', 'validation', 'test'))
        for budget in ('single_source', 'multisource'):
            train = all_train[:1] if budget=='single_source' else all_train
            val = train if budget=='single_source' else validation
            for version in ('unified', 'native_time_sensitivity'):
                scope = f'D/{fold}/{budget}/{version}'
                for seed in (0, 1, 2):
                    methods = {}
                    for name in ('M3', 'snn', 'lfads'):
                        b = fit(scope, train, val, seed, name, external=True)
                        if name=='M3':
                            methods['aer'] = adapter(scope, train, val, seed, 'aer_source_only' if budget=='single_source' else 'aer', b)
                        else:
                            methods[name] = b
                            methods['mpa' if name=='snn' else 'nomad'] = b
                    evaluate(scope, test, seed, methods, extra=dict(version=version,
                        single_source_internal_support_split_required=budget=='single_source',
                        time_contract_pending_feasibility=True))

    for sid, row in inventory.items():
        if row['animal']=='loco':
            for seed in (0, 1, 2):
                for m in ('ridge', 'gru'):
                    fit_id = add('same_session_supervised_diagnostic', dict(session=sid, method=m, seed=seed,
                        fractions=[.6, .2, .2], raw_support_isolation=True, requires_bidirectional_lock=True))
                    pred = add('prediction', dict(scope='Loco_supervised_reference', session=sid,
                        method=m, seed=seed, separate_supervised_table=True), [fit_id])
                    add('scoring', dict(prediction_task=pred, separate_supervised_table=True), [pred])

    scoring = [r['id'] for r in tasks.values() if r['stage']=='scoring']
    for family, size in [('A_replication', 12), ('B_transfer', 8), ('C_noninferiority', 8), ('D_external', 8)]:
        add('statistics', dict(family=family, fixed_size=size, context_primary_seconds=60,
                              weighting='session_equal', cluster='animal_date'), scoring)
    counts = Counter(r['stage'] for r in tasks.values())
    result = list(tasks.values())
    path = root/'manifests/run_matrix.candidate.jsonl'
    with path.open('x') as f:
        for row in result:
            f.write(json.dumps(row, sort_keys=True)+'\n')
    write_json(root/'manifests/MATRIX_SUMMARY.json', dict(status='candidate_not_training_locked',
        counts=dict(counts), actual_completed=0, estimated_gpu_hours=None,
        target_fit_limit_includes_only_gradient_updates=True,
        limitations=['External time/selection contracts pending native check',
                     'Single-source external temporal blocks require explicit interval subdivision',
                     'No measured GPU feasibility until pilot',
                     'Animal-specific input module and full data-to-fit orchestration pending'],
        matrix_sha256=digest(path)), exclusive=True)
    return result
