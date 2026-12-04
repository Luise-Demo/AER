"""Export parameter accounting from completed checkpoints and locked budgets.

CPU-only reporting audit. No model execution or experiment outputs are changed.
Nominal target output counts describe architecture, not identifiability.
"""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

import argparse
import csv
import datetime as dt
import hashlib
import io
from src.body.utils import artifact_json as json
from pathlib import Path

import torch

WORK = Path(__file__).resolve().parents[2]
BASE = WORK / 'outputs/reaching/phaseC'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(protocol):
    root = BASE / protocol
    choice = read(root / 'C3_selection.json')
    provenance = read(BASE / 'provenance_audit.json')
    seeds = read(BASE / 'resolved_protocol.json')['config']['phaseC']['seeds']
    hashes = {}

    def state(path, expected):
        actual = digest(path)
        assert actual == expected, f'Checkpoint hash changed: {path}'
        hashes[str(path)] = actual
        return load_checkpoint(path, map_location='cpu', weights_only=False)['model_state']

    def adapted(name, seed):
        directory = root / name / f'seed{seed}'
        end = read(directory / 'completed.json')
        return state(directory / 'best_checkpoint.pt', end['checkpoint_sha256'])

    def learned_adapter_count(values):
        selected = {key: value for key, value in values.items()
                    if not key.startswith(('base.', 'calibration.'))}
        assert all(key in ('u', 'v') or 'weight' in key or 'bias' in key
                   for key in selected), f'Unclassified adapter entries: {selected.keys()}'
        return sum(value.numel() for value in selected.values())

    rows = []
    for seed in seeds:
        budgets = {b['model']: b for b in choice['parameter_budgets'] if b['seed'] == seed}
        assert set(budgets) == {'Context_GRU_current', 'Context_GRU_future_MH_dense'}
        budget = budgets['Context_GRU_current']
        dof = choice['selected_rank_E'] + choice['selected_K'] + 3
        assert dof == budget['target_specific_dof']
        oe = adapted(f"C1_OE_rank{choice['selected_rank_E']}", seed)
        cf = adapted(choice['primary_name'], seed)
        oe_count = learned_adapter_count(oe)
        cf_count = sum(value.numel() for key, value in cf.items() if key.startswith('head.'))
        basis_count = sum(value.numel() for key, value in cf.items() if key.startswith('basis.'))
        assert oe_count == budget['learned_oe_parameters']
        assert cf_count == budget['learned_f_context_parameters']
        assert basis_count == budget['learned_f_basis_parameters']
        added = oe_count + cf_count + basis_count
        assert added == budget['proposed_shared_parameters']
        for source_name, method, adapter_name in (
                ('M6', 'Context-OE+F', None),
                ('GRU-current', 'Context-GRU-current', 'Context_GRU_current'),
                ('GRU-future-MH-dense-[0:4:384ms]',
                 'Context-GRU-future-MH-dense-[0:4:384ms]', 'Context_GRU_future_MH_dense')):
            source = next(r for r in provenance['models']
                          if r['seed'] == seed and r['model'] == source_name)
            base = state(Path(source['checkpoint']), source['checkpoint_sha256'])
            assert {key: list(value.shape) for key, value in base.items()} == source['shapes']
            assert all('weight' in key or 'bias' in key for key in base)
            base_count = sum(value.numel() for value in base.values())
            if adapter_name is None:
                shared, active = added, choice['selected_rank_E'] + 2
            else:
                gru_budget = budgets[adapter_name]
                shared = learned_adapter_count(adapted(adapter_name, seed))
                assert shared == gru_budget['shared_trainable_parameters']
                assert gru_budget['proposed_shared_parameters'] == added
                assert abs(shared / added - gru_budget['parameter_ratio']) < 1e-12
                assert gru_budget['target_specific_dof'] == dof
                active = dof
            rows.append(dict(protocol=protocol, seed=seed, method=method,
                             frozen_base_parameters=base_count,
                             learned_shared_adaptation_parameters=shared,
                             total_base_plus_adaptation_parameters=base_count + shared,
                             nominal_target_learned_outputs=dof,
                             current_active_target_learned_outputs=active,
                             empirical_neural_moment_values=budget['empirical_neural_moment_values']))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    target = root / 'phaseC_parameter_accounting.csv'
    if target.exists():
        with target.open() as handle:
            assert list(csv.DictReader(handle)) == [
                {key: str(value) for key, value in row.items()} for row in rows]
    else:
        with target.open('x', newline='') as handle:
            handle.write(buffer.getvalue())
    result = dict(status='passed', protocol=protocol, rows=len(rows),
                  checked_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                  checkpoint_hashes=hashes, table_sha256=digest(target),
                  C3_selection_sha256=digest(root / 'C3_selection.json'),
                  auditor_sha256=digest(Path(__file__).resolve()))
    with (root / 'PARAMETER_ACCOUNTING_AUDIT.json').open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps({'status': 'passed', 'protocol': protocol, 'rows': rows}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', required=True, choices=['chronological', 'time_stratified'])
    audit(parser.parse_args().protocol)
