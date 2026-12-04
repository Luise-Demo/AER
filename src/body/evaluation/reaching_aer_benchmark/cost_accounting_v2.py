"""Normalize method-specific raw cost fields without changing any experiment."""
import copy
import json
import math
from pathlib import Path
import shutil

from src.body.data.reaching_aer_benchmark.contracts import timestamp, write_json, verify_seal
from .cost_collection_bridge import collect as registered_collect


def normalize_external_record(row):
    result = copy.deepcopy(row)
    adaptation = result.get('adaptation')
    method = result['method']
    if adaptation is None:
        if method not in ('gru', 'snn', 'lfads'):
            raise ValueError('Adaptive method is missing its measured cost record')
        steps, seconds = 0, 0.
    elif method == 'mpa':
        steps, seconds = adaptation['target_updates'], adaptation['seconds']
    elif method == 'nomad':
        steps, seconds = adaptation['updates'], adaptation['elapsed_s']
    elif method == 'aer':
        steps, seconds = adaptation['target_gradient_steps'], adaptation['adaptation_seconds']
    else:
        raise ValueError('Unexpected external adaptation method')
    if int(steps) != steps or steps < 0 or not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Invalid measured target update/time field')
    result['previous_derived_target_gradient_steps'] = result.get('target_gradient_steps')
    result['target_gradient_steps'] = int(steps)
    result['target_adaptation_compute_seconds'] = float(seconds)
    result['cost_field_normalization'] = 'v2:MPA target_updates/seconds;NoMAD updates/elapsed_s;AER target_gradient_steps/adaptation_seconds'
    return result


def collect(root: Path):
    verify_seal(root/'locks/COST_ACCOUNTING_ANALYSIS_LOCK.json', 'analysis')
    original = registered_collect(root)
    archive = root/'tables/cost_field_raw_snapshots'/timestamp().replace(':', '')
    archive.mkdir(parents=True, exist_ok=False)
    for name in ('costs.json', 'target_cost_records.json', 'target_cost_records.csv'):
        shutil.copy2(root/'tables'/name, archive/name)
    path = root/'tables/target_cost_records.json'
    rows = json.loads(path.read_text())
    corrected = [normalize_external_record(r) if r['group'] == 'external' else r for r in rows]
    write_json(path, corrected)
    import pandas as pd
    pd.json_normalize(corrected).to_csv(root/'tables/target_cost_records.csv', index=False)
    external = [r for r in corrected if r['group'] == 'external']
    original['previous_derived_external_target_gradient_worker_hours'] = original['external_target_gradient_worker_hours']
    original['external_target_gradient_worker_hours'] = sum(
        r['target_adaptation_compute_seconds'] for r in external if r['target_gradient_steps'] > 0) / 3600
    original['external_target_adaptation_compute_worker_hours'] = sum(
        r['target_adaptation_compute_seconds'] for r in external) / 3600
    original['cost_field_correction'] = dict(raw_derived_snapshot=str(archive),
        source_prediction_cost_records_unchanged=True,
        gradient_time='MPA and NoMAD only; AER has no target gradient updates',
        adaptation_time='includes all external adaptation computation, including feed-forward AER')
    write_json(root/'tables/costs.json', original)
    from .cost_presentation import render
    render(root)
    return original
