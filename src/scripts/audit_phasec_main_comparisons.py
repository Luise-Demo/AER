"""Summarize registered comparisons only after independent prediction acceptance."""
import argparse
import datetime as dt

from pathlib import Path
import sys

WORK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORK))
from src.body.utils import artifact_json as json
import pandas as pd

from src.body.data.reaching_phasec import read_json, digest
from src.body.evaluation.analyze_reaching_phasec import statistics, global_f_statistics

parser = argparse.ArgumentParser()
parser.add_argument('--protocol', required=True, choices=['chronological', 'time_stratified'])
args = parser.parse_args()
root = WORK / 'outputs/reaching/phaseC'
output = root / args.protocol
destination = output / 'phaseC_main_comparison_preview.json'
assert not destination.exists(), f'Refuse overwrite: {destination}'
acceptance = read_json(output / 'PREDICTION_INTEGRITY_AUDIT.json')
assert acceptance['status'] == 'passed'
assert acceptance['main_marker_sha256'] == digest(output / 'MAIN_PREDICTIONS_COMPLETED.json')
assert acceptance['model_lock_sha256'] == digest(output / 'FINAL_MODEL_LOCK.json')
spec = read_json(root / 'resolved_protocol.json')['config']['phaseC']
runs = pd.read_csv(output / 'phaseC_runs_long.csv')
group = ['protocol', 'session_id', 'method', 'context_seconds', 'context_style', 'horizon_ms']
within_seed = runs.groupby(group + ['seed'], as_index=False).mean_r2.mean()
summary = within_seed.groupby(group, as_index=False).mean_r2.mean()
registered = statistics(summary, spec)
shared = global_f_statistics(summary, spec)
methods = ['Frozen M6', 'Target-stat', 'Context-OE', 'Global F correction (OE)', 'Context-OE+F',
           'Context-GRU-current', 'Context-GRU-future-MH-dense-[0:4:384ms]', 'Neural-only F-TTA 20 steps']
primary = summary[(summary.context_style == 'first') & summary.context_seconds.isin([30, 60])
                  & summary.horizon_ms.isin([0, 128, 256]) & summary.method.isin(methods)]
means = primary.groupby(['method', 'context_seconds', 'horizon_ms'], as_index=False).agg(
    mean_r2=('mean_r2', 'mean'), sessions=('session_id', 'nunique'))
current = runs[(runs.horizon_ms == 0) & runs.method.isin(['Context-OE', 'Context-OE+F', 'Global F correction (OE)',
                                                      'Neural-only F-TTA 20 steps'])].pivot(
    index=['seed', 'session_id', 'context_seconds', 'context_style', 'context_repeat'], columns='method', values='mean_r2')
assert current.notna().all().all(), 'Incomplete current-horizon pairing'
current_delta = current.subtract(current['Context-OE'], axis=0).abs().max().max()
assert current_delta <= spec['c0_r2_tolerance'], 'F-only correction changed current decoding beyond numerical tolerance'
result = dict(status='locked_main_comparisons_complete', protocol=args.protocol, final_report=False,
              pending=['supervised references and recovery diagnostics', 'final report assembly and acceptance'],
              statistics=registered, supplementary_global_F_control=shared, primary_means=means.to_dict('records'),
              current_F_invariance_max_r2_difference=float(current_delta),
              run_table_sha256=digest(output / 'phaseC_runs_long.csv'),
              model_lock_sha256=digest(output / 'FINAL_MODEL_LOCK.json'),
              prediction_acceptance_sha256=digest(output / 'PREDICTION_INTEGRITY_AUDIT.json'),
              analysis_code_sha256=digest(WORK / 'src/body/evaluation/analyze_reaching_phasec.py'),
              generated_at=dt.datetime.now(dt.timezone.utc).isoformat())
with destination.open('x') as handle:
    json.dump(result, handle, indent=2, allow_nan=False)
print(means.to_string(index=False), flush=True)
for row in registered['comparisons'] + shared:
    print(row, flush=True)
print('Current F invariance max R2 difference:', current_delta, flush=True)
