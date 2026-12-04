"""Finish frozen-E flow adaptation and paired GRU comparisons on development folds."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, write_json, write_csv
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_contextf import FlowAdaptationExperiment
from src.body.trainers.reaching_phasec1_flow_gru import MatchedFlowGRUExperiment


def collect(root: Path) -> None:
    flow_rows, gru_rows, pure_rows, hashes = [], [], [], {}
    for track in ('main', 'cross'):
        for seed in (0, 1, 2):
            for fold in ('fold1', 'fold2', 'fold3'):
                directory = root / fold / 'partC' / track / f'seed{seed}'
                for table in [directory / 'evaluations/metrics.csv',
                              *directory.glob('gru_controls/evaluations/*/seed*/metrics.csv')]:
                    if table.exists():
                        with table.open() as handle:
                            records = list(csv.DictReader(handle))
                        for row in records:
                            row['track'] = track
                        (flow_rows if table == directory / 'evaluations/metrics.csv' else gru_rows).extend(records)
                for p in directory.glob('models/*/best_checkpoint.pt'):
                    hashes[str(p)] = digest(p)
                for p in directory.glob('gru_controls/models/*/seed*/best_checkpoint.pt'):
                    hashes[str(p)] = digest(p)
    key_fields = ('fold_id', 'track', 'seed', 'session_id', 'context_seconds', 'context_style', 'repeat', 'horizon_ms')
    grouped = {}
    for row in flow_rows:
        grouped.setdefault(tuple(row[k] for k in key_fields), {})[row['method']] = row
    for key, methods in grouped.items():
        identity, f0 = float(methods['E_v2_identity']['mean_r2']), float(methods['E_v2_F0']['mean_r2'])
        shared = float(methods['E_v2_shared']['mean_r2'])
        for method, row in methods.items():
            if method in ('E_v2_identity',):
                continue
            r2 = float(row['mean_r2'])
            pure_rows.append(dict(**dict(zip(key_fields, key)), method=method, mean_r2=r2,
                identity_r2=identity, F0_r2=f0, shared_F_r2=shared, pure_F_gain=r2-identity,
                delta_F_vs_F0=r2-f0, delta_F_vs_SharedF=r2-shared, same_E_context_z_D=True))
    if flow_rows:
        write_csv(root / 'e_v2_context_F_runs.csv', flow_rows+gru_rows)
        write_csv(root / 'e_v2_pure_F_gain.csv', pure_rows)
        cross = [r for r in flow_rows+gru_rows if r['track'] == 'cross']
        if cross:
            write_csv(root / 'cross_horizon_generalization.csv', cross)
    if len(hashes) == 90:
        write_json(root / 'PART_C_ADAPTATION_COMPLETED.json', dict(status='completed', at=timestamp(),
            artifact_hashes=hashes, fitted_models=90, E_lock_sha256=digest(root / 'E_ADAPTER_V2_SELECTION.json'),
            old_meta_test_used=False, Loco_used=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_part_c.yaml')
    parser.add_argument('--tracks', nargs='+', choices=['main', 'cross'], default=['main', 'cross'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--folds', nargs='+', default=['fold1', 'fold2', 'fold3'])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(4)
    config, _ = load_config(args.config)
    root = Path(config['outputs']['phaseC1_root']).resolve()
    for track in args.tracks:
        for seed in args.seeds:
            for fold in args.folds:
                exp = FlowAdaptationExperiment(config, fold, seed, track, torch.device('cuda'))
                train, validation = exp.training_cases(), exp.validation_cases()
                models = {kind: exp.fit_flow(kind, train, validation) for kind in ('context', 'shared', 'gate')}
                exp.evaluate_flows(models)
                del train, validation, models
                for budget in ('11', 'matched'):
                    gru_exp = MatchedFlowGRUExperiment(exp, budget)
                    model = gru_exp.fit_matched()
                    gru_exp.evaluate(model, gru_exp.arm, seed)
                    del gru_exp, model
                collect(root)
                del exp
                torch.cuda.empty_cache()
                print(f'ADAPTATION CELL COMPLETE {fold} {track} seed={seed}', flush=True)
    collect(root)


if __name__ == '__main__':
    main()
