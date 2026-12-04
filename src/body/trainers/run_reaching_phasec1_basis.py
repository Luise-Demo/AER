"""GPU-only, resumable two-track construction; no test access or Context-F fitting."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import FlowBasisExperiment, select_rank, verify_hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_part_c.yaml')
    parser.add_argument('--tracks', nargs='+', choices=['main', 'cross'], default=['main', 'cross'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    args = parser.parse_args()
    config, _ = load_config(args.config)
    root = Path(config['outputs']['phaseC1_root']).resolve()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(4)
    for track in args.tracks:
        for seed in args.seeds:
            for fold in ('fold1', 'fold2', 'fold3'):
                exp = FlowBasisExperiment(config, fold, seed, track, torch.device('cuda'))
                exp.construct()
                del exp
                torch.cuda.empty_cache()
            if seed == 0:
                rows = []
                hashes = {}
                for fold in ('fold1', 'fold2', 'fold3'):
                    directory = root / fold / 'partC' / track / 'seed0'
                    with (directory / 'F_basis_reconstruction.csv').open() as handle:
                        rows.extend(csv.DictReader(handle))
                    hashes.update(read_json(directory / 'BASIS_CONSTRUCTION_COMPLETED.json')['artifact_hashes'])
                k, scores = select_rank(rows, track, config['phaseC1_partC']['selection_tolerance_r2'])
                path = root / f'F_BASIS_{track.upper()}_SELECTION.json'
                if path.exists():
                    old = read_json(path)
                    verify_hashes(old['artifact_hashes'])
                    if old['selected_K'] != k:
                        raise RuntimeError('Previously locked K changed')
                else:
                    write_json(path, dict(status='locked', at=timestamp(), selected_K=k, scores=scores,
                        track=track, artifact_hashes=hashes, seed=0, selection_scope='development_validation_only',
                        old_meta_test_used=False, E_lock_sha256=digest(root / 'E_ADAPTER_V2_SELECTION.json')))
                print(f'K LOCKED {track}: {k}; scores={scores}', flush=True)
    rows, hashes = [], {}
    for track in ('main', 'cross'):
        for seed in (0, 1, 2):
            for fold in ('fold1', 'fold2', 'fold3'):
                directory = root / fold / 'partC' / track / f'seed{seed}'
                marker = directory / 'BASIS_CONSTRUCTION_COMPLETED.json'
                if marker.exists():
                    hashes[str(marker)] = digest(marker)
                    with (directory / 'F_basis_reconstruction.csv').open() as handle:
                        rows.extend(csv.DictReader(handle))
    write_csv(root / 'e_v2_F_basis_reconstruction.csv', rows)
    if len(hashes) == 18:
        write_json(root / 'PART_C_BASIS_COMPLETED.json', dict(status='completed', at=timestamp(),
            artifact_hashes=hashes, E_lock_sha256=digest(root / 'E_ADAPTER_V2_SELECTION.json')))


if __name__ == '__main__':
    main()
