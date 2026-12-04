"""Canonical source-relative diagnostics after each C.2 prediction stage is sealed."""
from __future__ import annotations
import argparse
from src.body.utils import artifact_json as json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.evaluation.run_reaching_phasec1_diagnostics import extract, fit_source_probes, diagnose, canonical_blocks
from src.body.evaluation.reaching_phasec1_probes import json_finite
from src.body.models.reaching_context_adaptation import freeze
from src.body.trainers.reaching_phasec import restore
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_e1 import MatchedE1Experiment, e1_arm


def run(config: dict, stage: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError('Formal representation extraction requires CUDA')
    root = Path(config['outputs']['phaseC2_root']).resolve()
    diagnostic_config, _ = load_config('configs/reaching/phaseC1_diagnostics.yaml')
    spec = diagnostic_config['phaseC1_diagnostics']
    if stage == 'partA':
        completed_path = root / 'PART_A_TRAINING_COMPLETED.json'
        table = root / 'm3_m6_e1_control.csv'
        plan = [e1_arm(source, frozen=frozen) for source in ('m3', 'm6') for frozen in (False, True)]
        factory = MatchedE1Experiment
    else:
        # The AER stage supplies its locked current-only plan after its own review.
        from src.body.trainers.reaching_phasec2_aer import AERExperiment
        completed_path = root / 'AER_FACTORIAL_COMPLETED.json'
        table = root / 'aer_finalists.csv'
        plan = read_json(root / 'AER_REPRESENTATION_PLAN.json')['arms']
        factory = AERExperiment
    completed = read_json(completed_path)
    if completed['status'] != 'completed' or completed['table_sha256'] != digest(table):
        raise RuntimeError('Complete, immutable current predictions are required before label diagnostics')
    verify_hashes(completed['checkpoint_hashes'])
    rows, artifacts, bundles = [], {}, {}
    for fold in ('fold1', 'fold2', 'fold3'):
        exp = factory(config, fold, torch.device('cuda'))
        source_data = exp.data(exp.spec['source_session'], 'source_training')
        norm = exp.audit['normalization']
        for arm in plan:
            for seed in config['phaseC1']['seeds']:
                checkpoint_path = exp.output / 'models' / arm['id'] / f'seed{seed}' / 'best_checkpoint.pt'
                model_hash = completed['checkpoint_hashes'][str(checkpoint_path)]
                model = exp.model(arm, seed)
                restore(checkpoint_path, model, exp.device)
                freeze(model)
                directory = exp.output / 'representation_diagnostics' / arm['id'] / f'seed{seed}'
                source_dir = directory / 'source_train'
                source = extract(exp, model, arm, source_data, spec['source_context_seconds'],
                                 'train', source_dir, model_hash, spec)
                source['physical_current_velocity'] = (source['truth'][:, 0] *
                    np.asarray(norm['velocity_std']) + np.asarray(norm['velocity_mean']))
                probes = fit_source_probes(source, spec, source_dir, seed=stable_seed('source_probe', fold, seed))
                artifacts[str(source_dir / 'source_probes.json')] = digest(source_dir / 'source_probes.json')
                for sid in exp.access.sessions('fold_test'):
                    data = exp.data(sid, 'development_diagnostic')
                    for seconds in spec['target_context_seconds']:
                        local_dir = directory / f'{sid}_{seconds}'
                        target = extract(exp, model, arm, data, seconds, 'test', local_dir, model_hash, spec)
                        target['physical_current_velocity'] = (target['truth'][:, 0] *
                            np.asarray(norm['velocity_std']) + np.asarray(norm['velocity_mean']))
                        marker, path = local_dir / 'diagnostics.json', local_dir / 'diagnostics.npz'
                        dependency = dict(extraction_sha256=digest(local_dir / 'extraction.json'),
                            source_probe_sha256=digest(source_dir / 'source_probes.json'),
                            probe_code_sha256=digest(Path('src/body/evaluation/reaching_phasec1_probes.py')),
                            driver_sha256=digest(Path(__file__)), prediction_stage_sha256=digest(completed_path))
                        if marker.exists():
                            record = read_json(marker)
                            if record['dependencies'] != dependency or record['arrays_sha256'] != digest(path):
                                raise RuntimeError('Representation diagnostic contract changed')
                            local = record['rows']
                            with np.load(path, allow_pickle=False) as saved:
                                details = {key: saved[key] for key in saved.files}
                        else:
                            local, details = diagnose(source, target, probes, spec,
                                seed=stable_seed('rank', fold, seed, sid))
                            local = [dict(fold_id=fold, session_id=sid, seed=seed,
                                method=arm['id'], source_family=arm['base'],
                                location=arm['location'], context_seconds=seconds,
                                context_style='first', representation_layer='adapted_16d_state',
                                evaluation_scope='development_diagnostic', **r) for r in local]
                            with path.open('xb') as handle:
                                np.savez_compressed(handle, **details)
                            write_json(marker, json_finite(dict(rows=local, dependencies=dependency,
                                arrays_sha256=digest(path), at=timestamp())))
                        rows.extend(local)
                        artifacts[str(marker)] = digest(marker)
                        artifacts[str(local_dir / 'extraction.json')] = digest(local_dir / 'extraction.json')
                        if seed == 0 and seconds == 60:
                            metadata = dict(entity_id='Indy', group_id=sid, fold_id=fold, split='test',
                                layer='source_fitted_16d_probe_scores', checkpoint=str(checkpoint_path),
                                seed=seed, preprocessing_id=digest(source_dir / 'source_probes.json'), task_id='reaching')
                            values, auxiliary, records = canonical_blocks(target, details, spec, metadata)
                            bundle = bundles.setdefault(arm['id'], ([], [], []))
                            bundle[0].extend(values); bundle[1].extend(auxiliary); bundle[2].extend(records)
                        print(f'C.2 {stage} representation: {fold} {arm["id"]} seed={seed} {sid} {seconds}s', flush=True)
                del model
        del exp
        torch.cuda.empty_cache()
    name = 'm3_m6_representation_diagnostics.csv' if stage == 'partA' else 'aer_representation_diagnostics.csv'
    write_csv(root / name, rows)
    validator = Path('/home/liudemao/work project/third_party/latent_validation/validate_latent_bundle.py')
    for method, (arrays, auxiliary, records) in bundles.items():
        length = min(len(a) for a in arrays)
        directory = root / f'canonical_{stage}' / method
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'latents.npz'
        values = dict(Z=np.stack([a[:length] for a in arrays]), auxiliary=np.stack([a[:length] for a in auxiliary]))
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                for key, value in values.items():
                    np.testing.assert_array_equal(saved[key], value)
        else:
            with path.open('xb') as handle:
                np.savez_compressed(handle, **values)
        write_csv(directory / 'trials.csv', records)
        result = subprocess.run([sys.executable, str(validator), '--latents', str(path),
            '--metadata', str(directory / 'trials.csv'), '--min-groups', '2', '--min-trials-per-cell',
            '2', '--strict'], capture_output=True, text=True)
        validation = json.loads(result.stdout) if result.stdout else {}
        if result.returncode or not validation.get('ok'):
            raise RuntimeError(f'Canonical validation failed: {method}: {result.stdout} {result.stderr}')
        (directory / 'validation.json').write_text(result.stdout)
        for item in (path, directory / 'trials.csv', directory / 'validation.json'):
            artifacts[str(item)] = digest(item)
    artifacts[str(root / name)] = digest(root / name)
    write_json(root / f'{stage.upper()}_REPRESENTATION_COMPLETED.json', dict(status='completed',
        at=timestamp(), artifact_hashes=artifacts, canonical_methods=len(bundles),
        strict_canonical_validation_passed=True, stage=stage, old_metatest_used=False,
        claim_scope=spec['claim_scope'], validator_sha256=digest(validator)))
    print(f'C.2 {stage} representation diagnostics complete', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC2_aer.yaml')
    parser.add_argument('--stage', choices=('partA', 'aer'), default='partA')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    run(config, args.stage)


if __name__ == '__main__':
    main()
