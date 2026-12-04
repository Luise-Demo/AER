"""Source-only E representation probes after the frozen current-only shortlist."""
from __future__ import annotations

import argparse
from dataclasses import replace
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
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment


def representation_plan(shortlist: dict) -> list[dict]:
    selected = {a['id']: dict(arm=a, seeds=[0, 1, 2], reason='three_seed_shortlist') for a in shortlist['arms']}
    scores = [r for r in shortlist['scores'] if r['eligible']]
    for location in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6'):
        choices = sorted([r for r in scores if r['arm']['location'] == location],
            key=lambda r: (-r['mean_current_r2'], r['shared_adapter_parameters'], r['arm']['rank'], r['arm']['id']))
        if not choices:
            raise RuntimeError(f'No fully evaluated arm for {location} representation diagnostic')
        arm = choices[0]['arm']
        selected.setdefault(arm['id'], dict(arm=arm, seeds=[0], reason='best_current_seed0_at_location'))
    return list(selected.values())


def require_B_training(root: Path) -> dict:
    completed = read_json(root / 'PART_B_TRAINING_COMPLETED.json')
    if completed['status'] != 'completed' or digest(root / 'e_adapter_v2_runs.csv') != completed['table_sha256']:
        raise RuntimeError('Complete E training table required')
    if digest(root / 'PART_B_SHORTLIST.json') != completed['shortlist_sha256']:
        raise RuntimeError('E shortlist changed')
    for path, expected in completed['checkpoint_hashes'].items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f'E checkpoint changed: {path}')
    return completed


def current_modulation_jacobian(model, raw: torch.Tensor, p) -> dict:
    """Conditional local rank of nominal outputs, including the known gate gauge."""
    with torch.enable_grad():
        values = torch.cat(([p.alpha_o[None]] if model.use_o else []) + [p.alpha_e[None], p.a_e]).detach()
        model.base.encoder.gru.train(True)
        def predict(values):
            offset = int(model.use_o)
            parameters = replace(p, alpha_o=values[0] if model.use_o else values.new_zeros(()),
                                 alpha_e=values[offset], a_e=values[offset + 1:])
            return model.base.velocity_decoder(model.encode(raw[:, :100], parameters)[:, -1])
        jacobian = torch.autograd.functional.jacobian(predict, values, vectorize=False).reshape(-1, len(values))
    model.eval()
    singular = torch.linalg.svdvals(jacobian.double())
    maximum = float(singular.max())
    threshold = max(maximum * 1e-5, 1e-10)
    return dict(nominal_output_count=len(values), independent_dimension_upper_bound=len(values) - 1,
        observed_current_jacobian_rank=int((singular > threshold).sum()), singular_values=singular.cpu().tolist(),
        nominal_output_column_norms=jacobian.norm(dim=0).cpu().tolist(), numerical_threshold=threshold,
        query_windows=len(raw), conditional_on_fixed_empirical_moments_and_E6_center=True,
        exact_source_weights_unchanged=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_part_b.yaml')
    parser.add_argument('--diagnostic-config', default='configs/reaching/phaseC1_diagnostics.yaml')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    diagnostic_config, _ = load_config(args.diagnostic_config)
    spec = diagnostic_config['phaseC1_diagnostics']
    root = Path(config['outputs']['phaseC1_root']).resolve()
    completed = require_B_training(root)
    if not torch.cuda.is_available():
        raise RuntimeError('Formal E representation extraction requires CUDA')
    plan = representation_plan(read_json(root / 'PART_B_SHORTLIST.json'))
    plan_path = root / 'PART_B_REPRESENTATION_PLAN.json'
    if plan_path.exists():
        if read_json(plan_path)['plan'] != plan:
            raise RuntimeError('Current-selected E representation plan changed')
    else:
        write_json(plan_path, dict(plan=plan, at=timestamp(), selection_uses_future_scores=False,
                                  shortlist_sha256=digest(root / 'PART_B_SHORTLIST.json')))
    rows, artifacts, bundles = [], {}, {}
    for fold in ('fold1', 'fold2', 'fold3'):
        exp = EncoderExperiment(config, fold, torch.device('cuda'))
        source_data = exp.data(exp.spec['source_session'], 'source_training')
        norm = exp.audit['normalization']
        for entry in plan:
            arm = entry['arm']
            for seed in entry['seeds']:
                checkpoint_path = exp.output / 'models' / arm['id'] / f'seed{seed}' / 'best_checkpoint.pt'
                model_hash = completed['checkpoint_hashes'][str(checkpoint_path)]
                model = exp.model(arm, seed); restore(checkpoint_path, model, exp.device); freeze(model)
                directory = exp.output / 'representation_diagnostics' / arm['id'] / f'seed{seed}'
                source_dir = directory / 'source_train'
                source = extract(exp, model, arm, source_data, spec['source_context_seconds'],
                                 'train', source_dir, model_hash, spec)
                source['physical_current_velocity'] = source['truth'][:, 0] * np.asarray(norm['velocity_std']) + np.asarray(norm['velocity_mean'])
                probes = fit_source_probes(source, spec, source_dir, seed=stable_seed('source_probe', fold, seed))
                artifacts[str(source_dir / 'source_probes.json')] = digest(source_dir / 'source_probes.json')
                for sid in exp.access.sessions('fold_test'):
                    data = exp.data(sid, 'development_diagnostic')
                    for seconds in spec['target_context_seconds']:
                        local_dir = directory / f'{sid}_{seconds}'
                        target = extract(exp, model, arm, data, seconds, 'test', local_dir, model_hash, spec)
                        sensitivity = directory / 'current_modulation_jacobian.json'
                        if not sensitivity.exists():
                            context = data.context(seconds, stable_seed('phaseC1_evaluation', fold, sid, seconds, 'first', 0), 'first').to(exp.device)
                            with torch.no_grad():
                                p = model.infer(exp.reference, context)
                            raw, _ = data.query('test', target['origins'][:16], exp.device)
                            audit = current_modulation_jacobian(model, raw, p)
                            write_json(sensitivity, dict(**audit, checkpoint_sha256=model_hash, session_id=sid,
                                origins=target['origins'][:16].tolist(), context_seconds=seconds, at=timestamp()))
                        if read_json(sensitivity)['checkpoint_sha256'] != model_hash:
                            raise RuntimeError('E modulation sensitivity checkpoint changed')
                        artifacts[str(sensitivity)] = digest(sensitivity)
                        target['physical_current_velocity'] = target['truth'][:, 0] * np.asarray(norm['velocity_std']) + np.asarray(norm['velocity_mean'])
                        marker, path = local_dir / 'diagnostics.json', local_dir / 'diagnostics.npz'
                        dependency = dict(extraction_sha256=digest(local_dir / 'extraction.json'),
                            source_probe_sha256=digest(source_dir / 'source_probes.json'),
                            probe_code_sha256=digest(Path('src/body/evaluation/reaching_phasec1_probes.py')),
                            diagnostic_driver_sha256=digest(Path(__file__)))
                        if marker.exists():
                            saved = read_json(marker)
                            if saved['dependencies'] != dependency or digest(path) != saved['arrays_sha256']:
                                raise RuntimeError('E representation diagnostic changed')
                            local = saved['rows']
                            with np.load(path, allow_pickle=False) as arrays:
                                details = {k: arrays[k] for k in arrays.files}
                        else:
                            local, details = diagnose(source, target, probes, spec, seed=stable_seed('rank', fold, seed, sid))
                            local = [dict(fold_id=fold, session_id=sid, seed=seed, method=arm['id'], location=arm['location'],
                                context_seconds=seconds, context_style='first', representation_layer='adapted_16d_state',
                                evaluation_scope='development_diagnostic', selected_seed_coverage=len(entry['seeds']), **r) for r in local]
                            with path.open('xb') as handle:
                                np.savez_compressed(handle, **details)
                            write_json(marker, json_finite(dict(rows=local, dependencies=dependency,
                                arrays_sha256=digest(path), at=timestamp())))
                        rows.extend(local); artifacts[str(marker)] = digest(marker)
                        if seed == 0 and seconds == 60:
                            metadata = dict(entity_id='Indy', group_id=sid, fold_id=fold, split='test',
                                layer='source_fitted_16d_probe_scores', checkpoint=str(checkpoint_path), seed=seed,
                                preprocessing_id=digest(source_dir / 'source_probes.json'), task_id='reaching')
                            values, auxiliary, records = canonical_blocks(target, details, spec, metadata)
                            existing = bundles.setdefault(arm['id'], ([], [], []))
                            existing[0].extend(values); existing[1].extend(auxiliary); existing[2].extend(records)
                        print(f'E representation: {fold} {arm["id"]} seed={seed} {sid} {seconds}s', flush=True)
                del model
        del exp
        torch.cuda.empty_cache()
    write_csv(root / 'e_adapter_v2_representation_diagnostics.csv', rows)
    validator = Path('/home/liudemao/work project/third_party/latent_validation/validate_latent_bundle.py')
    for method, (arrays, auxiliary, records) in bundles.items():
        length = min(len(x) for x in arrays)
        directory = root / 'canonical_encoder_latents' / method
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'latents.npz'
        values = dict(Z=np.stack([x[:length] for x in arrays]), auxiliary=np.stack([x[:length] for x in auxiliary]))
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                for key, value in values.items():
                    np.testing.assert_array_equal(saved[key], value)
        else:
            with path.open('xb') as handle:
                np.savez_compressed(handle, **values)
        write_csv(directory / 'trials.csv', records)
        result = subprocess.run([sys.executable, str(validator), '--latents', str(path), '--metadata',
            str(directory / 'trials.csv'), '--min-groups', '2', '--min-trials-per-cell', '2', '--strict'], capture_output=True, text=True)
        if result.returncode or not json.loads(result.stdout)['ok']:
            raise RuntimeError(f'E canonical validation failed: {method}\n{result.stdout}\n{result.stderr}')
        (directory / 'validation.json').write_text(result.stdout)
        for file in (path, directory / 'trials.csv', directory / 'validation.json'):
            artifacts[str(file)] = digest(file)
    artifacts[str(root / 'e_adapter_v2_representation_diagnostics.csv')] = digest(root / 'e_adapter_v2_representation_diagnostics.csv')
    write_json(root / 'PART_B_REPRESENTATION_DIAGNOSTICS_COMPLETED.json', dict(status='completed', at=timestamp(),
        artifact_hashes=artifacts, canonical_methods=len(bundles), canonical_validation_passed=True,
        validator_sha256=digest(validator), plan_sha256=digest(plan_path), old_meta_test_used=False,
        claim_scope=spec['claim_scope']))
    print('E representation diagnostics completed; final E selection still awaits all decoder evidence.', flush=True)


if __name__ == '__main__':
    main()
