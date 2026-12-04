"""GPU extraction followed by frozen source probes; no adapter model selection here."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.models.reaching_phasec1_gru import RestrictedContextGRU, knockout
from src.body.trainers.reaching_phasec import restore
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment, timestamp
from src.body.trainers.run_reaching_phasec1_part_a import model_plan
from src.body.evaluation.reaching_phasec1_probes import (
    SourceProjection, fit_ridge, predict_ridge, mean_r2, behavior_geometry,
    rank_with_block_uncertainty, support_block_ids, temporal_summary, session_means, json_finite,
)


def require_part_a_training(root: Path) -> dict[str, str]:
    paths = [root / 'PART_A_TRAINING_COMPLETED.json', root / 'KNOCKOUT_COMPLETED.json']
    for stage in ('RESTRICTED', 'DOF', 'CAPACITY', 'OBJECTIVE'):
        path = root / f'PART_A_{stage}_COMPLETED.json'
        record = read_json(path)
        if record['status'] != 'completed' or digest(root / record['table']) != record['table_sha256']:
            raise RuntimeError(f'Incomplete or changed Part A stage: {stage}')
        for filename, expected in record['checkpoint_hashes'].items():
            if digest(Path(filename)) != expected:
                raise RuntimeError(f'Part A checkpoint changed: {filename}')
        paths.extend((path, root / record['table']))
    for path in paths[:2]:
        if read_json(path)['status'] != 'completed':
            raise RuntimeError('Part A training must finish before representation diagnostics')
    return {str(p): digest(p) for p in paths}


def select_restricted_winners(root: Path) -> dict:
    """Development-selected diagnostics; selection is disclosed, never confirmatory."""
    table = pd.read_csv(root / 'context_gru_restricted_variants.csv')
    table = session_means(table)
    base = table[(table.context_seconds == 60) & (table.context_style == 'first')]
    selections, rankings = {}, []
    for kind, horizons in (('current', [0]), ('future', [128, 256])):
        candidates = [f'gru_{kind}_observation_only_1', f'gru_{kind}_projection_only_11']
        selected = base[base.method.isin(candidates) & base.horizon_ms.isin(horizons)]
        if set(selected.method) != set(candidates) or not (selected.seed_count == 3).all():
            raise ValueError('Restricted selection needs both methods and all three seeds')
        if len(selected) != 11*len(candidates)*len(horizons):
            raise ValueError('Restricted selection needs all eleven development fold-test sessions')
        ranking = selected.groupby(['method','fold_id','session_id'], as_index=False).mean_r2.mean()
        scores = ranking.groupby('method').mean_r2.mean().sort_values(ascending=False)
        selections[kind] = str(scores.index[0])
        rankings.extend(dict(backbone=kind, method=str(k), mean_r2=float(v)) for k,v in scores.items())
    result = dict(status='locked_for_part_a_diagnostics', at=None, selected=selections,
        rankings=rankings, table_sha256=digest(root / 'context_gru_restricted_variants.csv'),
        criterion='60s first context; equally weighted fold-test sessions after seed averaging; '
                  'current h0, future mean h128/h256', old_meta_test_used=False,
        interpretation='development winner comparisons are exploratory')
    path = root / 'PART_A_RESTRICTED_WINNERS.json'
    if path.exists():
        if read_json(path) != result:
            raise RuntimeError('Part A diagnostic winner changed')
    else:
        write_json(path, result)
    return result


def diagnostic_arms(winners: dict) -> list[dict]:
    names = ['old_oe', 'gru_current_full_11', 'gru_future_full_11',
             winners['selected']['current'], winners['selected']['future']]
    arms = [dict(id='frozen_m6', family='frozen_m6', base='m6', objective='current')]
    arms += [a for a in model_plan() if a['id'] in names]
    for kind in ('current', 'future'):
        arm = next(a for a in arms if a['id'] == f'gru_{kind}_full_11').copy()
        arm.update(id=f'frozen_gru_{kind}', diagnostic_both_off=True,
                   checkpoint_arm=f'gru_{kind}_full_11')
        arms.append(arm)
    return arms


def checkpoint_identity(exp: DevelopmentExperiment, arm: dict, seed: int) -> tuple[Path, str]:
    if arm['family'] == 'frozen_m6':
        row = next(r for r in exp.audit['models'] if r['model'] == 'M6' and r['seed'] == seed)
        # Audit records use checkpoint_path, while some older records use checkpoint.
        path = Path(row.get('checkpoint_path', row.get('checkpoint', '')))
        if not path.is_file():
            raise FileNotFoundError(f'Cannot resolve audited M6 checkpoint: {row.keys()}')
        return path, row['checkpoint_sha256']
    path = exp.output / 'models' / arm.get('checkpoint_arm', arm['id']) / f'seed{seed}' / 'best_checkpoint.pt'
    completed = read_json(path.parent / 'completed.json')
    return path, completed['checkpoint_sha256']


@torch.no_grad()
def extract(exp: DevelopmentExperiment, model: torch.nn.Module, arm: dict,
            data, seconds: int, split: str, directory: Path, model_hash: str, spec: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    array_path, record_path = directory / 'representations.npz', directory / 'extraction.json'
    expected = dict(checkpoint_sha256=model_hash, session_id=data.session, split=split,
                    seconds=seconds, arm=arm, diagnostic_config=spec,
                    extractor_sha256=digest(Path(__file__)))
    if record_path.exists():
        record = read_json(record_path)
        if record['contract'] != expected or digest(array_path) != record['arrays_sha256']:
            raise RuntimeError(f'Changed diagnostic extraction: {directory}')
        with np.load(array_path, allow_pickle=False) as saved:
            return {k: saved[k] for k in saved.files}
    if array_path.exists():
        raise RuntimeError(f'Unsealed extraction requires preserved versioned recovery: {array_path}')
    context, origins = exp.episode(data, seconds,
        stable_seed('phaseC1_evaluation', exp.fold, data.session, seconds, 'first', 0),
        'first', split, spec['query_stride'], directory / 'indices.npz')
    model.eval()
    p = model.infer(exp.reference, context)
    if arm.get('diagnostic_both_off'):
        p = knockout(p, 'both_off')
    all_current, all_next, all_earlier, all_state, all_truth = [], [], [], [], []
    horizons = [h//4 for h in spec['probe_horizons_ms']]
    for begin in range(0, len(origins), exp.spec['evaluation_batch_size']):
        raw, truth = data.query(split, origins[begin:begin+exp.spec['evaluation_batch_size']], exp.device)
        # Continue to t+4 ms with observed future neural input only for the diagnostic teacher.
        sequence = raw[:, :101]
        if isinstance(model, RestrictedContextGRU):
            hidden = model.representation(sequence, p, layer='hidden')
            state = model.base.encoder.output_projection(hidden)
            primary, earlier = hidden, state
        else:
            captured = []
            hook = model.base.encoder.gru.register_forward_hook(lambda module, args, output: captured.append(output[0]))
            try:
                state = model.encode(sequence, p)
            finally:
                hook.remove()
            primary, earlier = state, captured[0]
        if begin == 0:
            causal = model.representation(raw[:,:100],p,layer='hidden')[:,99] if isinstance(
                model,RestrictedContextGRU) else model.encode(raw[:,:100],p)[:,99]
            torch.testing.assert_close(primary[:,99],causal,rtol=2e-5,atol=2e-6)
        all_current.append(primary[:,99].cpu().numpy())
        all_next.append(primary[:,100].cpu().numpy())
        all_earlier.append(earlier[:,99].cpu().numpy())
        all_state.append(state[:,99].cpu().numpy())
        all_truth.append(truth[:,horizons].cpu().numpy())
    arrays = dict(current=np.concatenate(all_current), teacher_next=np.concatenate(all_next),
        auxiliary_layer=np.concatenate(all_earlier), output_state=np.concatenate(all_state),
        truth=np.concatenate(all_truth), origins=origins, horizons_ms=np.asarray(spec['probe_horizons_ms']),
        context_intervals=context.intervals)
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError(f'Nonfinite extracted representation: {directory}')
    with array_path.open('xb') as handle:
        np.savez_compressed(handle, **arrays)
    write_json(record_path, dict(contract=expected, arrays_sha256=digest(array_path), at=timestamp(),
        indices_sha256=digest(directory / 'indices.npz'), source_parameters_frozen=True,
        primary_layer='gru_hidden' if isinstance(model, RestrictedContextGRU) else 'adapted_16d_state',
        auxiliary_layer='output_projection' if isinstance(model, RestrictedContextGRU) else 'gru_hidden',
        teacher_next_uses_future_neural_input=True, teacher_horizon_ms=4,
        query_history_steps=100, current_causality_checked=True, context_labels_absent=True))
    return arrays


def fit_source_probes(source: dict, spec: dict, directory: Path, *, seed: int) -> tuple:
    path, marker = directory / 'source_probes.npz', directory / 'source_probes.json'
    expected = dict(source_arrays_sha256=digest(directory / 'representations.npz'),
                    spec=spec, probe_code_sha256=digest(Path(__file__).with_name('reaching_phasec1_probes.py')))
    if marker.exists():
        record = read_json(marker)
        if record['contract'] != expected or digest(path) != record['weights_sha256']:
            raise RuntimeError('Source probe contract changed')
        with np.load(path, allow_pickle=False) as saved:
            projection = SourceProjection(saved['projection_mean'],saved['projection_scale'],
                                          saved['projection_components'],saved['projection_score_scale'])
            return projection, saved['velocity_weights'], saved['teacher_weights'], saved['speed_edges']
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(source['current']), min(len(source['current']),
                                      spec['probe_train_max_origins']), replace=False))
    projection = SourceProjection.fit(source['current'][indices], spec['common_probe_dimension'], role='source_train')
    x = projection.transform(source['current'][indices])
    y = source['truth'][indices]
    velocity = fit_ridge(x, y.reshape(len(y), -1), spec['ridge'], role='source_train')
    teacher = fit_ridge(x, projection.transform(source['teacher_next'][indices]), spec['ridge'], role='source_train')
    # Speeds are supplied in physical units by the caller, using unchanged source label statistics.
    edges = np.quantile(np.linalg.norm(source['physical_current_velocity'], axis=1), [1/3, 2/3])
    with path.open('xb') as handle:
        np.savez_compressed(handle, **projection.arrays(), velocity_weights=velocity,
                            teacher_weights=teacher, speed_edges=edges, fit_indices=indices,
                            fit_query_origins=source['origins'][indices])
    write_json(marker, dict(contract=expected, weights_sha256=digest(path), at=timestamp(),
        fit_role='source_train', no_target_transform_fit=True, common_input_dimension=spec['common_probe_dimension'],
        velocity_parameters=velocity.size, teacher_parameters=teacher.size,
        horizons_ms=spec['probe_horizons_ms'], fit_samples=len(indices)))
    return projection, velocity, teacher, edges


def diagnose(source: dict, target: dict, probes: tuple, spec: dict, *, seed: int) -> tuple:
    projection, velocity, teacher, edges = probes
    x, next_x = projection.transform(target['current']), projection.transform(target['teacher_next'])
    prediction = predict_ridge(x, velocity).reshape(target['truth'].shape)
    geometry, details = behavior_geometry(source['current'], source['physical_current_velocity'],
        target['current'], target['physical_current_velocity'], speed_edges=edges,
        minimum_samples=spec['minimum_samples_per_behavior_bin'], minimum_bins=spec['minimum_shared_behavior_bins'])
    rank = rank_with_block_uncertainty(target['current'], target['origins'],
        block_steps=spec['raw_block_steps'], samples=spec['rank_bootstrap_samples'], seed=seed)
    transition = predict_ridge(x, teacher)
    temporal = temporal_summary(x, target['origins'], step=spec['query_stride'])
    temporal.update(teacher_next_r2=mean_r2(next_x, transition),
        teacher_persistence_r2=mean_r2(next_x, x),
        teacher_next_rmse=float(np.sqrt(np.mean((next_x-transition)**2))),
        teacher_persistence_rmse=float(np.sqrt(np.mean((next_x-x)**2))),
        teacher_step_ms=4, probe_dimension=spec['common_probe_dimension'])
    rows = [dict(horizon_ms=h, source_linear_probe_r2=mean_r2(target['truth'][:,i],prediction[:,i]),
                 **geometry, **rank, **temporal) for i,h in enumerate(spec['probe_horizons_ms'])]
    return rows, dict(**details, common_scores=x, common_teacher_next=next_x,
                     velocity_probe_predictions=prediction, teacher_probe_predictions=transition)


def canonical_blocks(target: dict, diagnostic: dict, spec: dict, metadata: dict) -> tuple[list, list, list]:
    block_ids = support_block_ids(target['origins'], spec['raw_block_steps'])
    blocks = [(k, np.flatnonzero(block_ids == k)) for k in np.unique(block_ids[block_ids >= 0])]
    # Every block uses the same relative grid even when the global query stride phase differs.
    length = max((len(indices) for _, indices in blocks), default=0)
    blocks = [(k, indices) for k, indices in blocks if len(indices) == length]
    if length < 8 or len(blocks) < 2:
        raise ValueError('Canonical export requires at least two guarded continuous blocks')
    arrays, auxiliary, records = [], [], []
    for block, indices in blocks[:spec['canonical_blocks_per_session']]:
        indices = indices[:length]
        arrays.append(diagnostic['common_scores'][indices])
        auxiliary.append(target['auxiliary_layer'][indices])
        first = int(target['origins'][indices[0]])
        records.append(dict(**metadata, trial_id=f'{metadata["group_id"]}_rawblock{block}',
            condition='continuous_reaching', source_index=first,
            original_time_start=first*.004, original_time_step=.004,
            latent_time_start=first*.004, latent_time_step=spec['query_stride']*.004,
            raw_block_steps=spec['raw_block_steps'], raw_block_start=int(block)*spec['raw_block_steps'],
            trial_definition='nonoverlapping_4s_raw_support_block_not_behavioral_trial',
            context_query_disjoint=True, common_dimension=spec['common_probe_dimension']))
    return arrays, auxiliary, records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_diagnostics.yaml')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    root, spec = Path(config['outputs']['phaseC1_root']).resolve(), config['phaseC1_diagnostics']
    if not torch.cuda.is_available():
        raise RuntimeError('Formal representation extraction requires an idle CUDA GPU')
    dependencies = require_part_a_training(root)
    winners = select_restricted_winners(root)
    rows, artifacts = [], dict(dependencies)
    bundles: dict[str, tuple[list,list,list]] = {}
    for fold in ('fold1','fold2','fold3'):
        exp = DevelopmentExperiment(config, fold, torch.device('cuda:0'))
        source_data = exp.data(exp.spec['source_session'], 'source_training')
        norm = exp.audit['normalization']
        for seed in exp.spec['seeds']:
            for arm in diagnostic_arms(winners):
                model = exp.model(arm, seed)
                path, expected_hash = checkpoint_identity(exp, arm, seed)
                if digest(path) != expected_hash:
                    raise RuntimeError(f'Frozen diagnostic model changed: {path}')
                if arm['family'] != 'frozen_m6':
                    restore(path, model, exp.device)
                model.requires_grad_(False); model.eval()
                directory = exp.output / 'diagnostics' / arm['id'] / f'seed{seed}'
                source_dir = directory / 'source_train'
                source = extract(exp,model,arm,source_data,spec['source_context_seconds'],
                                 'train',source_dir,expected_hash,spec)
                source['physical_current_velocity'] = source['truth'][:,0]*np.asarray(norm['velocity_std'])+np.asarray(norm['velocity_mean'])
                probes = fit_source_probes(source,spec,source_dir,seed=stable_seed('source_probe',fold,seed))
                artifacts[str(source_dir/'source_probes.json')] = digest(source_dir/'source_probes.json')
                for sid in exp.access.sessions('fold_test'):
                    data = exp.data(sid,'development_diagnostic')
                    for seconds in spec['target_context_seconds']:
                        target_dir = directory / f'{sid}_{seconds}'
                        target = extract(exp,model,arm,data,seconds,'test',target_dir,expected_hash,spec)
                        target['physical_current_velocity'] = target['truth'][:,0]*np.asarray(norm['velocity_std'])+np.asarray(norm['velocity_mean'])
                        metrics_path = target_dir / 'diagnostics.json'
                        arrays_path = target_dir / 'diagnostics.npz'
                        dependency = dict(extraction_sha256=digest(target_dir/'extraction.json'),
                            source_probe_sha256=digest(source_dir/'source_probes.json'),
                            probe_code_sha256=digest(Path(__file__).with_name('reaching_phasec1_probes.py')))
                        if metrics_path.exists():
                            old = read_json(metrics_path)
                            if old['dependencies'] != dependency or digest(arrays_path) != old['arrays_sha256']:
                                raise RuntimeError('Changed saved diagnostics')
                            local = old['rows']
                            with np.load(arrays_path,allow_pickle=False) as saved:
                                details = {k:saved[k] for k in saved.files}
                        else:
                            local, details = diagnose(source,target,probes,spec,seed=stable_seed('rank',fold,seed,sid))
                            local = [dict(fold_id=fold,session_id=sid,seed=seed,method=arm['id'],
                                context_seconds=seconds,context_style='first',representation_layer=
                                'gru_hidden' if arm['family']=='gru' else 'adapted_16d_state',
                                evaluation_scope='development_diagnostic',**r) for r in local]
                            with arrays_path.open('xb') as handle:
                                np.savez_compressed(handle,**details)
                            write_json(metrics_path,json_finite(dict(rows=local,dependencies=dependency,
                                arrays_sha256=digest(arrays_path),at=timestamp())))
                        rows.extend(local)
                        artifacts[str(metrics_path)] = digest(metrics_path)
                        if seed == spec['canonical_seed'] and seconds == spec['primary_statistic_context_seconds']:
                            metadata = dict(entity_id='Indy',group_id=sid,fold_id=fold,split='test',
                                layer='source_fitted_16d_probe_scores',checkpoint=str(path),seed=seed,
                                preprocessing_id=digest(source_dir/'source_probes.json'),task_id='reaching')
                            values,auxiliary,records = canonical_blocks(target,details,spec,metadata)
                            existing = bundles.setdefault(arm['id'],([],[],[]))
                            existing[0].extend(values); existing[1].extend(auxiliary); existing[2].extend(records)
                        print(f'Diagnostics {fold} {arm["id"]} seed={seed} {sid} {seconds}s',flush=True)
                del model
    write_csv(root/'gru_representation_diagnostics.csv',rows)
    for method,(arrays,auxiliary,records) in bundles.items():
        minimum = min(len(x) for x in arrays)
        directory = root/'canonical_latents'/method
        directory.mkdir(parents=True,exist_ok=True)
        path = directory/'latents.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as saved:
                if not np.array_equal(saved['Z'],np.stack([x[:minimum] for x in arrays])):
                    raise RuntimeError('Existing canonical latent bundle changed')
        else:
            with path.open('xb') as handle:
                np.savez_compressed(handle,Z=np.stack([x[:minimum] for x in arrays]),
                    auxiliary=np.stack([x[:minimum] for x in auxiliary]))
        write_csv(directory/'trials.csv',records)
        artifacts[str(path)] = digest(path)
        artifacts[str(directory/'trials.csv')] = digest(directory/'trials.csv')
    artifacts[str(root/'gru_representation_diagnostics.csv')] = digest(root/'gru_representation_diagnostics.csv')
    write_json(root/'PART_A_DIAGNOSTICS_COMPLETED.json',dict(status='completed',at=timestamp(),
        artifact_hashes=artifacts,canonical_validation_still_required=True,
        claim_scope=spec['claim_scope'],old_meta_test_used=False))


if __name__ == '__main__':
    main()
