"""One locked retrospective campaign and a separately reserved Loco transfer track."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import argparse
import copy
import csv
import fcntl
from pathlib import Path
import h5py
import numpy as np
import torch

from src.body.data.odoherty_reaching import load_config, session_path_from_config, select_channel_indices, _matlab_string
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed, SessionData
from src.body.models.reaching_context_adaptation import ContextGRU, freeze
from src.body.models.reaching_phasec1_flow import ContextFlowAdapter
from src.body.models.reaching_phasec1_gru import RestrictedContextGRU
from src.body.trainers.reaching_phasec import restore, physical_metrics
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment, timestamp
from src.body.trainers.reaching_phasec1_contextf import FlowAdaptationExperiment
from src.body.trainers.reaching_phasec1_flow_gru import MatchedFlowGRUExperiment
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def final_lock(root: Path, config_path: Path) -> dict:
    path = root / 'RETROSPECTIVE_MODEL_LOCK.json'
    if path.exists():
        result = read_json(path)
        if (result.get('status') != 'locked' or not result.get('artifact_hashes')
                or result.get('deployment_fold') != 'fold3' or result.get('seeds') != [0, 1, 2]):
            raise PermissionError('An actual complete model lock is required')
        verify_hashes(result['artifact_hashes'])
        return result
    if not (root / 'PART_C_REVIEW.md').is_file():
        raise RuntimeError('Review actual Part C report, F1–F3 and primary evidence before final transfer')
    hashes = {}
    for name in ('PART_A_DECISIONS.json', 'E_ADAPTER_V2_SELECTION.json', 'PART_C_BASIS_COMPLETED.json',
                 'PART_C_ADAPTATION_COMPLETED.json', 'PART_C_REPORT_COMPLETED.json'):
        marker = root / name
        result = read_json(marker)
        if 'artifact_hashes' not in result:
            raise RuntimeError(f'Missing final-stage evidence hashes: {marker}')
        verify_hashes(result['artifact_hashes'])
        hashes.update(result['artifact_hashes']); hashes[str(marker)] = digest(marker)
    for marker_path in read_json(root / 'PART_C_BASIS_COMPLETED.json')['artifact_hashes']:
        result = read_json(Path(marker_path))
        verify_hashes(result['artifact_hashes']); hashes.update(result['artifact_hashes'])
    for p in [config_path, Path(__file__).resolve(), root / 'FINAL_EVALUATION_PROTOCOL.md', root / 'PART_C_REVIEW.md',
              root / 'PART_C_GRU_COMPARISON_PROTOCOL.md', root / 'LOCO_RESERVATION.json',
              *root.glob('fold3/models/*/seed*/best_checkpoint.pt')]:
        hashes[str(p.resolve())] = digest(p)
    result = dict(status='locked', at=timestamp(), artifact_hashes=hashes, deployment_fold='fold3',
        seeds=[0, 1, 2], contexts_seconds=[30, 60], primary_context_style='first', random_repeats=3,
        E_selection='current_only_development', F_primary='main_context_without_gate',
        retrospective_scope='previously_exposed_non_confirmatory',
        Loco_scope='locally_reserved_cross_animal_confirmatory_transfer', retrospective_used_for_selection=False)
    write_json(path, result)
    return result


class FinalAccess:
    def __init__(self, root: Path, sessions: list[str], scope: str) -> None:
        self.root, self.allowed, self.scope = root, set(sessions), scope

    def check(self, sid: str, purpose: str) -> None:
        if sid not in self.allowed or purpose != 'locked_final_evaluation':
            raise PermissionError('Only explicitly locked final sessions may be accessed')
        lock = self.root / 'RETROSPECTIVE_MODEL_LOCK.json'
        record = read_json(lock)
        if record['status'] != 'locked' or not record.get('artifact_hashes'):
            raise PermissionError('Missing actual final lock')
        verify_hashes(record['artifact_hashes'])
        from src.body.utils import artifact_json as json
        with (self.root / 'final_session_access.jsonl').open('a') as handle:
            handle.write(json.dumps(dict(at=timestamp(), session_id=sid, purpose=purpose, scope=self.scope,
                                        final_lock_sha256=digest(lock)))+'\n')


def compatible_loco(config: dict, root: Path, registry: list[str], sessions: list[str]) -> list[str]:
    existing = root / 'LOCO_COMPATIBILITY.json'
    if existing.exists():
        record = read_json(existing)
        if record['final_lock_sha256'] != digest(root / 'RETROSPECTIVE_MODEL_LOCK.json'):
            raise RuntimeError('Loco compatibility has a different final lock')
        verify_hashes(record['input_hashes'])
        return [r['session_id'] for r in record['sessions'] if r['compatible']]
    rows, hashes = [], {}
    audit = read_json(Path(config['phaseC1']['old_phaseC_root']) / 'provenance_audit.json')
    access = FinalAccess(root, sessions, 'locally_reserved_Loco_compatibility')
    for sid in sessions:
        access.check(sid, 'locked_final_evaluation')
        path = session_path_from_config(config, sid).resolve()
        row = dict(session_id=sid, file=str(path), compatible=False)
        try:
            hashes[str(path)] = digest(path)
            with h5py.File(path, 'r') as handle:
                refs = np.asarray(handle['chan_names']).reshape(-1)
                names = [_matlab_string(handle, r) for r in refs]
                row.update(channel_count=len(names), channel_names=names,
                           requested_M1_channel_count=len(registry),
                           missing_channels=sorted(set(registry)-set(names)))
                selected = select_channel_indices(names, neural_region='M1', channel_registry=registry)
                row['selected_channel_indices'] = list(map(int, selected))
                row['available_metadata_keys'] = sorted(handle.keys())
            data = SessionData(config, sid, audit)
            for split in ('train', 'validation', 'test'):
                values = data.aligned[split].velocity
                if not np.isfinite(values).all() or np.any(values.std(0) < 1e-8):
                    raise ValueError(f'Invalid or constant behavior in {split}; R2 is not evaluable')
            # Require both declared contexts and full original temporal support.
            for seconds in (30, 60):
                data.context(seconds, stable_seed('phaseC1_evaluation', 'fold3', sid, seconds, 'first', 0), 'first')
            row.update(compatible=True, original_preprocessing_applied=True,
                       metadata=data.metadata, fixed_Indy_behavior_normalization=True)
            del data
        except (ValueError, KeyError, OSError) as error:
            row.update(error_type=type(error).__name__, reason=str(error))
        rows.append(row)
    write_json(existing, dict(at=timestamp(), final_lock_sha256=digest(root / 'RETROSPECTIVE_MODEL_LOCK.json'),
        sessions=rows, input_hashes=hashes, electrode_slot_not_neuron_identity=True,
        exposure_scope='seven locally reserved files; prior exposure elsewhere cannot be ruled out'))
    return [r['session_id'] for r in rows if r['compatible']]


def baseline_models(exp: DevelopmentExperiment, seed: int) -> dict:
    chosen = {'old_oe', 'gru_current_full_11', 'gru_current_observation_only_1', 'gru_current_projection_only_11',
              'gru_future_full_11', 'gru_future_observation_only_1', 'gru_future_projection_only_11'}
    arms = [a for a in read_json(exp.root / 'PART_A_MODEL_PLAN.json')['arms'] if a['id'] in chosen]
    arms += [dict(id=family, family=family, base='m6', objective='current')
             for family in ('frozen_m6', 'target_stat')]
    result = {}
    for arm in arms:
        model = exp.model(arm, seed)
        path = exp.root / 'fold3/models' / arm['id'] / f'seed{seed}/best_checkpoint.pt'
        if arm['id'] in chosen:
            if str(path) not in read_json(exp.root / 'RETROSPECTIVE_MODEL_LOCK.json')['artifact_hashes']:
                raise PermissionError('Baseline checkpoint missing from final lock')
            restore(path, model, exp.device)
        result[arm['id']] = freeze(model)
    return result


@torch.no_grad()
def evaluate_track(config: dict, root: Path, sessions: list[str], scope: str) -> None:
    directory = root / 'final_transfer' / scope
    directory.mkdir(parents=True, exist_ok=True)
    final_hash = digest(root / 'RETROSPECTIVE_MODEL_LOCK.json')
    marker = directory / 'COMPLETED.json'
    if marker.exists():
        record = read_json(marker)
        if record['lock_sha256'] != final_hash:
            raise RuntimeError('Final evaluation design changed')
        verify_hashes(record['artifact_hashes'])
        return
    all_rows, artifacts = [], {}
    if not sessions:
        write_json(marker, dict(status='not_evaluable', at=timestamp(), lock_sha256=final_hash,
            artifact_hashes={}, reason='No reserved Loco file meets the unchanged data contract'))
        return
    for seed in (0, 1, 2):
        exp = DevelopmentExperiment(config, 'fold3', torch.device('cuda'))
        access = FinalAccess(root, sessions, scope)
        exp.access = access
        baselines = baseline_models(exp, seed)
        flows, models = {}, {}
        for track in ('main', 'cross'):
            flow = FlowAdaptationExperiment(config, 'fold3', seed, track, exp.device)
            flow.access = access
            flows[track] = flow
            for kind in ('context', 'shared', 'gate'):
                model = ContextFlowAdapter(copy.deepcopy(flow.basis), track, kind,
                    flow.flow_spec['context_width'], flow.flow_spec['context_head_width']).to(exp.device)
                path = flow.output / 'models' / kind / 'best_checkpoint.pt'
                if str(path) not in read_json(root / 'RETROSPECTIVE_MODEL_LOCK.json')['artifact_hashes']:
                    raise PermissionError('Context-F checkpoint missing from final lock')
                restore(path, model, exp.device)
                models[track, kind] = freeze(model)
            for budget in ('11', 'matched'):
                gru_exp = MatchedFlowGRUExperiment(flow, budget)
                path = gru_exp.output / 'models' / gru_exp.arm['id'] / f'seed{seed}/best_checkpoint.pt'
                if str(path) not in read_json(root / 'RETROSPECTIVE_MODEL_LOCK.json')['artifact_hashes']:
                    raise PermissionError('Matched GRU missing from final lock')
                saved = load_checkpoint(path, map_location='cpu', weights_only=False)
                hidden = saved['model_state']['head.0.weight'].shape[0]
                model = RestrictedContextGRU(exp.base(seed, 'gru_future'), exp.audit['normalization'],
                    gru_exp.arm['dof'], 'full', exp.spec['context_width'], hidden).to(exp.device)
                restore(path, model, exp.device)
                baselines[gru_exp.arm['id']] = freeze(model)
                del gru_exp
        for sid in sessions:
            data = exp.data(sid, 'locked_final_evaluation')
            for seconds in (60, 30):
                for style in ('first', 'random'):
                    for repeat in range(1 if style == 'first' else 3):
                        label = f'{sid}_{seconds}_{style}_{repeat}'
                        local_directory = directory / f'seed{seed}'
                        local_directory.mkdir(parents=True, exist_ok=True)
                        record_path = local_directory / f'{label}.json'
                        if record_path.exists():
                            record = read_json(record_path)
                            if record['lock_sha256'] != final_hash:
                                raise RuntimeError('Final prediction has a different lock')
                            verify_hashes(record['artifact_hashes'])
                            all_rows.extend(record['rows']); artifacts.update(record['artifact_hashes'])
                            continue
                        context_seed = stable_seed('phaseC1_evaluation', 'fold3', sid, seconds, style, repeat)
                        context, origins = exp.episode(data, seconds, context_seed, style, 'test',
                            exp.spec['evaluation_sample_step'], local_directory / 'indices' / f'{label}.npz')
                        rows, prediction_hashes = [], {}
                        for name, model in baselines.items():
                            horizons = [0] if isinstance(model, ContextGRU) and model.base.future_steps == 0 else [0, 16, 32, 48, 64, 96]
                            truth, prediction, detail = exp.predict(data, 'test', origins, model, context, horizons)
                            path = local_directory / f'{label}_{name}.npz'
                            if not np.isfinite(prediction).all():
                                raise FloatingPointError('Final baseline predictions are nonfinite')
                            np.savez_compressed(path, truth=truth, predictions=prediction, query_origins=origins,
                                context_intervals=context.intervals, horizons_ms=np.asarray(horizons)*4)
                            prediction_hashes[str(path)] = digest(path)
                            rows.extend(dict(fold_id='fold3', session_id=sid, seed=seed, method=name,
                                context_seconds=seconds, context_style=style, repeat=repeat, horizon_ms=h*4,
                                track='baseline', evaluation_scope=scope,
                                **physical_metrics(truth[:, i], prediction[:, i], exp.audit)) for i, h in enumerate(horizons))
                        for track, flow in flows.items():
                            case = flow.case(sid, 'locked_final_evaluation', 'test', seconds, context_seed,
                                style, label, evaluation=True)
                            np.testing.assert_array_equal(case['query_origins'], origins)
                            predictions = {}
                            for kind in ('context', 'shared', 'gate'):
                                predictions[kind], _ = flow.predict_case(models[track, kind], case, case['horizons'])
                            # Reuse the same frozen E and origins for both F attribution controls.
                            for kind in ('identity', 'F0'):
                                truth_control, predicted, _ = flow.predict(data, 'test', origins, flow.encoder,
                                    context, case['horizons'], identity=kind == 'identity')
                                np.testing.assert_array_equal(truth_control, case['y'].cpu().numpy())
                                predictions[kind] = torch.as_tensor(predicted, device=exp.device)
                            for kind, value in predictions.items():
                                if not torch.isfinite(value).all():
                                    raise FloatingPointError('Final flow rollout is nonfinite')
                                torch.testing.assert_close(value[:, 0], predictions['identity'][:, 0], rtol=1e-6, atol=1e-6)
                                path = local_directory / f'{label}_{track}_E_v2_{kind}.npz'
                                truth, prediction = case['y'].cpu().numpy(), value.cpu().numpy()
                                np.savez_compressed(path, truth=truth, predictions=prediction, query_origins=origins,
                                    context_intervals=context.intervals, horizons_ms=np.asarray(case['horizons'])*4)
                                prediction_hashes[str(path)] = digest(path)
                                rows.extend(dict(fold_id='fold3', session_id=sid, seed=seed, method=f'E_v2_{kind}',
                                    context_seconds=seconds, context_style=style, repeat=repeat, horizon_ms=h*4,
                                    track=track, evaluation_scope=scope, K=flow.rank,
                                    **physical_metrics(truth[:, i], prediction[:, i], exp.audit)) for i, h in enumerate(case['horizons']))
                        write_json(record_path, dict(at=timestamp(), rows=rows, artifact_hashes=prediction_hashes,
                                                     lock_sha256=final_hash))
                        all_rows.extend(rows); artifacts.update(prediction_hashes)
            print(f'Final transfer {scope} seed={seed} session={sid} completed', flush=True)
        del flows, models, baselines, exp
        torch.cuda.empty_cache()
    table = root / ('retrospective_old_metatest.csv' if scope == 'previously_exposed_non_confirmatory'
                    else 'loco_reserved_confirmatory.csv')
    write_csv(table, all_rows)
    artifacts[str(table)] = digest(table)
    write_json(marker, dict(status='completed', at=timestamp(), lock_sha256=final_hash,
        artifact_hashes=artifacts, sessions=sessions, seeds=[0, 1, 2], design_changed_after_evaluation=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_part_c.yaml')
    parser.add_argument('--lock-only', action='store_true')
    args = parser.parse_args()
    config, config_path = load_config(args.config)
    root = Path(config['outputs']['phaseC1_root']).resolve()
    config['outputs']['phaseC_root'] = str(root)
    handle = (root / 'final_transfer_campaign.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    final_lock(root, config_path)
    if args.lock_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Final prediction and state extraction require CUDA')
    torch.set_num_threads(4)
    with (root / 'phaseC1_development_folds.csv').open() as handle:
        sessions = [r['session_id'] for r in csv.DictReader(handle)
                    if r['fold_id'] == 'fold3' and r['role'] == 'retrospective_reserved']
    if len(sessions) != 12:
        raise RuntimeError('Expected the 12 exposed old chronological meta-test sessions')
    evaluate_track(config, root, sessions, 'previously_exposed_non_confirmatory')
    reservation = read_json(root / 'LOCO_RESERVATION.json')
    audit = read_json(Path(config['phaseC1']['old_phaseC_root']) / 'provenance_audit.json')
    loco = compatible_loco(config, root, audit['channel_registry'], reservation['no_local_usage_evidence_found'])
    evaluate_track(config, root, loco, 'locally_reserved_cross_animal_confirmatory_transfer')
    write_json(root / 'FINAL_TRANSFER_COMPLETED.json', dict(status='completed', at=timestamp(),
        retrospective_sessions=len(sessions), compatible_reserved_Loco_sessions=len(loco),
        final_lock_sha256=digest(root / 'RETROSPECTIVE_MODEL_LOCK.json')))


if __name__ == '__main__':
    main()
