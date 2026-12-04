"""One common device/session/seed timing comparison after the AER choice is locked."""
from __future__ import annotations

from pathlib import Path
import torch

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.evaluation.reaching_phasec2_benchmark import current_benchmark
from src.body.trainers.reaching_phasec import restore
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment, timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_aer import AERExperiment
from src.body.trainers.reaching_phasec2_e1 import MatchedE1Experiment, e1_arm
from src.body.trainers.run_reaching_phasec1_part_a import model_plan


def run(config: dict) -> None:
    root = Path(config['outputs']['phaseC2_root']).resolve()
    completed_path = root / 'AER_CURRENT_BENCHMARK_COMPLETED.json'
    if completed_path.exists():
        record = read_json(completed_path)
        assert record['status'] == 'completed'
        verify_hashes(record['artifact_hashes'])
        return
    selection_path = root / 'AER_SELECTION.json'
    selection = read_json(selection_path)
    assert selection['status'] == 'locked'
    device = torch.device('cuda')
    exp = AERExperiment(config, 'fold1', device)
    sid = exp.access.sessions('fold_test')[0]
    data = exp.data(sid, 'development_diagnostic')
    directory = root / 'current_gpu_benchmark'
    contexts, raw = {}, {}
    for seconds in (30, 60):
        context, origins = exp.episode(data, seconds,
            stable_seed('phaseC1_evaluation', 'fold1', sid, seconds, 'first', 0),
            'first', 'test', exp.spec['evaluation_sample_step'], directory / f'indices_{seconds}.npz')
        contexts[seconds] = context
        raw[seconds] = data.query('test', origins[:384], device)[0][:, :100]
    e1 = MatchedE1Experiment(config, 'fold1', device)
    gru = DevelopmentExperiment(config, 'fold1', device)
    groups = [(exp, selection['retained_arms'], exp.output / 'models', 'C2_current_only')]
    groups.append((e1, [e1_arm(s, frozen=f) for s in ('m3', 'm6') for f in (False, True)],
                   e1.output / 'models', 'C2_matched_E1_or_frozen'))
    groups.append((gru, [a for a in model_plan() if a['id'] in ('gru_current_full_11', 'gru_future_full_11')],
                   Path('outputs/reaching/phaseC1_encoder_adapter/fold1/models').resolve(), 'C1_engineering_reference'))
    rows, artifacts = [], {}
    engineering = read_json(root / 'ENGINEERING_REFERENCE_AUDIT.json')['artifact_hashes']
    for factory, arms, models, role in groups:
        for arm in arms:
            checkpoint = models / arm['id'] / 'seed0/best_checkpoint.pt'
            expected = (engineering[str(checkpoint)] if role == 'C1_engineering_reference' else
                        selection['checkpoint_hashes'][str(checkpoint)] if role == 'C2_current_only' else
                        read_json(root / 'PART_A_TRAINING_COMPLETED.json')['checkpoint_hashes'][str(checkpoint)])
            assert digest(checkpoint) == expected
            model = factory.model(arm, 0)
            restore(checkpoint, model, device)
            for seconds in (30, 60):
                marker = directory / arm['id'] / f'{seconds}.json'
                dependency = dict(checkpoint_sha256=expected, selection_sha256=digest(selection_path),
                    driver_sha256=digest(Path(__file__)),
                    benchmark_helper_sha256=digest(Path('src/body/evaluation/reaching_phasec2_benchmark.py')),
                    episode_sha256=digest(directory / f'indices_{seconds}.npz'))
                if marker.exists():
                    saved = read_json(marker)
                    assert saved['dependencies'] == dependency
                else:
                    decode = ((lambda m, x, p: m(x, p)[:, 0]) if arm['family'] == 'gru' else
                              (lambda m, x, p: m.base.velocity_decoder(m.encode(x, p)[:, -1])))
                    result = current_benchmark(model, exp.reference, contexts[seconds], raw[seconds], decode)
                    saved = dict(at=timestamp(), dependencies=dependency, measurement=result,
                                 method=arm['id'], fold_id='fold1', seed=0, session_id=sid,
                                 role=role, scope='representative paired timing; not a latency confidence interval')
                    write_json(marker, saved)
                measurement = saved['measurement']
                for batch, query in measurement['query'].items():
                    rows.append(dict(method=arm['id'], context_seconds=seconds, batch_size=int(batch),
                        fold_id='fold1', seed=0, session_id=sid, role=role, device=measurement['GPU_name'],
                        context_wall_seconds_median=measurement['context']['wall_seconds_median'],
                        context_cuda_seconds_median=measurement['context']['cuda_seconds_median'],
                        query_wall_seconds_median=query['wall_seconds_median'],
                        query_wall_seconds_p95=query['wall_seconds_p95'],
                        query_cuda_seconds_median=query['cuda_seconds_median'],
                        query_wall_seconds_per_window=query['wall_seconds_per_window'],
                        warmup=query['warmup'], repetitions=query['repetitions'], synchronized=True,
                        scope=query['timed_scope'], measurement_json=str(marker)))
                artifacts[str(marker)] = digest(marker)
            del model
    table = root / 'phaseC2_current_gpu_benchmark.csv'
    write_csv(table, rows)
    artifacts[str(table)] = digest(table)
    write_json(completed_path, dict(status='completed', at=timestamp(), artifact_hashes=artifacts,
        checkpoint_seed=0, fold='fold1', session_id=sid, actual_GPU_timing=True,
        performance_or_architecture_selection=False, full_GRU_output_computation_included=True))
    print('Paired current GPU benchmark complete', flush=True)
