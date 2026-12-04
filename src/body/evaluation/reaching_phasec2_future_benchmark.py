"""Actual paired GPU cost of frozen and adapted future prediction paths."""
from __future__ import annotations

from pathlib import Path
import torch

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv, stable_seed
from src.body.evaluation.reaching_phasec2_benchmark import timed_gpu_call
from src.body.evaluation.reaching_phasec2_aer_costs import aer_flops
from src.body.evaluation.reaching_phasec1_costs import encoder_mac_flops, tcn_mac_flops
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_future_adaptation import FutureAdaptationExperiment


@torch.no_grad()
def run(config: dict) -> None:
    root = Path(config['outputs']['phaseC2_root']).resolve()
    destination = root / 'FUTURE_GPU_BENCHMARK_COMPLETED.json'
    if destination.exists():
        old = read_json(destination)
        assert old['status'] == 'completed'
        verify_hashes(old['artifact_hashes'])
        return
    lock_path = root / 'FUTURE_MODEL_LOCK.json'
    lock = read_json(lock_path)
    assert lock['status'] == 'locked'
    verify_hashes(lock['artifact_hashes']); verify_hashes(lock['checkpoint_hashes'])
    rows, artifacts = [], {}
    horizons = [0, 16, 32, 48, 64, 96]
    for branch in ('m6', 'ldf'):
        exp = FutureAdaptationExperiment(config, 'fold1', 0, branch, 'main', torch.device('cuda'))
        sid = exp.access.sessions('fold_test')[0]
        data = exp.data(sid, 'development_diagnostic')
        models = {kind: exp.fit_controller(kind) for kind in (('shared', 'context', 'gate') if branch == 'm6' else ('shared', 'context'))}
        mapping = ({'identity': 'm6_aer_identity', 'source': 'm6_aer_F0', 'shared': 'm6_aer_sharedF',
                    'context': 'm6_aer_contextF', 'gate': 'm6_aer_gatedF'} if branch == 'm6' else
                   {'source': 'ldf_aer_fixed', 'shared': 'ldf_aer_sharedHead', 'context': 'ldf_aer_contextHead'})
        frozen = {key: value.clone() for key, value in exp.encoder.state_dict().items()}
        for seconds in (30, 60):
            directory = root / 'future_gpu_benchmark' / branch
            context, origins = exp.episode(data, seconds,
                stable_seed('phaseC1_evaluation', 'fold1', sid, seconds, 'first', 0), 'first', 'test',
                exp.spec['evaluation_sample_step'], directory / f'indices_{seconds}.npz')
            raw = data.query('test', origins[:384], exp.device)[0][:, :100]
            parameters = exp.encoder.infer(exp.reference, context)
            case = dict(cx=parameters.cx, chunks=exp.encoder.context_latents(context, parameters))
            state = exp.encoder.encode(raw, parameters)[:, -1]
            reference_steps = sum(len(value) for value in exp.reference.chunks)
            counts = aer_flops(exp.encoder, seconds, reference_steps, len(exp.reference.chunks))
            extra_context_encoder = encoder_mac_flops(exp.encoder.base.encoder, sum(len(x) for x in context.chunks))
            if exp.encoder.location in ('AER1', 'AER6'):
                extra_context_encoder += 4*sum(len(x) for x in context.chunks)*96*exp.encoder.rank
            for kind, method in mapping.items():
                model = models.get(kind)
                gate, code = (model.infer(case, exp.reference_chunks) if model else (None, None))

                def decode(z):
                    if kind == 'identity':
                        return exp.encoder.base.velocity_decoder(z)[:, None].expand(-1, 6, -1)
                    if kind == 'source':
                        return exp.source_prediction(z, horizons)
                    return exp.basis_prediction(model.basis, z, code, horizons, gate)

                def infer_all():
                    p = exp.encoder.infer(exp.reference, context)
                    if model is None or kind == 'shared':
                        return p.a_e
                    local = dict(cx=p.cx, chunks=exp.encoder.context_latents(context, p))
                    return model.infer(local, exp.reference_chunks)[1]

                context_timing = timed_gpu_call(infer_all)
                controller_timing = timed_gpu_call(lambda: model.infer(case, exp.reference_chunks)[1]) if model else None
                context_flops = counts['context_multiply_add_flops']
                if kind in ('context', 'gate'):
                    context_flops += extra_context_encoder+tcn_mac_flops(model.qz,
                        sum(len(x) for x in case['chunks'])+sum(len(x) for x in exp.reference_chunks))
                    context_flops += 2*sum(layer.in_features*layer.out_features for layer in model.head if isinstance(layer, torch.nn.Linear))
                # The measured query returns all six registered horizons, up to384ms.
                query_encoder = counts['current_query_multiply_add_flops']-64
                if kind == 'identity':
                    state_flops, assembly = 64, 0
                elif branch == 'm6':
                    state_flops = 96*(2*16*32+2*32*16)+6*64
                    if model is not None:
                        state_flops += 96*2*16*16
                    assembly = 2*exp.rank*17*16 if model is not None else 0
                else:
                    state_flops = 6*64
                    assembly = (2*exp.rank*17*16+2*5*2*16*16+2*5*2*16) if model is not None else 0
                for batch in (1, 384):
                    marker = directory / f'{kind}_{seconds}_batch{batch}.json'
                    dependencies = dict(model_lock_sha256=digest(lock_path), implementation_sha256=digest(Path(__file__)),
                                        current_checkpoint_sha256=digest(exp.e_checkpoint))
                    if marker.exists():
                        saved = read_json(marker)
                        assert saved['dependencies'] == dependencies
                    else:
                        query = timed_gpu_call(lambda: decode(exp.encoder.encode(raw[:batch], parameters)[:, -1]))
                        cached = timed_gpu_call(lambda: decode(state[:batch]))
                        saved = dict(at=timestamp(), dependencies=dependencies, context=context_timing,
                            future_controller=controller_timing, query=query, cached_state_future=cached)
                        write_json(marker, saved)
                    rows.append(dict(method=method, branch=branch, fold_id='fold1', seed=0, session_id=sid,
                        context_seconds=seconds, batch_size=batch, horizons_ms='0,64,128,192,256,384',
                        GPU=torch.cuda.get_device_name(), context_seconds_median=saved['context']['wall_seconds_median'],
                        query_seconds_median=saved['query']['wall_seconds_median'],
                        query_seconds_p95=saved['query']['wall_seconds_p95'],
                        cached_state_future_seconds_median=saved['cached_state_future']['wall_seconds_median'],
                        query_seconds_per_window=saved['query']['wall_seconds_median']/batch,
                        context_multiply_add_flops=context_flops,
                        query_multiply_add_flops_batch=(query_encoder+state_flops)*batch+assembly,
                        future_operator_assembly_flops_per_batch=assembly,
                        frozen_source_parameters=sum(p.numel() for p in exp.encoder.base.parameters()),
                        shared_AER_parameters=sum(p.numel() for name, p in exp.encoder.named_parameters() if not name.startswith('base.')),
                        shared_future_parameters=0 if model is None else sum(p.numel() for p in model.parameters()),
                        frozen_callable_basis_values=0 if model is None else sum(v.numel() for v in model.basis.buffers()),
                        current_target_outputs=exp.e_arm['dof'], future_extra_outputs=0 if kind in ('source', 'identity', 'shared') else exp.rank+int(kind == 'gate'),
                        empirical_moments_outside_learned_budget=192, measurement_file=str(marker),
                        scope='resident tensors; frozen adapted reference chunks cached once; no loading/transfers/metrics',
                        FLOPs_scope='multiply-add only; excludes nonlinearities, elementwise operations and normalization'))
                    artifacts[str(marker)] = digest(marker)
        assert all(torch.equal(value, exp.encoder.state_dict()[key]) for key, value in frozen.items())
        del exp, models
        torch.cuda.empty_cache()
    table = root / 'phaseC2_future_gpu_benchmark.csv'
    write_csv(table, rows); artifacts[str(table)] = digest(table)
    write_json(destination, dict(status='completed', at=timestamp(), artifact_hashes=artifacts,
        actual_GPU_timing=True, warmup=5, repetitions=20, model_lock_sha256=digest(lock_path),
        representative_main_fold1_seed0_only=True, source_and_AER_tensors_unchanged=True))
