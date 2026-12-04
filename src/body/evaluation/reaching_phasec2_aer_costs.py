"""Analytical executed AER multiply-add costs plus measured GPU timing."""
from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec1_costs import encoder_mac_flops, tcn_mac_flops
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec2_aer import AERExperiment


def operator_assembly_flops(model: nn.Module) -> int:
    def basis_cost(basis: nn.Module) -> int:
        count, outputs, rank = basis.left.shape
        inputs = basis.right.shape[1]
        # Materialize each U_k V_k^T, then sum the code-weighted directions.
        return 2*count*outputs*inputs*(rank+1)

    if model.location == 'FullHyper':
        return 0  # Full deltas already came from the counted output head.
    if model.location == 'AER0':
        return 2*96*model.count
    if model.location == 'AER1':
        return 2*96*(model.gain_count+model.bias_count)+2*model.rank*model.mix_count+2*96*96*model.rank
    if model.location in ('AER2', 'AER3', 'AER4'):
        return basis_cost(model.correction)
    result = basis_cost(model.projection_basis)+basis_cost(model.ih_basis)
    if model.location == 'AER6':
        section = model.slices['channel']
        count = section.stop-section.start
        result += 4*96*count+2*model.rank*count+2*96*96*model.rank
    return result


def aer_flops(model: nn.Module, seconds: int, reference_steps: int, reference_chunks: int) -> dict:
    chunks = math.ceil(seconds/4)
    steps = reference_steps+seconds*250-7*chunks
    latent_steps = steps-99*(reference_chunks+chunks)
    if latent_steps <= 0:
        raise ValueError('Context has no post-warmup latent samples')
    head = 2*sum(m.in_features*m.out_features for m in model.head if isinstance(m, nn.Linear))
    assembly = operator_assembly_flops(model)
    context = tcn_mac_flops(model.qx, steps)+encoder_mac_flops(model.base.encoder, steps)
    context += tcn_mac_flops(model.qz, latent_steps)+head+assembly
    query = encoder_mac_flops(model.base.encoder, 100)+2*16*2
    if model.location in ('AER1', 'AER6'):
        query += 4*100*96*model.rank
    return dict(context_multiply_add_flops=context, current_query_multiply_add_flops=query,
        context_operator_assembly_flops=assembly, operator_assembly_occurrences_per_context=1,
        operator_assembly_occurrences_per_query_batch=0,
        current_query_flops_batch384=query*384, empirical_moments_computed=192,
        approximation='multiply plus add=2 FLOPs; excludes nonlinearities, elementwise operations, normalization and transfers')


def main() -> None:
    config, _ = load_config('configs/reaching/phaseC2_part_b.yaml')
    root = Path(config['outputs']['phaseC2_root']).resolve()
    completed = read_json(root / 'AER_FACTORIAL_COMPLETED.json')
    assert completed['status'] == 'completed'
    verify_hashes(completed['artifact_hashes'])
    verify_hashes(read_json(root / 'AER_CURRENT_BENCHMARK_COMPLETED.json')['artifact_hashes'])
    lock = read_json(root / 'AER_SELECTION.json')
    timing = pd.read_csv(root / 'phaseC2_current_gpu_benchmark.csv')
    exp = AERExperiment(config, 'fold1', torch.device('cpu'))
    ref_steps, ref_chunks = sum(len(x) for x in exp.reference.chunks), len(exp.reference.chunks)
    rows, artifacts = [], {}
    for arm in lock['retained_arms']:
        model = exp.model(arm, 0)  # Architecture accounting only; no neural forward.
        frozen = sum(p.numel() for p in model.base.parameters())
        shared = sum(p.numel() for p in model.parameters() if p.requires_grad)
        for fold in ('fold1', 'fold2', 'fold3'):
            for seed in (0, 1, 2):
                parent = root / fold / 'partB/models' / arm['id'] / f'seed{seed}'
                checkpoint = parent / 'best_checkpoint.pt'
                expected = completed['checkpoint_hashes'][str(checkpoint)]
                assert digest(checkpoint) == expected
                record = read_json(parent / 'completed.json')
                assert record['checkpoint_sha256'] == expected
                audit = record['final_modulation_audit']
                assert audit['frozen_base_parameters'] == frozen and audit['shared_adapter_parameters'] == shared
                for seconds in (30, 60):
                    bench = timing[timing.method.eq(arm['id']) & timing.context_seconds.eq(seconds)]
                    assert set(bench.batch_size) == {1, 384}
                    bench = bench.set_index('batch_size')
                    for style in ('first', 'random'):
                        values = []
                        directory = root / fold / 'partB/evaluations_current' / arm['id'] / f'seed{seed}'
                        for marker in directory.glob(f'*_{seconds}_{style}_*.json'):
                            saved = read_json(marker)
                            assert saved['model_checkpoint_sha256'] == expected
                            values.append(saved['inference']['context_inference_seconds'])
                        assert values and np.isfinite(values).all()
                        rows.append(dict(fold_id=fold, seed=seed, method=arm['id'], source_family=arm['base'],
                            location=arm['location'], context_seconds=seconds, context_style=style,
                            frozen_base_parameters=frozen, shared_learned_parameters=shared,
                            target_specific_coefficients=arm['dof'], current_active_coefficients=arm['dof'],
                            future_active_coefficients=0,
                            effective_modulation_dimension_upper_bound=audit['effective_modulation_dimension_upper_bound'],
                            learned_dimension_conditions_on_fixed_empirical_moments=True,
                            target_empirical_neural_values=192, reference_empirical_values=192,
                            complete_O_composed_map_is_not_bounded_by_learned_code_dimension=True,
                            context_latency_seconds_mean=float(np.mean(values)),
                            context_latency_seconds_median=float(np.median(values)), context_latency_measurements=len(values),
                            representative_query_batch1_seconds=bench.loc[1, 'query_wall_seconds_median'],
                            representative_query_batch384_seconds=bench.loc[384, 'query_wall_seconds_median'],
                            representative_query_seed=0, representative_query_fold='fold1',
                            representative_query_session=bench.loc[1, 'session_id'],
                            representative_GPU=bench.loc[1, 'device'],
                            offline_adapter_training_seconds=record['offline_training_seconds'],
                            offline_oracle_basis_seconds=0, checkpoint_sha256=expected,
                            **aer_flops(model, seconds, ref_steps, ref_chunks)))
                artifacts[str(parent / 'completed.json')] = digest(parent / 'completed.json')
        del model
    output = root / 'aer_detailed_cost_accounting.csv'
    write_csv(output, rows)
    artifacts[str(output)] = digest(output)
    artifacts[str(Path(__file__).resolve())] = digest(Path(__file__))
    write_json(root / 'AER_DETAILED_COST_AUDIT.json', dict(status='passed', at=timestamp(), artifact_hashes=artifacts,
        formal_neural_forward_passes_in_this_audit=0, actual_query_latency=True,
        representative_latency_not_measured_per_checkpoint=True, rows=len(rows)))
    print('Detailed AER FLOP/parameter/offline-cost and GPU latency accounting complete', flush=True)


if __name__ == '__main__':
    main()
