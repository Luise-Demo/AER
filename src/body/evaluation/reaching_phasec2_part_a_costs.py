"""Audit executed Part A capacity and saved CUDA context timings on CPU."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch import nn

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_csv, write_json
from src.body.evaluation.reaching_phasec1_costs import encoder_mac_flops, tcn_mac_flops
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec2_e1 import MatchedE1Experiment, e1_arm


def main() -> None:
    config, _ = load_config('configs/reaching/phaseC2_aer.yaml')
    root = Path(config['outputs']['phaseC2_root']).resolve()
    complete = read_json(root / 'PART_A_TRAINING_COMPLETED.json')
    rows, artifacts = [], {}
    for fold in ('fold1', 'fold2', 'fold3'):
        exp = MatchedE1Experiment(config, fold, torch.device('cpu'))
        for source in ('m3', 'm6'):
            for seed in (0, 1, 2):
                for frozen in (False, True):
                    arm = e1_arm(source, frozen=frozen)
                    path = exp.output / 'models' / arm['id'] / f'seed{seed}' / 'best_checkpoint.pt'
                    expected = complete['checkpoint_hashes'][str(path)]
                    if digest(path) != expected:
                        raise RuntimeError('Part A checkpoint changed')
                    artifacts[str(path)] = expected
                    record = read_json(path.parent / 'completed.json')
                    model = exp.model(arm, seed)
                    base = sum(p.numel() for p in model.base.parameters())
                    shared = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    auxiliary_frozen = sum(p.numel() for p in model.parameters()) - base - shared
                    if not frozen:
                        audit = record['final_modulation_audit']
                        assert base == audit['frozen_base_parameters']
                        assert shared == audit['shared_adapter_parameters']
                    query = encoder_mac_flops(model.base.encoder, 100) + 64
                    if frozen:
                        # ContextOE still evaluates its zero-gated latent correction.
                        query += 4 * 100 * 16 * model.rank
                        mix = 0
                    else:
                        query += 2 * 100 * model.rank * (96 + 96)
                        mix = 2 * model.matrix_count * 96 * model.rank + 2 * 96 * model.bias_count
                    head = 2 * sum(m.in_features * m.out_features for m in model.head if isinstance(m, nn.Linear))
                    ref_steps = sum(len(c) for c in exp.reference.chunks)
                    ref_chunks = len(exp.reference.chunks)
                    for seconds in (30, 60):
                        chunks = int(np.ceil(seconds / 4))
                        total = ref_steps + seconds * 250 - 7 * chunks
                        latent = total - 99 * (ref_chunks + chunks)
                        ctx = tcn_mac_flops(model.qx, total) + encoder_mac_flops(model.base.encoder, total)
                        ctx += tcn_mac_flops(model.qz, latent) + head
                        for style in ('first', 'random'):
                            timings = []
                            directory = exp.output / 'evaluations_current' / arm['id'] / f'seed{seed}'
                            for item in sorted(directory.glob(f'*_{seconds}_{style}_*.json')):
                                saved = read_json(item)
                                assert saved['model_checkpoint_sha256'] == expected
                                timings.append(saved['inference']['context_inference_seconds'])
                                artifacts[str(item)] = digest(item)
                            assert len(timings) == len(exp.access.sessions('fold_test')) * (1 if style == 'first' else 3)
                            rows.append(dict(fold_id=fold, source_family=source, seed=seed, method=arm['id'],
                                context_seconds=seconds, context_style=style, frozen_base_parameters=base,
                                unused_frozen_adapter_parameters=auxiliary_frozen, shared_learned_parameters=shared,
                                target_specific_coefficients=0 if frozen else 6,
                                current_active_coefficients=0 if frozen else 6,
                                future_active_coefficients=0, future_path='disabled_in_Part_A',
                                generated_but_inactive_coefficients=6 if frozen else 0,
                                effective_learned_modulation_dimension_upper_bound=0 if frozen else 5,
                                empirical_moments_computed=192, empirical_moments_active=0 if frozen else 192,
                                context_latency_seconds_mean=float(np.mean(timings)),
                                context_latency_seconds_median=float(np.median(timings)),
                                latency_measurements=len(timings), query_latency_seconds=None,
                                query_latency_status='not_measured_in_original_evaluation; common_GPU_benchmark_pending',
                                context_multiply_add_flops=ctx, current_query_multiply_add_flops=query,
                                basis_contraction_flops_per_query_batch=mix,
                                query_flops_with_amortized_contraction=query + mix / exp.spec['evaluation_batch_size'],
                                offline_adapter_training_seconds=record['offline_training_seconds'],
                                offline_oracle_basis_seconds=0,
                                note='Actual wrapper cost; repeated training costs must not be summed across contexts; '
                                     'FLOPs exclude nonlinearities, elementwise operations, normalization and transfers',
                                checkpoint_sha256=expected))
    assert len(rows) == 144
    output = root / 'part_a_parameter_accounting.csv'
    write_csv(output, rows)
    artifacts[str(output)] = digest(output)
    artifacts[str(Path(__file__).resolve())] = digest(Path(__file__))
    write_json(root / 'PART_A_PARAMETER_AUDIT.json', dict(status='passed', at=timestamp(),
        rows=len(rows), neural_forward_passes=0, context_latency_source='saved_synchronized_CUDA_measurements',
        query_latency_pending=True, artifact_hashes=artifacts))
    print(f'Part A capacity and context cost audit passed: {len(rows)} rows', flush=True)


if __name__ == '__main__':
    main()
