"""Count shared E capacity and actual frozen-state computation separately from outputs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.body.data.reaching_phasec import digest, read_json, write_csv
from src.body.evaluation.reaching_phasec1_costs import encoder_mac_flops, tcn_mac_flops
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment


def encoder_accounting(config: dict) -> Path:
    root = Path(config['outputs']['phaseC1_root']).resolve()
    completed = read_json(root / 'PART_B_TRAINING_COMPLETED.json')
    rows, experiments = [], {}
    for name, expected in completed['checkpoint_hashes'].items():
        path = Path(name)
        if digest(path) != expected:
            raise RuntimeError('E accounting checkpoint changed')
        record = read_json(path.parent / 'completed.json')
        arm, seed, fold = record['arm'], record['seed'], record['contract']['fold']
        if fold not in experiments:
            experiments[fold] = EncoderExperiment(config, fold, torch.device('cpu'))
        exp = experiments[fold]
        model = exp.model(arm, seed)
        audit = record['final_modulation_audit']
        frozen = sum(p.numel() for p in model.base.parameters())
        shared = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if frozen != audit['frozen_base_parameters'] or shared != audit['shared_adapter_parameters']:
            raise RuntimeError('E parameter count differs from executed model')
        reference_steps = sum(len(c) for c in exp.reference.chunks)
        reference_chunks = len(exp.reference.chunks)
        input_dim, output_dim = model.correction.right.shape[0], model.correction.left.shape[1]
        query_flops = encoder_mac_flops(model.base.encoder, 100) + 2 * 16 * 2
        mix_flops = 2 * model.matrix_count * output_dim * model.rank
        if arm['location'] in ('E4', 'E5'):
            mix_flops += 2 * output_dim * model.rank * input_dim
        else:
            query_flops += 2 * 100 * model.rank * (input_dim + output_dim)
        mix_flops += 2 * output_dim * (model.bias_count + model.diagonal_count)
        head_flops = 2 * sum(m.in_features * m.out_features for m in model.head if isinstance(m, torch.nn.Linear))
        for seconds in (30, 60):
            chunks = int(np.ceil(seconds / 4))
            target_steps = seconds * 250 - 7 * chunks
            total_steps = reference_steps + target_steps
            latent_steps = total_steps - 99 * (reference_chunks + chunks)
            context_flops = tcn_mac_flops(model.qx, total_steps) + encoder_mac_flops(model.base.encoder, total_steps)
            context_flops += tcn_mac_flops(model.qz, latent_steps) + head_flops
            if arm['location'] == 'E6':
                context_flops += encoder_mac_flops(model.base.encoder, target_steps)
            for style in ('first', 'random'):
                latencies = []
                for item in (exp.output / 'evaluations_current' / arm['id'] / f'seed{seed}').glob(f'*_{seconds}_{style}_*.json'):
                    saved = read_json(item)
                    if saved['model_checkpoint_sha256'] != expected:
                        raise RuntimeError('E context latency checkpoint changed')
                    latencies.append(saved['inference']['context_inference_seconds'])
                if not latencies:
                    raise RuntimeError('Missing measured E context inference latency')
                rows.append(dict(fold_id=fold, seed=seed, method=arm['id'], location=arm['location'], rank=arm['rank'],
                    context_seconds=seconds, context_style=style, frozen_backbone_parameters=frozen,
                    shared_adapter_parameters=shared, target_output_coefficients=arm['dof'],
                    current_active_coefficients=arm['dof'], future_active_coefficients=arm['dof'],
                    effective_learned_modulation_dimension_upper_bound=arm['dof'] - 1,
                    independent_E_directions=audit['independent_E_direction_count'], E_coefficient_count=model.count,
                    empirical_neural_moment_values=192, empirical_latent_center_values=16 if arm['location'] == 'E6' else 0,
                    context_inference_seconds_mean=float(np.mean(latencies)),
                    context_inference_seconds_median=float(np.median(latencies)), context_latency_measurements=len(latencies),
                    context_multiply_add_flops=context_flops, current_query_multiply_add_flops=query_flops,
                    basis_mix_flops_per_query_batch=mix_flops, evaluation_batch_size=exp.spec['evaluation_batch_size'],
                    query_with_amortized_basis_mix_flops=query_flops + mix_flops / exp.spec['evaluation_batch_size'],
                    flop_exclusions='nonlinearities, elementwise gates/diagonal/additions, normalization/moments, bias additions, data transfer',
                    query_cost_note='h0, 100-step encoder, frozen D0; basis contraction is executed once per query batch',
                    offline_adapter_training_seconds=record['offline_training_seconds'], offline_F_oracle_basis_seconds=0.,
                    offline_cost_note='cost repeats across context/style rows; do not sum duplicates',
                    checkpoint_sha256=expected))
    path = root / 'E_ADAPTER_PARAMETER_ACCOUNTING.csv'
    write_csv(path, rows)
    return path
