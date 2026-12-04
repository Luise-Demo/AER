"""Parameter accounting and analytical multiply-add costs for the Part A models."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.body.data.reaching_phasec import digest, read_json, write_csv
from src.body.models.reaching_context_adaptation import ContextGRU
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment
from src.body.trainers.run_reaching_phasec1_part_a import model_plan


def encoder_mac_flops(encoder: torch.nn.Module, steps: int, *, output_steps: int | None = None) -> int:
    """Multiply+add = 2 FLOPs; excludes nonlinearities, bias additions and transfers."""
    projection=encoder.projection[0]
    gru=encoder.gru
    if gru.num_layers!=1 or gru.bidirectional:
        raise ValueError('Analytical accounting currently supports the audited one-layer GRU')
    value=2*steps*projection.in_features*projection.out_features
    value+=2*steps*3*gru.hidden_size*(gru.input_size+gru.hidden_size)
    value+=2*(steps if output_steps is None else output_steps)*encoder.output_projection.in_features*encoder.output_projection.out_features
    return int(value)


def tcn_mac_flops(encoder: torch.nn.Module, steps: int) -> int:
    width=encoder.projection.out_features
    return int(2*steps*(encoder.projection.in_features*width+width*5+width*width))


def accounting(config: dict) -> Path:
    root=Path(config['outputs']['phaseC1_root']).resolve()
    rows=[]
    for fold in ('fold1','fold2','fold3'):
        exp=DevelopmentExperiment(config,fold,torch.device('cpu'))
        reference_steps=sum(len(c) for c in exp.reference.chunks)
        reference_chunks=len(exp.reference.chunks)
        for seed in exp.spec['seeds']:
            for arm in model_plan():
                directory=exp.output/'models'/arm['id']/f'seed{seed}'
                record=read_json(directory/'completed.json')
                if digest(directory/'best_checkpoint.pt')!=record['checkpoint_sha256']:
                    raise RuntimeError('Accounting requires unchanged completed checkpoints')
                model=exp.model(arm,seed)
                frozen=sum(p.numel() for p in model.base.parameters())
                shared=sum(p.numel() for p in model.parameters() if p.requires_grad)
                if frozen!=record['frozen_backbone_parameters'] or shared!=record['shared_adapter_parameters']:
                    raise RuntimeError('Completed parameter count differs from reconstructed architecture')
                is_gru=isinstance(model,ContextGRU)
                head_flops=2*sum(m.in_features*m.out_features for m in model.head if isinstance(m,torch.nn.Linear))
                query_flops=encoder_mac_flops(model.base.encoder,100,output_steps=1 if is_gru else 100)
                if is_gru:
                    query_flops+=4*100*model.base.encoder.projection[0].out_features*model.rank
                    query_flops+=2*model.base.decoder.in_features*model.base.decoder.out_features
                else:
                    query_flops+=4*100*16*model.rank+2*16*2
                for seconds in [30,60]:
                    chunks=int(np.ceil(seconds/4))
                    steps=reference_steps+seconds*250-7*chunks
                    context_flops=tcn_mac_flops(model.qx,steps)+head_flops
                    if is_gru:
                        context_flops+=tcn_mac_flops(model.qx_second,steps)
                    else:
                        latent_steps=steps-99*(reference_chunks+chunks)
                        context_flops+=encoder_mac_flops(model.base.encoder,steps)+tcn_mac_flops(model.qz,latent_steps)
                    for style in ['first','random']:
                        records=[]
                        eval_dir=exp.output/'evaluations'/arm['id']/f'seed{seed}'
                        for path in eval_dir.glob(f'*_{seconds}_{style}_*.json'):
                            saved=read_json(path)
                            if saved['model_checkpoint_sha256']!=record['checkpoint_sha256']:
                                raise RuntimeError('Latency record belongs to a different model')
                            records.append(saved['inference']['context_inference_seconds'])
                        if not records:
                            raise RuntimeError(f'Missing measured inference latency: {eval_dir}')
                        rows.append(dict(fold_id=fold,seed=seed,method=arm['id'],context_seconds=seconds,
                            context_style=style,frozen_backbone_parameters=frozen,shared_adapter_parameters=shared,
                            target_output_coefficients=record['target_output_coefficients'],
                            current_active_coefficients=record['current_active_coefficients'],
                            future_active_coefficients=record['future_active_coefficients'],
                            empirical_neural_moment_values=192,
                            context_inference_seconds_mean=float(np.mean(records)),
                            context_inference_seconds_median=float(np.median(records)),
                            context_latency_measurements=len(records),context_multiply_add_flops=context_flops,
                            current_query_multiply_add_flops=query_flops,
                            query_cost_note='GRU forward computes its existing full readout; M6 cost here is h0 without rollout',
                            flop_exclusions='nonlinear functions, bias/add/normalization statistics, data transfer; analytic estimate',
                            offline_adapter_training_seconds=record['offline_training_seconds'],
                            offline_F_oracle_basis_seconds=0.,
                            offline_small_source_training_seconds=read_json(root/'small_source'/arm['base']/f'seed{seed}'/'completed.json')[
                                'offline_source_training_seconds'] if arm.get('small_backbone') else 0.,
                            offline_cost_note='Training/source costs repeat across context conditions; do not sum duplicate rows',
                            checkpoint_sha256=record['checkpoint_sha256']))
                del model
    path=root/'part_a_parameter_accounting.csv'
    write_csv(path,rows)
    return path
