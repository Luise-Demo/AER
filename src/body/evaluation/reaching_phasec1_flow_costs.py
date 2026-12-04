"""Actual shared/frozen parameter counts and explicitly bounded analytical costs."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import read_json, write_csv, digest
from src.body.models.reaching_phasec1_flow import ContextFlowAdapter, track_horizons
from src.body.models.reaching_phasec1_gru import RestrictedContextGRU
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment
from src.body.trainers.reaching_phasec_basis import load_basis
from src.body.trainers.reaching_phasec import restore
from src.body.evaluation.reaching_phasec1_costs import encoder_mac_flops, tcn_mac_flops


def linear_flops(module: torch.nn.Module) -> int:
    return 2*sum(m.in_features*m.out_features for m in module.modules() if isinstance(m, torch.nn.Linear))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_part_c.yaml')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    root = Path(config['outputs']['phaseC1_root']).resolve()
    E_counts = pd.read_csv(root / 'E_ADAPTER_PARAMETER_ACCOUNTING.csv')
    E_arm = read_json(root / 'E_ADAPTER_V2_SELECTION.json')['selected_arm']
    rows = []
    for fold in ('fold1', 'fold2', 'fold3'):
        exp = EncoderExperiment(config, fold, torch.device('cpu'))
        reference_lengths = [len(c) for c in exp.reference.chunks]
        for seed in (0, 1, 2):
            E = exp.model(E_arm, seed)
            source_count = sum(p.numel() for p in E.base.parameters())
            E_shared = sum(p.numel() for p in E.parameters() if p.requires_grad)
            F_step_flops = linear_flops(E.base.dynamics)
            for track in ('main', 'cross'):
                directory = root / fold / 'partC' / track / f'seed{seed}'
                k = read_json(root / f'F_BASIS_{track.upper()}_SELECTION.json')['selected_K']
                basis = load_basis(directory, k, torch.device('cpu'))
                with np.load(directory / 'function_bank.npz', allow_pickle=False) as bank_file:
                    states = bank_file['states'].astype(np.float64)
                design = np.column_stack((states, np.ones(len(states))))
                directions = np.einsum('ni,kij->knj', design, basis.basis.numpy()).reshape(k, -1)
                mean_function = (design @ basis.mean.numpy()).reshape(1, -1)
                function_rank = int(np.linalg.matrix_rank(directions))
                augmented_rank = int(np.linalg.matrix_rank(np.concatenate([mean_function, directions])))
                oracle_seconds = sum(read_json(p)['offline_seconds'] for p in directory.glob('oracles/*/completed.json'))
                construction = read_json(directory / 'BASIS_CONSTRUCTION_COMPLETED.json')
                latencies = [read_json(p) for p in (directory / 'evaluations').glob('*.json')]
                for kind in ('context', 'shared', 'gate'):
                    model = ContextFlowAdapter(basis, track, kind,
                        config['phaseC1_partC']['context_width'], config['phaseC1_partC']['context_head_width'])
                    path = directory / 'models' / kind / 'best_checkpoint.pt'
                    record = read_json(path.parent / 'completed.json')
                    if record['checkpoint_sha256'] != digest(path):
                        raise RuntimeError('Flow cost checkpoint changed')
                    restore(path, model, torch.device('cpu'))
                    learned = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    callable_count = sum(v.numel() for v in model.basis.buffers())
                    if learned != record['learned_F_parameters'] or callable_count != record['callable_basis_parameters']:
                        raise RuntimeError('Flow cost reconstruction differs from executed parameter count')
                    for seconds in (30, 60):
                        chunk_count = int(np.ceil(seconds/4))
                        target_lengths = [1000-7]*(chunk_count-1)+[seconds*250-(chunk_count-1)*1000-7]
                        total_raw = sum(target_lengths+reference_lengths)
                        latent_lengths = [max(0, n-99) for n in target_lengths+reference_lengths]
                        # E encoding of adapted contexts is additional to E inference itself.
                        E_context_extra = encoder_mac_flops(E.base.encoder, total_raw)
                        E_context_extra += 2*total_raw*E.rank*(96+96)
                        E_context_extra += 2*E.matrix_count*96*E.rank*len(target_lengths+reference_lengths)
                        diagnostic_flow = 0
                        for h in track_horizons(track):
                            n = sum(max(0, (length-h+15)//16) for length in latent_lengths)
                            diagnostic_flow += n*h*F_step_flops + 4*n*16*2
                        F_context = 0 if kind == 'shared' else tcn_mac_flops(model.qz, sum(latent_lengths))+linear_flops(model.head)
                        E_record = E_counts[(E_counts.fold_id == fold) & (E_counts.seed == seed) &
                            (E_counts.method == E_arm['id']) & (E_counts.context_seconds == seconds) &
                            (E_counts.context_style == 'first')].iloc[0]
                        local = [v for v in latencies if v['rows'][0]['context_seconds'] == seconds
                                 and v['rows'][0]['context_style'] == 'first']
                        context_latency = [v['E_context_and_F_diagnostic_seconds']+
                                           v['inference'][kind]['F_head_and_latent_context_seconds'] for v in local]
                        for h in (0, 128, 256, 384):
                            steps = h//4
                            # The executed callable contracts K affine weights on every step/batch.
                            basis_contract = 2*k*17*16*steps
                            query = E_record['current_query_multiply_add_flops']+steps*(F_step_flops+2*16*16)
                            rows.append(dict(fold_id=fold, seed=seed, track=track, method=f'E_v2_{kind}',
                                K=k, context_seconds=seconds, horizon_ms=h, frozen_backbone_parameters=source_count,
                                shared_E_adapter_parameters=E_shared, shared_F_adapter_parameters=learned,
                                frozen_learned_callable_basis_entries=callable_count,
                                total_shared_adaptation_parameters=E_shared+learned+callable_count,
                                target_specific_coefficients=E_arm['dof']+(0 if kind == 'shared' else k+int(kind == 'gate')),
                                current_active_coefficients=E_arm['dof'],
                                future_active_coefficients=E_arm['dof']+(0 if kind == 'shared' else k+int(kind == 'gate')),
                                callable_direction_rank_on_training_bank=function_rank,
                                mean_plus_basis_rank_on_training_bank=augmented_rank,
                                nominal_outputs_are_not_all_context_conditioned_values=True,
                                empirical_neural_moment_values=192,
                                context_inference_seconds_mean=float(np.mean(context_latency)),
                                context_inference_multiply_add_flops=E_record['context_multiply_add_flops']+E_context_extra+diagnostic_flow+F_context,
                                query_multiply_add_flops=query,
                                basis_contraction_flops_per_query_batch=basis_contract,
                                query_flops_with_basis_contraction_amortized=query+basis_contract/config['phaseC1']['evaluation_batch_size'],
                                offline_E_training_seconds=E_record['offline_adapter_training_seconds'],
                                offline_F_training_seconds=record['offline_seconds'],
                                offline_oracle_training_seconds=oracle_seconds,
                                basis_construction_last_attempt_wall_seconds=construction['construction_wall_seconds'],
                                offline_cost_note='construction wall includes oracle training; do not add it again; costs repeat across context/horizon/model rows',
                                flop_exclusions='nonlinearities, elementwise operations, normalization/moments, transfers, bias additions; excludes one-time basis SVD from online FLOPs',
                                context_cost_note='F reference latents/diagnostics cached in measured latency; FLOPs show unamortized reference+target features; Shared-F code still computes unused diagnostics',
                                checkpoint_sha256=digest(path)))
                for budget in ('11', 'matched'):
                    name = f'gru_{track}_finite_{budget}'
                    path = directory / 'gru_controls/models' / name / f'seed{seed}/best_checkpoint.pt'
                    saved = load_checkpoint(path, map_location='cpu', weights_only=False)
                    record = read_json(path.parent / 'completed.json')
                    dof = saved['contract']['arm']['dof']
                    hidden = saved['model_state']['head.0.weight'].shape[0]
                    model = RestrictedContextGRU(exp.base(seed, 'gru_future'), exp.audit['normalization'], dof, 'full', 32, hidden)
                    restore(path, model, torch.device('cpu'))
                    logs = [read_json(p) for p in (directory / 'gru_controls/evaluations' / name / f'seed{seed}').glob('*.json')]
                    for seconds in (30, 60):
                        total = sum(reference_lengths)+seconds*250-7*int(np.ceil(seconds/4))
                        context_flops = tcn_mac_flops(model.qx, total)+tcn_mac_flops(model.qx_second, total)+linear_flops(model.head)
                        query_flops = encoder_mac_flops(model.base.encoder, 100, output_steps=1)+4*100*64*model.rank+linear_flops(model.base.decoder)
                        local = [v['inference']['context_inference_seconds'] for v in logs
                                 if v['rows'][0]['context_seconds'] == seconds and v['rows'][0]['context_style'] == 'first']
                        rows.append(dict(fold_id=fold, seed=seed, track=track, method=name,
                            context_seconds=seconds, horizon_ms='all_97_heads',
                            frozen_backbone_parameters=sum(p.numel() for p in model.base.parameters()),
                            total_shared_adaptation_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                            target_specific_coefficients=dof, current_active_coefficients=dof, future_active_coefficients=dof,
                            context_inference_seconds_mean=float(np.mean(local)),
                            context_inference_multiply_add_flops=context_flops, query_multiply_add_flops=query_flops,
                            offline_F_training_seconds=record['offline_seconds'], offline_oracle_training_seconds=0.,
                            checkpoint_sha256=digest(path), cost_scope='one forward computes all 97 fixed source heads'))
    write_csv(root / 'PHASEC1_F_PARAMETER_AND_COMPUTE_ACCOUNTING.csv', rows)
    print('Part C actual parameter counts and analytical compute accounting saved', flush=True)


if __name__ == '__main__':
    main()
