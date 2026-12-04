"""Post-lock representation, perturbation, and context-cost diagnostics."""
from __future__ import annotations
from pathlib import Path

import numpy as np
import torch

from src.body.data.reaching_phasec import read_json, write_json, write_csv, stable_seed, query_origins
from src.body.models.reaching_context_adaptation import freeze, predict_flow
from src.body.trainers.reaching_phasec import Experiment, physical_metrics
from src.body.trainers.reaching_phasec_contextf import load_oe
from src.body.evaluation.reaching_drift_metrics import behavior_conditioned_latent_drift


@torch.no_grad()
def extract_latents(exp, data, split, model, context, step=1):
    origins = query_origins(len(data.aligned[split].spikes), step=step)
    p = model.infer(exp.reference, context)
    values = []
    for start in range(0, len(origins), exp.spec['evaluation_batch_size']):
        x, _ = data.query(split, origins[start:start + exp.spec['evaluation_batch_size']], exp.device)
        values.append(model.encode(x[:, :100], p)[:, -1].cpu().numpy())
    return np.concatenate(values), data.aligned[split].velocity_mm_s[origins]


def representation_diagnostics(exp: Experiment) -> None:
    destination = exp.output / 'conditioned_representation_recovery.csv'
    if destination.exists():
        return
    if not (exp.output / 'MAIN_PREDICTIONS_COMPLETED.json').exists():
        raise RuntimeError('Post-lock behavior-conditioned analysis requires completed main predictions')
    rank = read_json(exp.output / 'C3_selection.json')['selected_rank_E']
    rows = []
    for seed in exp.spec['seeds']:
        source = exp.data(exp.audit['source_session'], 'reference')
        frozen = freeze(exp.oe(seed, rank, False, False))
        source_z, source_v = extract_latents(exp, source, 'test', frozen, exp.reference)
        train_z, train_v = extract_latents(exp, source, 'train', frozen, exp.reference, step=4)
        source_scale = np.maximum(train_z.std(0), 1e-8)
        # Quantiles are from the entire source-train aligned behavior, as in Phase B.
        speed = np.linalg.norm(source.aligned['train'].velocity_mm_s, axis=1)
        speed_edges = np.quantile(speed, [1 / 3, 2 / 3])
        np.savez_compressed(exp.output / f'diagnostics_source_scale_seed{seed}.npz',
                             latent_std=source_scale, speed_edges=speed_edges)
        for sid in exp.access.sessions('meta_test'):
            data = exp.data(sid, 'final_evaluation', final=True)
            models = [('Frozen M6', frozen), ('Target-stat', freeze(exp.oe(seed, rank, True, False, False))),
                       ('Context-OE', freeze(load_oe(exp, rank, seed)))]
            for seconds in exp.spec['primary_context_seconds']:
                context = data.context(seconds, stable_seed('final_context', sid, seconds, 'first', 0), 'first').to(exp.device)
                for name, model in models:
                    z, v = extract_latents(exp, data, 'test', model, context)
                    metric = behavior_conditioned_latent_drift(source_z, source_v, z, v,
                                direction_bins=8, speed_edges=speed_edges, source_scale=source_scale,
                                minimum_samples=100, minimum_valid_bins=12)
                    rows.append(dict(session_id=sid, seed=seed, method=name, context_seconds=seconds,
                                     context_style='first', analysis_only=True, **metric))
            print(f'Conditioned representation diagnostic {sid} seed={seed}', flush=True)
    write_csv(destination, rows)


def context_costs(root: Path, spec: dict) -> None:
    records = read_json(root / 'context_F_coefficients.json')
    selection = read_json(root / 'C3_selection.json')
    rows = []
    for r in records:
        if r['method'] not in ('Context-OE+F', 'Context-OE', 'Context-GRU-current',
                                'Context-GRU-future-MH-dense-[0:4:384ms]'):
            continue
        seconds = r['context_seconds']
        tokens = seconds * 250 - 7 * int(np.ceil(seconds / 4))
        reference_tokens = 8000 - 7 * 8
        width = spec['context_width']
        # Dense MACs x2; recurrent gate pointwise operations are omitted and disclosed.
        gru_per_token = 2 * (96 * 64 + 3 * 64 * 64 + 3 * 64 * 64 + 64 * 16)
        tcn_x = 2 * (96 * width + 5 * width + width * width)
        tcn_z = 2 * (16 * width + 5 * width + width * width)
        if r['method'].startswith('Context-GRU'):
            flops = (tokens + reference_tokens) * (2 * tcn_x)
        else:
            flops = (tokens + reference_tokens) * (gru_per_token + tcn_x + tcn_z)
            if r['method'] == 'Context-OE+F':
                # infer_f does an additional reference OE pass and calibrated E pass.
                flops += 2 * reference_tokens * (gru_per_token + tcn_x + tcn_z)
                flops += (tokens + reference_tokens) * (gru_per_token + tcn_z)
                origins = max(1, tokens + reference_tokens) / spec['diagnostic_stride']
                flops += origins * (16 + 32 + 64) * 2 * (16 * 32 + 32 * 16)
        rows.append(dict(session_id=r['session_id'], seed=r['seed'], method=r['method'],
                         context_seconds=seconds, context_style=r['context_style'], context_repeat=r['context_repeat'],
                         context_inference_seconds=r['context_inference_seconds'], estimated_context_flops=float(flops),
                         flop_scope='analytic dense arithmetic estimate; excludes pointwise/head/bias operations',
                         target_specific_learned_dof=selection['selected_rank_E'] +
                             (2 if r['method'] == 'Context-OE' else selection['selected_K'] + 3),
                         additional_context_neural_moment_values=192))
    write_csv(root / 'context_inference_cost.csv', rows)


@torch.no_grad()
def perturbation_diagnostics(exp: Experiment) -> None:
    destination = exp.output / 'stability_perturbation_diagnostics.csv'
    if destination.exists():
        return
    from src.body.evaluation.evaluate_reaching_phasec import make_arms
    selection = read_json(exp.output / 'C3_selection.json')
    arms = [a for a in make_arms(exp, selection, 0) if a['name'] in ('Context-OE+F', 'OEF no stability')]
    rows = []
    for sid in exp.access.sessions('meta_test'):
        data = exp.data(sid, 'final_evaluation', final=True)
        context, origins = exp.episode(data, 60, stable_seed('final_context', sid, 60, 'first', 0),
                'first', 'test', 1, exp.output / 'perturbation_indices' / f'{sid}.npz', 256)
        for arm in arms:
            oe, cf = arm['model'], arm['cf']
            p = oe.infer(exp.reference, context)
            gate, a, _ = exp.infer_f(oe, cf, context, p)
            x, y = data.query('test', origins, exp.device)
            z = oe.encode(x[:, :100], p)[:, -1]
            noise = np.random.default_rng(stable_seed('perturbation', sid)).normal(size=z.shape).astype(np.float32)
            epsilon = torch.as_tensor(noise, device=exp.device) * exp.spec['perturbation_sigma']
            flow = cf.flow(oe.base.dynamics, gate, a)
            clean = predict_flow(flow, z, [16, 32, 64])
            perturbed = predict_flow(flow, z + epsilon, [16, 32, 64])
            sensitive = (perturbed - clean).square().sum(-1) / epsilon.square().sum(-1)[:, None].clamp_min(1e-8)
            for i, h in enumerate((16, 32, 64)):
                truth = y[:, h].cpu().numpy()
                current = physical_metrics(truth, oe.base.velocity_decoder(clean[:, i]).cpu().numpy(), exp.audit)['mean_r2']
                noisy = physical_metrics(truth, oe.base.velocity_decoder(perturbed[:, i]).cpu().numpy(), exp.audit)['mean_r2']
                rows.append(dict(session_id=sid, seed=0, method=arm['name'], horizon_ms=h * 4,
                                 sensitivity=float(sensitive[:, i].mean()), clean_r2=current, perturbed_r2=noisy,
                                 r2_drop=current - noisy, perturbation_sigma=exp.spec['perturbation_sigma']))
    write_csv(destination, rows)


@torch.no_grad()
def canonical_bundle(exp: Experiment, rank: int) -> None:
    directory = exp.output / 'canonical_bundle'
    if (directory / 'validated.json').exists():
        return
    import subprocess
    import sys
    from src.body.data.reaching_phasec import digest
    oe = freeze(load_oe(exp, rank, 0))
    values, metadata = [], []
    for sid in [exp.audit['source_session']] + exp.access.sessions('meta_train')[:2]:
        purpose = 'reference' if sid == exp.audit['source_session'] else 'training'
        data = exp.data(sid, purpose)
        context = exp.reference if purpose == 'reference' else data.context(60, stable_seed('canonical', sid)).to(exp.device)
        p = oe.infer(exp.reference, context)
        chunks = oe.context_latents(context, p)
        for i, chunk in enumerate(chunks[:4]):
            if len(chunk) != 894:
                raise AssertionError('Canonical 4s context chunk must have 894 valid latent steps after margins')
            values.append(chunk.cpu().numpy())
            start = int(context.intervals[i, 0]) + 106
            metadata.append(dict(trial_id=f'{sid}_context_{i}', entity_id='indy', group_id=sid,
                                  condition='unlabeled_continuous_reaching', split='train',
                                  original_time_start=float(data.raw['train'].neural_times_s[start]),
                                  original_time_step=.004, latent_time_step=.004,
                                  layer='adapted_time_resolved_latent', seed=0,
                                  checkpoint=str(exp.output / f'C1_OE_rank{rank}/seed0/best_checkpoint.pt')))
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / 'latents.npz', Z=np.stack(values))
    write_csv(directory / 'trials.csv', metadata)
    command = [sys.executable, '/home/liudemao/work project/third_party/latent_validation/validate_latent_bundle.py',
               '--latents', str(directory / 'latents.npz'), '--metadata', str(directory / 'trials.csv'),
               '--min-groups', '2', '--min-trials-per-cell', '2', '--strict']
    result = subprocess.run(command, text=True, capture_output=True)
    (directory / 'validator.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError('Canonical latent bundle failed validation; see validator.log')
    write_json(directory / 'validated.json', dict(status='passed', shape=list(np.stack(values).shape),
                        latents_sha256=digest(directory / 'latents.npz'), metadata_sha256=digest(directory / 'trials.csv')))
