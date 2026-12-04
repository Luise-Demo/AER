"""Config-driven entry point; formal stages require CUDA and verified provenance."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import (
    SessionData, SessionAccess, resolve_secondary, read_json, write_json, write_csv,
    digest, context_intervals, make_context, query_origins, stable_seed,
)
from src.body.trainers.reaching_phasec import Experiment, restore, restore_rng
from src.body.models.reaching_context_adaptation import ContextF, FunctionBasis, trainable_count


def prepare(config: dict) -> None:
    root = Path(config['outputs']['phaseC_root']).resolve()
    audit = read_json(root / 'provenance_audit.json')
    if digest(root / 'phaseC_session_split.csv') != audit['split_sha256']:
        raise ValueError('Chronological split changed after provenance audit')
    if digest(Path('src/body/data/odoherty_reaching.py')) != audit['preprocessing_code_sha256']:
        raise ValueError('Original preprocessing changed')
    primary = list(csv.DictReader((root / 'phaseC_session_split.csv').open()))
    secondary = root / 'phaseC_session_split_time_stratified.csv'
    if not secondary.exists():
        write_csv(secondary, resolve_secondary(primary))
    reference_path = root / 'phaseC_reference_context.npz'
    if not reference_path.exists():
        data = SessionData(config, audit['source_session'], audit)
        intervals = context_intervals(len(data.aligned['train'].spikes), 32,
                                      config['phaseC']['reference_seed'], 'random')
        context = make_context(data.raw['train'].spikes, intervals, 32)
        np.savez_compressed(reference_path, intervals=intervals,
                            **{f'chunk_{i:02d}': c.numpy() for i, c in enumerate(context.chunks)})
    contract = dict(config=config, provenance_sha256=digest(root / 'provenance_audit.json'),
                    primary_split_sha256=digest(root / 'phaseC_session_split.csv'),
                    secondary_split_sha256=digest(secondary), reference_sha256=digest(reference_path))
    path = root / 'resolved_protocol.json'
    if path.exists() and read_json(path) != contract:
        raise ValueError('Resolved Phase C protocol changed; use a new version/output root')
    write_json(path, contract)
    print('Phase C prepare complete; fixed source reference bank 8 x 4 seconds', flush=True)


def smoke(config: dict, device: torch.device = torch.device('cpu')) -> None:
    exp = Experiment(config, 'chronological', device)
    sid = exp.access.sessions('meta_train')[0]
    data = exp.data(sid, 'training')
    context, origins = exp.episode(data, 5, 13, 'random', 'train', 4,
                                   exp.root / 'smoke/episode.npz', 4)
    model = exp.oe(0, 4)
    model.base.encoder.gru.train(True)
    p = model.infer(exp.reference, context)
    x, y = data.query('train', origins, device)
    z = model.encode(x, p)
    pred = model.base.velocity_decoder(z[:, 99])
    loss = (pred - y[:, 0]).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(v.grad is None for v in model.base.parameters())
    cf = ContextF(FunctionBasis(torch.zeros(17, 16), torch.randn(4, 17, 16) * .00001)).to(device)
    gate, a, features = exp.infer_f(model, cf, context)
    assert torch.isfinite(features['target_diagnostics']).all()
    rng_path = exp.root / ('smoke/gpu_rng_state.pt' if device.type == 'cuda' else 'smoke/cpu_rng_state.pt')
    torch.save(dict(torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []), rng_path)
    expected = torch.randn(32, device=device)
    restore_rng(load_checkpoint(rng_path, map_location=device, weights_only=False), device)
    torch.testing.assert_close(torch.randn(32, device=device), expected, rtol=0, atol=0)
    write_json(exp.root / ('smoke/gpu_verified.json' if device.type == 'cuda' else 'smoke/verified.json'), dict(status='passed', formal_experiment=False,
               device=str(device), session_id=sid, samples=4, latent_shape=list(z.shape),
               loss=float(loss.detach()), context_seconds=5, meta_test_access=False,
               source_checkpoint_frozen=True, rng_checkpoint_roundtrip=True, alpha_F=float(gate.detach())))
    print(f'Real-data {device} smoke passed (4 query origins, no training experiment)', flush=True)


def c1(exp: Experiment) -> dict:
    selected_path = exp.output / 'C1_selection.json'
    if selected_path.exists():
        return read_json(selected_path)
    results = []
    for rank in exp.spec['ranks_E']:
        model = exp.oe(0, rank)
        path = exp.fit_context(model, f'C1_OE_rank{rank}', 0)
        record = read_json(path.parent / 'completed.json')
        results.append(dict(rank=rank, validation_r2=record['best_validation_r2'], checkpoint=str(path)))
    best = max(r['validation_r2'] for r in results)
    preferred = next(r for r in results if r['rank'] == 4)
    winner = preferred if best - preferred['validation_r2'] <= exp.spec['selection_tolerance_r2'] else max(results, key=lambda r: r['validation_r2'])
    rank = winner['rank']
    for seed in exp.spec['seeds']:
        exp.fit_context(exp.oe(seed, rank), f'C1_OE_rank{rank}', seed)
    # Retrain O/E-only controls; removing a component at test time alone is insufficient.
    for label, use_o, use_e, gates in [('O', True, False, True), ('E', False, True, True),
                                      ('OE_no_gates', True, True, False)]:
        exp.fit_context(exp.oe(0, rank, use_o, use_e, gates), f'C1_{label}', 0)
    selected = dict(selected_rank=rank, candidates=results, decision_split='meta_val',
                    selection_tolerance_r2=exp.spec['selection_tolerance_r2'], meta_test_used=False)
    write_json(selected_path, selected)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC_context_adaptation.yaml')
    parser.add_argument('--stage', required=True, choices=('prepare', 'smoke', 'gpu-smoke', 'c0', 'c1', 'develop', 'final', 'report'))
    parser.add_argument('--protocol', choices=('chronological', 'time_stratified', 'all'), default='chronological')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    torch.set_num_threads(2 if args.stage in ('prepare', 'smoke') else 4)
    if args.stage == 'prepare':
        prepare(config)
        return
    if args.stage == 'smoke':
        smoke(config)
        return
    device = torch.device(args.device)
    if args.stage != 'report' and (device.type != 'cuda' or not torch.cuda.is_available()):
        raise RuntimeError('Formal Phase C experiments require an available CUDA GPU')
    if args.stage == 'gpu-smoke':
        smoke(config, device)
        return
    prepare(config)
    protocols = config['phaseC']['protocols'] if args.protocol == 'all' else [args.protocol]
    for protocol in protocols:
        if protocol == 'time_stratified' and not (Path(config['outputs']['phaseC_root']) /
                'chronological/FINAL_EVALUATION_COMPLETED.json').exists():
            raise RuntimeError('Complete and seal chronological final evaluation before secondary training')
        exp = Experiment(config, protocol, device)
        if args.stage in ('c0', 'develop'):
            for seed in exp.spec['seeds']:
                exp.c0(seed, ['source', 'meta_train', 'meta_val'])
        if args.stage in ('c1', 'develop'):
            if not all((exp.output / f'C0/seed{s}/{sid}.json').exists()
                       for s in exp.spec['seeds'] for sid in exp.access.sessions('meta_train')):
                raise RuntimeError('C0 reproduction must pass before C1')
            c1(exp)
            if args.stage == 'develop':
                from src.body.trainers.reaching_phasec_basis import c1_gate
                from src.body.trainers.reaching_phasec_contextf import c3
                from src.body.evaluation.reaching_phasec_diagnostics import canonical_bundle
                selected = read_json(exp.output / 'C1_selection.json')
                c1_gate(exp, selected['selected_rank'])
                canonical_bundle(exp, selected['selected_rank'])
                c3(exp, selected['selected_rank'])
        if args.stage == 'final':
            from src.body.evaluation.evaluate_reaching_phasec import final_evaluation
            from src.body.evaluation.reaching_phasec_oracles import supervised_references
            from src.body.evaluation.analyze_reaching_phasec import report, leakage_audit
            from src.body.evaluation.reaching_phasec_diagnostics import representation_diagnostics, context_costs, perturbation_diagnostics
            final_evaluation(exp)
            supervised_references(exp)
            representation_diagnostics(exp)
            perturbation_diagnostics(exp)
            context_costs(exp.output, exp.spec)
            leakage_audit(exp.output)
            report(exp.output, config)
            write_json(exp.output / 'FINAL_EVALUATION_COMPLETED.json',
                        dict(status='completed', model_lock_sha256=digest(exp.output / 'FINAL_MODEL_LOCK.json'),
                             report_sha256=digest(exp.output / 'INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md')))
        if args.stage == 'report':
            from src.body.evaluation.analyze_reaching_phasec import report, leakage_audit
            leakage_audit(exp.output)
            report(exp.output, config)


if __name__ == '__main__':
    main()
