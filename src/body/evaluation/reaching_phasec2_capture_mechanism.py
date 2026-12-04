"""Recover operators from saved prediction codes, using the same guarded context."""
from __future__ import annotations

from src.body.utils import artifact_json as json
from pathlib import Path
import numpy as np
import torch

from src.body.data.reaching_phasec import digest, read_json, write_json, stable_seed
from src.body.models.reaching_context_adaptation import moments
from src.body.models.reaching_phasec2_aer import AERParameters
from src.body.evaluation.reaching_phasec2_mechanism import channel_summary
from src.body.trainers.reaching_phasec1 import timestamp


@torch.no_grad()
def capture_mechanism(exp, model, arm: dict, seed: int, rows: list[dict]) -> tuple[list, list, dict]:
    if arm['location'] == 'FullHyper':
        return [], [], {}
    channel_rows, coefficient_rows, artifacts = [], [], {}
    directory = exp.output / 'mechanism_diagnostics' / arm['id'] / f'seed{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    code_path = Path(__file__).resolve()
    for row in rows:
        sid, seconds, style, repeat = (row[k] for k in ('session_id', 'context_seconds', 'context_style', 'repeat'))
        label = f'{sid}_{seconds}_{style}_{repeat}'
        original = exp.output / 'evaluations_current' / arm['id'] / f'seed{seed}' / f'{label}.json'
        source = read_json(original)
        marker, arrays_path = directory / f'{label}.json', directory / f'{label}.npz'
        dependency = dict(prediction_marker_sha256=digest(original), driver_sha256=digest(code_path),
            numerical_helper_sha256=digest(Path('src/body/evaluation/reaching_phasec2_mechanism.py')))
        if marker.exists():
            saved = read_json(marker)
            assert saved['dependencies'] == dependency and saved['arrays_sha256'] == digest(arrays_path)
        else:
            data = exp.data(sid, 'development_diagnostic')
            context, _ = exp.episode(data, seconds,
                stable_seed('phaseC1_evaluation', exp.fold, sid, seconds, style, repeat),
                style, 'test', exp.spec['evaluation_sample_step'],
                original.parent / 'indices' / f'{label}.npz')
            mean, std = moments(context)
            inference = source['inference']
            code = torch.tensor(inference['coefficients'], device=exp.device, dtype=mean.dtype)
            op = model.operators(code)
            p = AERParameters(mean, std, code.new_tensor(inference['alpha_o']), code.new_ones(()),
                              code, code.new_zeros(0), code.new_zeros(0), op)
            matrix, bias = model.effective_channel(p)
            arrays = {name: value.detach().cpu().numpy() for name, value in op.items()}
            arrays.update(effective_O_composed_matrix=matrix.cpu().numpy(),
                          effective_O_composed_bias=bias.cpu().numpy(), coefficients=code.cpu().numpy(),
                          O_gate=np.asarray(inference['alpha_o']), context_intervals=context.intervals)
            identity = {k: row[k] for k in ('fold_id', 'session_id', 'seed', 'method',
                         'context_seconds', 'context_style', 'repeat', 'location', 'rank', 'dof')}
            identity.update(source_family=arm['base'], evaluation_scope='development_diagnostic')
            channel = dict(**identity, **channel_summary(arrays['M'], arrays['bias'],
                arrays['effective_O_composed_matrix'], arrays['effective_O_composed_bias']))
            groups = model.coefficient_groups(p)
            groups['O_gate'] = p.alpha_o.reshape(1)
            coefficients = [dict(**identity, coefficient_group=name,
                coefficients=json.dumps(value.cpu().tolist())) for name, value in groups.items()]
            with arrays_path.open('xb') as handle:
                np.savez_compressed(handle, **arrays)
            saved = dict(at=timestamp(), dependencies=dependency, arrays_sha256=digest(arrays_path),
                         channel_row=channel, coefficient_rows=coefficients,
                         recomputed_from_saved_prediction_codes=True, new_neural_forward=False)
            write_json(marker, saved)
        channel_rows.append(saved['channel_row'])
        coefficient_rows.extend(saved['coefficient_rows'])
        artifacts[str(marker)] = digest(marker)
    return channel_rows, coefficient_rows, artifacts
