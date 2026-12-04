"""Reproduce only the independent current readout shapes; never refit a model."""
from pathlib import Path
import numpy as np
import torch
from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, stable_seed
from src.body.trainers.reaching_phasec import restore
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec2_aer import AERExperiment


@torch.no_grad()
def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError('Use an allocated GPU for this numerical diagnosis')
    config, _ = load_config('configs/reaching/phaseC2_part_c.yaml')
    root = Path(config['outputs']['phaseC2_root']).resolve()
    exp = AERExperiment(config, 'fold1', torch.device('cuda'))
    arm = read_json(root/'AER_SELECTION.json')['selected_arms']['m6']
    checkpoint = exp.output/'models'/arm['id']/'seed0/best_checkpoint.pt'
    model = exp.model(arm, 0)
    restore(checkpoint, model, exp.device)
    model.eval()
    sid, seconds = 'indy_20160927_04', 60
    label = f'{sid}_{seconds}_first_0'
    directory = root/'precision_diagnosis'
    data = exp.data(sid, 'development_diagnostic')
    context, origins = exp.episode(data, seconds,
        stable_seed('phaseC1_evaluation', 'fold1', sid, seconds, 'first', 0), 'first',
        'test', exp.spec['evaluation_sample_step'], directory/'indices.npz')
    p = model.infer(exp.reference, context)
    raw = data.query('test', origins[:384], exp.device)[0]
    z = model.encode(raw[:, :100], p)[:, -1]
    outputs = {'legacy_3d_strided': model.base.velocity_decoder(z[:, None])[:, 0],
        'new_2d_strided': model.base.velocity_decoder(z),
        'new_2d_contiguous': model.base.velocity_decoder(z.contiguous())}
    current = exp.output/'evaluations_current'/arm['id']/'seed0'/f'{label}.npz'
    future = root/'fold1/partC/m6_future/main/seed0/evaluations'/f'{label}.npz'
    with np.load(current) as a, np.load(future) as b:
        outputs['saved_Part_B'] = torch.as_tensor(a['predictions'][:384, 0], device=exp.device)
        outputs['saved_Part_C'] = torch.as_tensor(b['prediction_source'][:384, 0], device=exp.device)
    pairs = {f'{a} versus {b}':float((x-y).abs().max()) for a,x in outputs.items() for b,y in outputs.items() if a<b}
    result = dict(status='completed', at=timestamp(), device=torch.cuda.get_device_name(),
        source_checkpoint_sha256=digest(checkpoint), training_steps=0, samples=len(z),
        latent_shape=list(z.shape), latent_stride=list(z.stride()), pairwise_max_absolute_difference=pairs,
        float32_unit_roundoff=float(np.finfo(np.float32).eps/2),
        artifacts={str(path):digest(path) for path in (Path(__file__).resolve(), checkpoint, current, future)})
    write_json(root/'H0_PRECISION_DIAGNOSIS.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
