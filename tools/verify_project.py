"""Verify the extracted checkout while denying access to the original project."""
from __future__ import annotations
import ast
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OLD = '/home/liudemao/my_proj'
os.chdir(ROOT)
sys.path[:] = [str(ROOT)] + [p for p in sys.path if p and not p.startswith(OLD)]

def deny_original(event: str, args: tuple) -> None:
    if event not in ('open', 'os.chdir', 'os.listdir', 'os.scandir', 'os.remove', 'os.rename'):
        return
    for value in args[:2]:
        if isinstance(value, (str, bytes, os.PathLike)):
            path = os.fsdecode(value)
            if path == OLD or path.startswith(OLD + '/'):
                raise RuntimeError(f'Original project access blocked: {event} {path}')
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0])).absolute()
        mode, flags = args[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (flags & (os.O_WRONLY | os.O_RDWR))
        if writing and any(path.is_relative_to(ROOT/base) for base in ('outputs', 'data')):
            raise RuntimeError(f'Historical artifact write blocked: {path}')

sys.addaudithook(deny_original)

def smoke() -> dict:
    import numpy as np
    import torch
    from src.body.data.odoherty_reaching import load_config, load_session
    from src.body.utils.local_artifacts import load_checkpoint, relocate
    from src.body.models.reaching_phasec3 import initial_source
    torch.set_num_threads(4)
    counts = {}
    for base in ('src', 'tests'):
        paths = list((ROOT/base).rglob('*.py'))
        for path in paths:
            ast.parse(path.read_text(), filename=str(path))
        counts[base+'_python_files'] = len(paths)
    configs = list((ROOT/'configs/reaching').rglob('*.yaml'))
    for path in configs:
        load_config(path)
    counts['configs_loaded'] = len(configs)
    session = load_session('data/raw/odoherty_sabes_reaching/indy_20160411_02.mat', neural_region='M1')
    counts['raw_session_loaded'] = 'indy_20160411_02'
    stage = ROOT/'outputs/reaching/phaseC3_encoder_F_audit'
    cache = next((stage/'raw_cache').glob('indy_20160411_02_*.npz'))
    with np.load(cache, allow_pickle=False) as arrays:
        key = next(k for k in arrays.files if 'train' in k and 'spikes' in k)
        spikes = arrays[key][:100].astype(np.float32)
    stats = json.loads((stage/'session_contracts/indy_20160411_02.json').read_text())['normalization']
    # Match the original fitted training normalization; no statistics are refitted.
    from src.body.data.odoherty_reaching import NormalizationStats
    normal = NormalizationStats(**{k:np.asarray(v) for k,v in stats.items()})
    spikes = (spikes - normal.neural_mean) / normal.neural_std
    x = torch.from_numpy(spikes.astype(np.float32))[None]
    predictions = {}
    for encoder in ('GRU', 'TCN'):
        checkpoint = stage/f'sources/history400/indy_20160411_02/{encoder}/F/seed0/best_checkpoint.pt'
        saved = load_checkpoint(checkpoint, map_location='cpu', weights_only=False)['model']
        width = saved['encoder.projection.0.weight'].shape[0] if encoder == 'TCN' else 64
        model = initial_source(encoder, 'F', 0, width=width).eval()
        model.load_state_dict(saved)
        with torch.inference_mode():
            output = model(x)
        assert all(torch.isfinite(v).all() for v in output.values())
        predictions[encoder] = {k:list(v.shape) for k,v in output.items()}
    counts['real_data_checkpoint_inference'] = predictions
    from src.body.benchmarks.run_neurobench_external import _load_official_ann
    official_weights = ROOT/'third_party/neurobench/examples/primate_reaching/model_data/2D_ANN_Weight/indy_20160622_01_model_state_dict.pth'
    official_state = load_checkpoint(official_weights, map_location='cpu', weights_only=True)
    official = _load_official_ann(ROOT/'third_party/neurobench', official_state['fc1.weight'].shape[1])
    official.load_state_dict(official_state)
    counts['neurobench_official_model_loaded'] = True
    assert relocate(OLD+'/data') == str(ROOT/'data')
    from collections import OrderedDict
    state = OrderedDict(x=torch.ones(1)); state._metadata = {'': {'version': 1}}
    assert relocate(state)._metadata == state._metadata
    return counts

def main() -> None:
    started = time.time()
    result = {'original_project_access_denied': True, 'status': 'running'}
    (ROOT / 'migration').mkdir(exist_ok=True)
    try:
        if '--tests' in sys.argv:
            os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
            sys.path.insert(1, str(ROOT/'third_party/python_test_tools'))
            import pytest
            code = pytest.main(['tests', '-q', '--disable-warnings', '--junitxml=migration/pytest.xml'])
            result['pytest_exit_code'] = int(code)
            assert code == 0, f'pytest failed: {code}'
            name = 'TESTS_VERIFIED.json'
        else:
            result.update(smoke())
            name = 'SMOKE_VERIFIED.json'
        loaded_files = [getattr(module, '__file__', '') or '' for module in sys.modules.values()]
        assert not any(str(path).startswith(OLD + '/') for path in loaded_files)
        result.update(status='passed', seconds=time.time()-started,
                      no_imported_modules_from_original=True,
                      access_guard='Python audit hooks plus explicit local data/checkpoint paths')
        (ROOT/'migration'/name).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
    except Exception:
        import traceback
        result.update(status='failed', traceback=traceback.format_exc())
        (ROOT/'migration/VERIFICATION_FAILURE.json').write_text(json.dumps(result, indent=2))
        raise

if __name__ == '__main__':
    main()
