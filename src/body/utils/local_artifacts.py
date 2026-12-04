"""Read historical metadata using this checkout's files, keeping archives immutable."""
from pathlib import Path
from typing import Any
import copy

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ORIGINAL_ROOT = '/home/liudemao/my_proj'
ORIGINAL_VALIDATOR = '/home/liudemao/.codex/skills/validate-latent-structure/scripts/validate_latent_bundle.py'

def relocate(value: Any) -> Any:
    """Relocate paths only; preserve model tensors, metrics, and original hashes."""
    if isinstance(value, str):
        if value == ORIGINAL_ROOT or value.startswith(ORIGINAL_ROOT + '/'):
            return str(PROJECT_ROOT) + value[len(ORIGINAL_ROOT):]
        if value == ORIGINAL_VALIDATOR:
            return str(PROJECT_ROOT / 'third_party/latent_validation/validate_latent_bundle.py')
        external = '/tmp/neurobench-2.3.0'
        if value == external or value.startswith(external + '/'):
            return str(PROJECT_ROOT / 'third_party/neurobench') + value[len(external):]
        return value
    if isinstance(value, Path):
        return Path(relocate(str(value)))
    if isinstance(value, dict):
        result = copy.copy(value)
        result.clear()
        result.update((relocate(k), relocate(v)) for k, v in value.items())
        return result
    if isinstance(value, list):
        return [relocate(v) for v in value]
    if isinstance(value, tuple):
        items = tuple(relocate(v) for v in value)
        if hasattr(value, '_fields'):
            return type(value)(*items)
        return items if type(value) is tuple else type(value)(items)
    return value

def load_checkpoint(path: Any, *args: Any, **kwargs: Any) -> Any:
    import torch
    return relocate(torch.load(relocate(path), *args, **kwargs))
