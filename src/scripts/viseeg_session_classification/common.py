import hashlib
import json
import os
import random
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'configs/viseeg_session_classification/sub87737672_g5_teacher.json'
METHODS = ['Frozen', 'Moments', 'G5', 'KDstudent', 'E-step', 'E-label']

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    def convert(x):
        if isinstance(x, Path): return str(x)
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        raise TypeError(type(x).__name__)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=convert, allow_nan=False) + '\n')
    temp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()

def tensor_hash(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def save_checkpoint(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); torch.save(obj, tmp); tmp.replace(path)

def load_checkpoint(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=False)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def setup(config=DEFAULT_CONFIG):
    c = read(config); out = ROOT / 'outputs/viseeg_session_classification' / c['run_id']
    report = ROOT / 'reports/viseeg_session_classification' / c['run_id']
    out.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    return c, out, report

def moments_np(x, floor):
    mean = x.astype(np.float64).mean(axis=(0, 1))
    std = x.astype(np.float64).std(axis=(0, 1), ddof=0)
    return mean.astype('float32'), np.maximum(std, floor).astype('float32'), int((std < floor).sum())

def batch_plan(pools, steps, seed, batch_size=32):
    """Session-balanced shuffled cycles; trial cycles fill a fixed batch, including repeats."""
    rng = np.random.default_rng(seed)
    pools = {str(k): np.asarray(v, dtype=np.int64) for k, v in pools.items() if len(v)}
    remaining = {k: [] for k in pools}; sessions = []; plans = []
    for _ in range(steps):
        if not sessions: sessions = list(rng.permutation(sorted(pools)))
        s = sessions.pop(0)
        while len(remaining[s]) < batch_size: remaining[s].extend(rng.permutation(pools[s]).tolist())
        plans.append((s, remaining[s][:batch_size])); remaining[s] = remaining[s][batch_size:]
    return plans
