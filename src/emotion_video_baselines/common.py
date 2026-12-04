from __future__ import annotations
import hashlib
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np


def stamp() -> str:
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: str | Path, obj) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    def default(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=default), encoding='utf-8')
    tmp.replace(p)


def load_config(path='configs/emotion_video_baselines/first10s.json') -> dict:
    return json.loads(Path(path).read_text())
