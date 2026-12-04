"""No correlation-squared or force-finite replacements."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import numpy as np

from src.body.data.reaching_aer_benchmark.contracts import digest, identity, write_json


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict:
    y, p = np.asarray(truth, np.float64), np.asarray(prediction, np.float64)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 2 or len(y) < 2:
        raise ValueError('Paired [N,2] predictions, N>=2, required')
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Nonfinite predictions/labels are failures, not removable rows')
    sse = np.square(y-p).sum(0)
    sst = np.square(y-y.mean(0)).sum(0)
    r = np.full(2, np.nan)
    np.divide(sse, sst, out=r, where=sst > 0)
    r = 1-r
    finite = lambda v: float(v) if np.isfinite(v) else None
    return dict(r2_xy=[finite(v) for v in r], r2_mean=finite(r.mean()),
                r2_variance_weighted=finite(1-sse.sum()/sst.sum()) if sst.sum() > 0 else None,
                rmse_mm_s=float(np.sqrt(np.mean((y-p)**2))),
                rmse_xy_mm_s=np.sqrt(np.mean((y-p)**2, axis=0)).tolist(),
                target_variance_xy=(sst/len(y)).tolist(), query_count=len(y),
                r2_status='defined' if np.all(sst > 0) else 'undefined_zero_variance')


def save_predictions(path: Path, prediction: np.ndarray, endpoints_s: np.ndarray,
                     neural_support_s: np.ndarray, *, contract: dict) -> None:
    """Prediction artifacts deliberately contain no target truth."""
    path = Path(path)
    if path.exists() or path.with_suffix('.json').exists():
        raise FileExistsError('Use validated resume, never overwrite saved predictions')
    pred, times = np.asarray(prediction, np.float32), np.asarray(endpoints_s, np.float64)
    if pred.shape != (len(times), 2) or not np.isfinite(pred).all() or not np.all(np.diff(times) > 0):
        raise ValueError('Finite predictions and unique physical timestamps required')
    support = np.asarray(neural_support_s, float)
    if support.shape != (len(times), 2) or not np.allclose(support[:, 1], times, rtol=0, atol=1e-9):
        raise ValueError('Invalid raw support trace')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.npz.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, prediction=pred, endpoints_s=times, neural_support_s=support)
    temp.replace(path)
    write_json(path.with_suffix('.json'), dict(contract=contract, identity=identity(contract),
                                              sha256=digest(path)), exclusive=True)


def validate_prediction(path: Path, contract: dict) -> dict:
    record = json.loads(path.with_suffix('.json').read_text())
    if record['identity'] != identity(contract) or record['contract'] != contract or record['sha256'] != digest(path):
        raise PermissionError('Prediction resume contract or content changed')
    with np.load(path, allow_pickle=False) as p:
        if p['prediction'].shape != (len(p['endpoints_s']), 2) or not np.isfinite(p['prediction']).all():
            raise ValueError('Incomplete prediction output')
    return record


def clustered_pair(delta: np.ndarray, dates: np.ndarray, *, seed: int = 20261013,
                   repeats: int = 10000, weighting: str = 'session_equal', family_size: int = 1) -> dict:
    d, dates = np.asarray(delta, float), np.asarray(dates)
    if d.ndim != 1 or len(d) != len(dates) or len(d) < 2 or not np.isfinite(d).all():
        raise ValueError('Explicit finite paired sessions required')
    if weighting not in ('session_equal', 'date_equal') or family_size < 1:
        raise ValueError('Invalid inference contract')
    clusters = [d[dates == day] for day in np.unique(dates)]
    if len(clusters) < 2:
        raise ValueError('At least two independent date clusters required')
    sums = np.asarray([c.sum() for c in clusters])
    sizes = np.asarray([len(c) for c in clusters])
    if weighting == 'date_equal':
        sums, sizes = sums / sizes, np.ones(len(sizes))
    estimate = sums.sum()/sizes.sum()
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(clusters), (repeats, len(clusters)))
    draws = sums[ix].sum(1)/sizes[ix].sum(1)
    n = len(clusters)
    if n <= 20:
        # Enumerate signs in bounded chunks instead of allocating 2^20 x 20.
        extreme, count = 0, 0
        iterator = itertools.product((-1, 1), repeat=n)
        while chunk := list(itertools.islice(iterator, 4096)):
            vals = np.asarray(chunk) @ sums / sizes.sum()
            extreme += int(np.sum(np.abs(vals) >= abs(estimate)-1e-14))
            count += len(vals)
        p = extreme/count
    else:
        extreme = 0
        for _ in range(100):
            vals = rng.choice([-1, 1], (1000, n)) @ sums / sizes.sum()
            extreme += int(np.sum(np.abs(vals) >= abs(estimate)-1e-14))
        p = (extreme+1)/100001
    return dict(mean=float(estimate), median=float(np.median(d)),
                ci95=np.quantile(draws, [.025, .975]).tolist(),
                simultaneous_lower=float(np.quantile(draws, .05/family_size)),
                p_date_signflip=float(p), sessions=len(d), dates=len(clusters),
                weighting=weighting, positive_sessions=int(np.sum(d > 0)))


def holm(pvalues: list[float], *, family_size: int | None = None) -> list[float]:
    p = np.asarray(pvalues, float)
    m = len(p) if family_size is None else family_size
    if m < len(p) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid predeclared family')
    order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate((m-np.arange(len(p)))*p[order]))
    out = np.empty(len(p))
    out[order] = adjusted
    return out.tolist()


def noninferiority(lower: float, margin: float = .01) -> str:
    return 'supported' if np.isfinite(lower) and lower > -margin else 'insufficient evidence'
