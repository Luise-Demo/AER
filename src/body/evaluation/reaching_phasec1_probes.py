"""Source-fitted, capacity-matched probes and descriptive time/geometry metrics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def finite_matrix(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Expected finite [observation, feature] matrix with at least two rows')
    return values


def mean_r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    truth, prediction = finite_matrix(truth), finite_matrix(prediction)
    if truth.shape != prediction.shape:
        raise ValueError('Prediction and truth shapes differ')
    denominator = np.sum((truth - truth.mean(0)) ** 2, axis=0)
    if np.any(denominator < 1e-12):
        return float('nan')
    return float(np.mean(1 - np.sum((truth - prediction) ** 2, axis=0) / denominator))


@dataclass(frozen=True)
class SourceProjection:
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray
    score_scale: np.ndarray

    @classmethod
    def fit(cls, source_train: np.ndarray, dimension: int, *, role: str) -> 'SourceProjection':
        if role != 'source_train':
            raise PermissionError('Probe transform may be fitted only on source train')
        x = finite_matrix(source_train)
        if dimension > min(x.shape):
            raise ValueError('Insufficient source samples/features for common probe dimension')
        mean, scale = x.mean(0), x.std(0)
        scale = np.maximum(scale, 1e-8)
        centered = (x - mean) / scale
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        components = vt[:dimension].T.copy()
        for column in range(dimension):
            pivot = np.argmax(np.abs(components[:, column]))
            components[:, column] *= np.sign(components[pivot, column]) or 1.
        score_scale = np.maximum(singular[:dimension] / np.sqrt(len(x)), 1e-8)
        return cls(mean, scale, components, score_scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        x = finite_matrix(values)
        if x.shape[1] != len(self.mean):
            raise ValueError('Representation width differs from source transform')
        return ((x - self.mean) / self.scale) @ self.components / self.score_scale

    def arrays(self) -> dict[str, np.ndarray]:
        return dict(projection_mean=self.mean, projection_scale=self.scale,
                    projection_components=self.components, projection_score_scale=self.score_scale)


def fit_ridge(x: np.ndarray, y: np.ndarray, regularization: float, *, role: str) -> np.ndarray:
    if role != 'source_train':
        raise PermissionError('Probe weights may be fitted only on source train')
    x, y = finite_matrix(x), finite_matrix(y)
    if len(x) != len(y) or regularization <= 0:
        raise ValueError('Invalid ridge inputs')
    design = np.column_stack((x, np.ones(len(x))))
    penalty = regularization * np.eye(design.shape[1])
    penalty[-1, -1] = 0.
    return np.linalg.solve(design.T @ design / len(x) + penalty, design.T @ y / len(x))


def predict_ridge(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.column_stack((finite_matrix(x), np.ones(len(x)))) @ weights


def effective_rank(values: np.ndarray) -> float:
    x = finite_matrix(values)
    eigenvalues = np.maximum(np.linalg.eigvalsh(np.cov(x, rowvar=False)), 0.)
    denominator = np.sum(eigenvalues ** 2)
    return float(eigenvalues.sum() ** 2 / denominator) if denominator > 1e-24 else float('nan')


def support_block_ids(origins: np.ndarray, raw_block_steps: int = 1000) -> np.ndarray:
    """Exclude windows whose full raw history/future support crosses a block edge."""
    origin = np.asarray(origins, dtype=np.int64)
    left, right = origin - 106, origin + 111
    valid = (left // raw_block_steps) == (right // raw_block_steps)
    return np.where(valid, left // raw_block_steps, -1)


def rank_with_block_uncertainty(values: np.ndarray, origins: np.ndarray, *,
                                block_steps: int, samples: int, seed: int) -> dict:
    x = finite_matrix(values)
    if len(x) != len(origins):
        raise ValueError('Origins must identify each representation sample')
    block_ids = support_block_ids(origins, block_steps)
    blocks = [x[block_ids == k] for k in np.unique(block_ids[block_ids >= 0])]
    blocks = [v for v in blocks if len(v) >= 2]
    result = dict(effective_rank=effective_rank(x), representation_dimension=x.shape[1],
                  effective_rank_fraction=effective_rank(x)/x.shape[1],
                  rank_bootstrap_blocks=len(blocks), rank_ci_low=float('nan'),
                  rank_ci_high=float('nan'))
    if len(blocks) >= 3:
        rng = np.random.default_rng(seed)
        estimates = [effective_rank(np.concatenate([blocks[k] for k in rng.integers(
            len(blocks), size=len(blocks))])) for _ in range(samples)]
        result.update(rank_ci_low=float(np.nanquantile(estimates, .025)),
                      rank_ci_high=float(np.nanquantile(estimates, .975)),
                      effective_rank_guarded=effective_rank(np.concatenate(blocks)))
    return result


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x, y = finite_matrix(x), finite_matrix(y)
    if len(x) != len(y):
        raise ValueError('CKA observations must be matched')
    x, y = x - x.mean(0), y - y.mean(0)
    denominator = np.linalg.norm(x.T @ x, 'fro') * np.linalg.norm(y.T @ y, 'fro')
    return float(np.linalg.norm(y.T @ x, 'fro') ** 2 / denominator) if denominator > 1e-24 else float('nan')


def procrustes_residual(x: np.ndarray, y: np.ndarray) -> float:
    x, y = finite_matrix(x), finite_matrix(y)
    if x.shape != y.shape:
        raise ValueError('Procrustes requires the same model feature space')
    x, y = x - x.mean(0), y - y.mean(0)
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if min(nx, ny) < 1e-12:
        return float('nan')
    similarity = np.linalg.svd((x / nx).T @ (y / ny), compute_uv=False).sum()
    return float(np.sqrt(max(0., 2 - 2 * min(float(similarity), 1.))))


def behavior_bins(velocity: np.ndarray, speed_edges: np.ndarray) -> np.ndarray:
    velocity = finite_matrix(velocity)
    # Preserve the original half-open [-pi, pi) convention, including +pi exclusion.
    angle = np.arctan2(velocity[:, 1], velocity[:, 0])
    direction = np.searchsorted(np.linspace(-np.pi, np.pi, 9), angle, side='right') - 1
    speed = np.searchsorted(speed_edges, np.linalg.norm(velocity, axis=1), side='right')
    return np.where(direction < 8, direction * 3 + speed, -1)


def behavior_geometry(source: np.ndarray, source_velocity: np.ndarray,
                      target: np.ndarray, target_velocity: np.ndarray, *,
                      speed_edges: np.ndarray, minimum_samples: int = 100,
                      minimum_bins: int = 12) -> tuple[dict, dict]:
    source, target = finite_matrix(source), finite_matrix(target)
    if source.shape[1] != target.shape[1]:
        raise ValueError('Compare each target with its own source representation')
    if len(source) != len(source_velocity) or len(target) != len(target_velocity):
        raise ValueError('Behavior and latent samples must be matched')
    sb, tb = behavior_bins(source_velocity, speed_edges), behavior_bins(target_velocity, speed_edges)
    scale = np.maximum(source.std(0), 1e-8)
    mean_values, cov_values, centers_s, centers_t, counts, ids = [], [], [], [], [], []
    for k in range(24):
        a, b = source[sb == k], target[tb == k]
        if min(len(a), len(b)) < minimum_samples:
            continue
        am, bm = a.mean(0), b.mean(0)
        ac, bc = np.cov(a / scale, rowvar=False), np.cov(b / scale, rowvar=False)
        mean_values.append(np.linalg.norm((bm - am) / scale))
        cov_values.append(np.linalg.norm(bc - ac, 'fro') / max(np.linalg.norm(ac, 'fro'), 1e-8))
        centers_s.append(am); centers_t.append(bm); counts.append((len(a), len(b))); ids.append(k)
    result = dict(behavior_conditioned_bins_used=len(ids), behavior_conditioned_total_bins=24,
                  behavior_conditioned_reliable=len(ids) >= minimum_bins,
                  mean_mismatch_l2=float(np.mean(mean_values)) if ids else float('nan'),
                  mean_mismatch_rms=float(np.mean(mean_values)/np.sqrt(source.shape[1])) if ids else float('nan'),
                  covariance_mismatch=float(np.mean(cov_values)) if ids else float('nan'),
                  linear_cka=float('nan'), procrustes_residual=float('nan'))
    if len(ids) >= 2:
        result.update(linear_cka=linear_cka(np.asarray(centers_s), np.asarray(centers_t)),
                      procrustes_residual=procrustes_residual(np.asarray(centers_s), np.asarray(centers_t)))
    return result, dict(source_centers=np.asarray(centers_s), target_centers=np.asarray(centers_t),
                        bin_ids=np.asarray(ids), bin_counts=np.asarray(counts),
                        source_bin_ids=sb, target_bin_ids=tb, source_feature_scale=scale)


def temporal_summary(values: np.ndarray, origins: np.ndarray, *, step: int) -> dict:
    x, origins = finite_matrix(values), np.asarray(origins)
    if len(x) != len(origins) or not np.all(np.diff(origins) > 0):
        raise ValueError('Temporal metrics require strictly ordered sample origins')
    valid = np.diff(origins) == step
    a, b = x[:-1][valid], x[1:][valid]
    if not len(a):
        return dict(temporal_pairs=0, temporal_step_ms=4*step,
                    autocorrelation=float('nan'), increment_rms=float('nan'))
    centered = x - x.mean(0)
    ca, cb = centered[:-1][valid], centered[1:][valid]
    denominator = np.sqrt(np.sum(ca*ca) * np.sum(cb*cb))
    return dict(temporal_pairs=len(a), temporal_step_ms=4*step,
                autocorrelation=float(np.sum(ca*cb)/denominator) if denominator > 1e-24 else float('nan'),
                increment_rms=float(np.sqrt(np.mean((b-a)**2))))


def session_means(frame: pd.DataFrame, *, value: str = 'mean_r2',
                  dimensions: tuple[str, ...] = ('method', 'context_seconds', 'context_style', 'horizon_ms')) -> pd.DataFrame:
    required = ['fold_id', 'session_id', 'seed', *dimensions]
    if not set(required + [value]) <= set(frame.columns):
        raise ValueError('Missing columns for repeat -> seed -> session aggregation')
    per_seed = frame.groupby(required, dropna=False, as_index=False)[value].mean()
    return per_seed.groupby(['fold_id', 'session_id', *dimensions], dropna=False, as_index=False).agg(
        **{value: (value, 'mean'), 'seed_count': ('seed', 'nunique')})


def paired_stats(a: pd.DataFrame, b: pd.DataFrame, *, value: str = 'mean_r2',
                 samples: int = 5000, seed: int = 20260909) -> dict:
    keys = ['fold_id', 'session_id']
    if a.duplicated(keys).any() or b.duplicated(keys).any():
        raise ValueError('Reduce to one observation per held-out session before pairing')
    if set(map(tuple, a[keys].to_numpy())) != set(map(tuple, b[keys].to_numpy())):
        raise ValueError('Paired comparisons require identical session sets')
    merged = a[keys+[value]].merge(b[keys+[value]], on=keys, suffixes=('_a', '_b'), validate='one_to_one')
    finite = np.isfinite(merged[f'{value}_a']) & np.isfinite(merged[f'{value}_b'])
    valid = merged.loc[finite]
    delta = (valid[f'{value}_a'] - valid[f'{value}_b']).to_numpy()
    if not len(delta):
        return dict(n_sessions=0, excluded_nonfinite=len(merged), evidence='insufficient_evidence')
    rng = np.random.default_rng(seed)
    bootstrap = delta[rng.integers(len(delta), size=(samples, len(delta)))].mean(1)
    p = float(wilcoxon(delta, zero_method='wilcox', alternative='two-sided', method='auto').pvalue) if np.any(delta) else 1.
    dates = valid['session_id'].str.extract(r'_(\d{8})_')[0].to_numpy()
    if pd.isna(dates).any():
        raise ValueError('Date sensitivity requires an identifiable session date')
    clusters = [delta[dates == day] for day in sorted(set(dates))]
    # Resample whole dates, then retain session weighting within each bootstrap sample.
    date_boot = [np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]).mean()
                 for _ in range(samples)]
    return dict(n_sessions=len(delta), n_dates=len(clusters), excluded_nonfinite=len(merged)-len(delta),
                mean_delta=float(delta.mean()), median_delta=float(np.median(delta)),
                ci_low=float(np.quantile(bootstrap,.025)), ci_high=float(np.quantile(bootstrap,.975)),
                date_cluster_ci_low=float(np.quantile(date_boot,.025)),
                date_cluster_ci_high=float(np.quantile(date_boot,.975)), wilcoxon_p=p,
                fraction_improved=float(np.mean(delta > 0)),
                paired_sessions=valid['session_id'].tolist(), paired_deltas=delta.tolist(),
                inference_scope='within_Indy_development_sessions_exploratory')


def add_bh(records: list[dict], p_key: str = 'wilcoxon_p') -> None:
    indices = [i for i,r in enumerate(records) if np.isfinite(r.get(p_key, np.nan))]
    ordered = sorted(indices, key=lambda i: records[i][p_key])
    previous = 1.
    for rank in range(len(ordered), 0, -1):
        index = ordered[rank-1]
        previous = min(previous, records[index][p_key]*len(ordered)/rank)
        records[index]['bh_q'] = float(previous)


def json_finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_finite(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_finite(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_finite(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value
