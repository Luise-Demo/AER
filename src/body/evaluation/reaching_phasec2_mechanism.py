"""Descriptive channel maps and code stability in a single learned basis."""
from __future__ import annotations

from src.body.utils import artifact_json as json
from itertools import combinations
import numpy as np
import pandas as pd


def channel_summary(matrix: np.ndarray, bias: np.ndarray, effective_matrix: np.ndarray,
                    effective_bias: np.ndarray, epsilon: float = 1e-8) -> dict:
    matrix, effective_matrix = np.asarray(matrix, float), np.asarray(effective_matrix, float)
    bias, effective_bias = np.asarray(bias, float), np.asarray(effective_bias, float)
    if matrix.shape != (96, 96) or effective_matrix.shape != (96, 96):
        raise ValueError('Expected audited 96-channel affine operators')
    if bias.shape != (96,) or effective_bias.shape != (96,):
        raise ValueError('Expected a 96-channel affine bias')
    if not all(np.isfinite(x).all() for x in (matrix, bias, effective_matrix, effective_bias)):
        raise ValueError('Nonfinite channel operators')
    delta = matrix - np.eye(96)
    diagonal = np.diag(np.diag(delta))
    offdiagonal = delta - diagonal
    norm = float(np.linalg.norm(delta))
    diag_fraction = float(np.linalg.norm(diagonal) / (norm + epsilon))
    offdiag_fraction = float(np.linalg.norm(offdiagonal) / (norm + epsilon))
    spectrum = np.linalg.svd(delta, compute_uv=False)
    total = float(spectrum.sum())
    positive = spectrum[spectrum > 0] / total if total > 0 else np.array([])
    rank = float(np.exp(-np.sum(positive*np.log(positive)))) if len(positive) else 0.
    return dict(extra_channel_delta_norm=norm,
        diag_fraction=diag_fraction, offdiag_fraction=offdiag_fraction,
        diag_squared_fraction=diag_fraction**2, offdiag_squared_fraction=offdiag_fraction**2,
        fractions_defined=norm > 0, effective_rank_delta=rank,
        effective_rank_definition='entropy of normalized singular values of M-I',
        delta_singular_values=json.dumps(spectrum.tolist()),
        extra_bias_norm=float(np.linalg.norm(bias)),
        effective_O_composed_delta_norm=float(np.linalg.norm(effective_matrix-np.eye(96))),
        effective_O_composed_bias_norm=float(np.linalg.norm(effective_bias)),
        interpretation='learned model operator; no neuron correspondence claim')


def coefficient_stability(rows: pd.DataFrame) -> pd.DataFrame:
    """One input row per vector; never pool independently trained coordinates."""
    keys = ['fold_id', 'source_family', 'seed', 'method', 'context_seconds', 'coefficient_group']
    required = keys + ['session_id', 'context_style', 'repeat', 'coefficients']
    if not set(required).issubset(rows.columns):
        raise ValueError('Missing coefficient identity or context fields')
    local = rows[rows.context_style == 'random'].copy()
    if local.duplicated(keys + ['session_id', 'repeat']).any():
        raise ValueError('Duplicated random contexts')
    result = []
    for key, group in local.groupby(keys, sort=True, dropna=False):
        vectors, cosines, undefined = [], [], 0
        for sid, session in group.groupby('session_id', sort=True):
            if set(session.repeat) != {0, 1, 2}:
                raise ValueError(f'Expected three registered random contexts: {sid}')
            value = np.stack([np.asarray(json.loads(x) if isinstance(x, str) else x, float)
                              for x in session.sort_values('repeat').coefficients])
            if value.ndim != 2 or value.shape[1] == 0 or not np.isfinite(value).all():
                raise ValueError('Invalid coefficient vectors')
            vectors.append(value)
            for first, second in combinations(value, 2):
                denominator = np.linalg.norm(first)*np.linalg.norm(second)
                if denominator > 0:
                    cosines.append(float(np.clip(first@second/denominator, -1, 1)))
                else:
                    undefined += 1
        values = np.stack(vectors)
        within = float(values.var(axis=1, ddof=1).mean())
        between = float(values.mean(axis=1).var(axis=0, ddof=1).mean()) if len(values) > 1 else None
        ratio = within/between if between is not None and between > 0 else None
        descriptive = between/(between+within) if between is not None and between+within > 0 else None
        result.append(dict(zip(keys, key), session_count=len(values), random_contexts_per_session=3,
            coefficient_dimension=values.shape[2], within_session_sample_variance=within,
            between_session_mean_sample_variance=between, within_over_between_variance=ratio,
            between_over_total_descriptive_ratio=descriptive, unbiased_ICC=False,
            mean_within_session_cosine=float(np.mean(cosines)) if cosines else None,
            finite_cosine_pairs=len(cosines), zero_norm_cosine_pairs=undefined,
            ratio_unavailable_reason=('one session' if between is None else
                                      'zero between-session variance' if between == 0 else ''),
            pooling='same fold/source/seed/model/group only; equal session and coordinate weighting'))
    return pd.DataFrame(result)
