"""Scoring metrics for both tracks.

The regression track is ranked by macro-averaged RAE (MA-RAE). For the three
log-scored endpoints we take log10 of predictions and truth first; RPTEC stays
linear.
"""

from __future__ import annotations

import numpy as np

from .schema import REGRESSION_ENDPOINTS, Endpoint


def _as_float(a) -> np.ndarray:
    return np.asarray(a, dtype=float).ravel()


def rae(y_true, y_pred, eps: float = 1e-12) -> float:
    """Relative absolute error vs. a mean predictor. Lower is better; <1 beats mean."""
    yt, yp = _as_float(y_true), _as_float(y_pred)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if yt.size == 0:
        return float("nan")
    numerator = np.abs(yp - yt).sum()
    denominator = np.abs(yt - yt.mean()).sum()
    if denominator <= eps:
        return float("nan")
    return float(numerator / denominator)


def score_scale(values, ep: Endpoint) -> np.ndarray:
    """Put an array on the scale the endpoint is scored on."""
    v = _as_float(values)
    if ep.scale == "log10":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log10(v)
    return v


def endpoint_rae(y_true, y_pred, ep: Endpoint) -> float:
    return rae(score_scale(y_true, ep), score_scale(y_pred, ep))


def macro_rae(y_true: dict[str, np.ndarray], y_pred: dict[str, np.ndarray]) -> float:
    """Mean of per-endpoint RAE across the four regression endpoints."""
    scores = []
    for ep in REGRESSION_ENDPOINTS:
        if ep.key not in y_true or ep.key not in y_pred:
            continue
        scores.append(endpoint_rae(y_true[ep.key], y_pred[ep.key], ep))
    return float(np.nanmean(scores)) if scores else float("nan")


def mcc(y_true, y_pred) -> float:
    """Multiclass Matthews correlation coefficient (no sklearn dependency)."""
    yt = np.asarray(y_true).astype(int).ravel()
    yp = np.asarray(y_pred).astype(int).ravel()
    labels = np.unique(np.concatenate([yt, yp]))
    n = yt.size
    if n == 0:
        return float("nan")
    # Confusion matrix
    cm = np.zeros((labels.size, labels.size), dtype=float)
    index = {lab: i for i, lab in enumerate(labels)}
    for t, p in zip(yt, yp):
        cm[index[t], index[p]] += 1
    t_sum = cm.sum(axis=1)
    p_sum = cm.sum(axis=0)
    trace = np.trace(cm)
    cov_ytyp = trace * n - np.dot(t_sum, p_sum)
    cov_ypyp = n**2 - np.dot(p_sum, p_sum)
    cov_ytyt = n**2 - np.dot(t_sum, t_sum)
    denom = np.sqrt(cov_ypyp * cov_ytyt)
    if denom == 0:
        return 0.0
    return float(cov_ytyp / denom)
