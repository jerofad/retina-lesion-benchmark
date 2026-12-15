"""Statistics for the robustness analyses (docs/QUALITY_ROBUSTNESS_PLAN.md) and the confidence intervals of
the result tables (lesionbench/bootstrap.py): image-level bootstrap of pooled metrics from per-image logit
histograms and of the other summary metrics, two-level resampling of seeds, Holm correction, bootstrap
p-values and partial Spearman correlation.

A bootstrap resample of images is a vector of counts ``w`` (how often each image was drawn). The pooled
histogram of a resample is ``w @ hist``, so many resamples are one matrix product. With
``w = ones`` these functions reproduce :func:`lesionbench.metrics.average_precision` and
:func:`~lesionbench.metrics.roc_auc` on the summed histograms exactly. Bins that are empty for every image are
dropped first; they change neither curve.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import rankdata


def resample_counts(n: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """``[n_resamples, n]`` multinomial draw counts: each row resamples ``n`` items with replacement."""
    if n == 0:
        return np.zeros((n_resamples, 0))
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_resamples).astype(np.float64)


def _trim(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used = (pos.sum(0) + neg.sum(0)) > 0
    return pos[:, used].astype(np.float64), neg[:, used].astype(np.float64)


def _pooled(weights: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pooled histograms ``[B, bins]`` (bins in descending logit order) of each resample."""
    p, n = _trim(pos, neg)
    weights = np.atleast_2d(weights).astype(np.float64)
    return (weights @ p)[:, ::-1], (weights @ n)[:, ::-1]


def _aupr_rows(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """AUPR (sklearn step definition) of each row of pooled histograms in descending logit order."""
    tp, fp = np.cumsum(p, axis=1), np.cumsum(n, axis=1)
    n_pos = tp[:, -1:] if tp.shape[1] else np.zeros((len(p), 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.nan_to_num(tp / (tp + fp))
        recall = tp / n_pos
        ap = np.sum(np.diff(recall, axis=1, prepend=0.0) * precision, axis=1)
    return np.where(n_pos[:, 0] > 0, ap, np.nan)


def _roc_auc_rows(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """ROC-AUC (trapezoids) of each row of pooled histograms in descending logit order."""
    tp, fp = np.cumsum(p, axis=1), np.cumsum(n, axis=1)
    n_pos = tp[:, -1:] if tp.shape[1] else np.zeros((len(p), 1))
    n_neg = fp[:, -1:] if fp.shape[1] else np.zeros((len(n), 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = np.concatenate([np.zeros_like(n_pos), tp / n_pos], axis=1)
        fpr = np.concatenate([np.zeros_like(n_neg), fp / n_neg], axis=1)
        auc = np.sum(np.diff(fpr, axis=1) * (tpr[:, 1:] + tpr[:, :-1]) / 2, axis=1)
    return np.where((n_pos[:, 0] > 0) & (n_neg[:, 0] > 0), auc, np.nan)


def bootstrap_aupr(weights: np.ndarray, pos: np.ndarray, neg: np.ndarray, chunk: int = 250) -> np.ndarray:
    """Pooled AUPR (sklearn step definition) of each resample; ``pos``/``neg`` are ``[n_images, n_bins]``."""
    weights = np.atleast_2d(weights)
    out = np.empty(len(weights))
    for start in range(0, len(weights), chunk):
        out[start : start + chunk] = _aupr_rows(*_pooled(weights[start : start + chunk], pos, neg))
    return out


def bootstrap_roc_auc(weights: np.ndarray, pos: np.ndarray, neg: np.ndarray, chunk: int = 250) -> np.ndarray:
    weights = np.atleast_2d(weights)
    out = np.empty(len(weights))
    for start in range(0, len(weights), chunk):
        out[start : start + chunk] = _roc_auc_rows(*_pooled(weights[start : start + chunk], pos, neg))
    return out


def bootstrap_curves(
    weights: np.ndarray, pos: np.ndarray, neg: np.ndarray, chunk: int = 250
) -> tuple[np.ndarray, np.ndarray]:
    """``(AUPR, ROC-AUC)`` of each resample, as :func:`bootstrap_aupr` and :func:`bootstrap_roc_auc` but
    pooling the histograms once."""
    weights = np.atleast_2d(weights)
    aupr, auc = np.empty(len(weights)), np.empty(len(weights))
    for start in range(0, len(weights), chunk):
        pooled = _pooled(weights[start : start + chunk], pos, neg)
        aupr[start : start + chunk] = _aupr_rows(*pooled)
        auc[start : start + chunk] = _roc_auc_rows(*pooled)
    return aupr, auc


def _ratio_rows(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def bootstrap_confusion(weights: np.ndarray, counts: np.ndarray) -> dict[str, np.ndarray]:
    """Pooled Dice, IoU, sensitivity and specificity of each resample from per-image confusion counts
    ``counts`` ``[n_images, 4]`` (tp, fp, fn, tn at a fixed threshold); NaN where a denominator is 0, as
    :class:`lesionbench.metrics.Confusion`."""
    tp, fp, fn, tn = (np.atleast_2d(weights).astype(np.float64) @ np.asarray(counts, np.float64)).T
    return {
        "dice": _ratio_rows(2 * tp, 2 * tp + fp + fn),
        "iou": _ratio_rows(tp, tp + fp + fn),
        "sensitivity": _ratio_rows(tp, tp + fn),
        "specificity": _ratio_rows(tn, tn + fp),
    }


def bootstrap_nanmean(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Mean of the finite per-image ``values`` in each resample (NaN if the resample has none), as
    ``lesionbench.metrics._nanmean`` on the resampled images."""
    values = np.asarray(values, np.float64)
    finite = np.isfinite(values)
    w = np.atleast_2d(weights).astype(np.float64)[:, finite]
    return _ratio_rows(w @ values[finite], w.sum(1))


def bootstrap_image_auroc(weights: np.ndarray, present: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Image-level detection AUROC of each resample: the probability that an image with the lesion scores
    higher than one without (ties count 1/2), which is sklearn's ``roc_auc_score`` on the resampled images
    (scores clipped to +-1e30 as ``lesionbench.metrics._image_auroc``); NaN unless the resample has images
    of both kinds."""
    present = np.asarray(present, bool)
    scores = np.clip(np.asarray(scores, np.float64), -1e30, 1e30)
    w = np.atleast_2d(weights).astype(np.float64)
    if present.all() or not present.any():
        return np.full(len(w), np.nan)
    s_pos, s_neg = scores[present], scores[~present]
    wins = (s_pos[:, None] > s_neg[None, :]) + 0.5 * (s_pos[:, None] == s_neg[None, :])  # [n_pos, n_neg]
    w_pos, w_neg = w[:, present], w[:, ~present]
    return _ratio_rows(np.einsum("bi,ij,bj->b", w_pos, wins, w_neg), w_pos.sum(1) * w_neg.sum(1))


def seed_draws(n_seeds: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """``[n_resamples, n_seeds]`` indices: each row resamples ``n_seeds`` runs with replacement."""
    return rng.integers(0, n_seeds, size=(n_resamples, n_seeds))


def resampled_seed_mean(per_seed: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Two-level bootstrap of a mean over seeds: ``per_seed`` ``[n_seeds, B]`` holds each run's statistic on
    the B image resamples; resample ``b`` averages the runs ``draws[b]`` on image resample ``b``."""
    per_seed = np.asarray(per_seed, np.float64)
    if draws.shape != (per_seed.shape[1], per_seed.shape[0]):
        raise ValueError(
            f"draws {draws.shape} do not fit {per_seed.shape[0]} seeds x {per_seed.shape[1]} resamples"
        )
    return per_seed[draws, np.arange(per_seed.shape[1])[:, None]].mean(1)


def pooled_dice(pos: np.ndarray, neg: np.ndarray, k: int) -> float:
    """Pooled Dice when bins ``k..`` are positive (as :func:`lesionbench.metrics.confusion_at_bin`)."""
    tp, fp = float(pos[:, k:].sum()), float(neg[:, k:].sum())
    fn = float(pos.sum()) - tp
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else math.nan


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    finite = samples[np.isfinite(samples)]
    if len(finite) == 0:
        return math.nan, math.nan
    alpha = (1 - level) / 2
    low, high = np.quantile(finite, [alpha, 1 - alpha])
    return float(low), float(high)


def bootstrap_p(samples: np.ndarray, null: float = 0.0) -> float:
    """Two-sided bootstrap p-value for "the statistic differs from ``null``" (add-one corrected)."""
    finite = samples[np.isfinite(samples)]
    if len(finite) == 0:
        return math.nan
    below = (np.sum(finite <= null) + 1) / (len(finite) + 1)
    above = (np.sum(finite >= null) + 1) / (len(finite) + 1)
    return float(min(1.0, 2 * min(below, above)))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaNs are left out of the family and stay NaN)."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(p), np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    m = len(finite)
    order = finite[np.argsort(p[finite], kind="stable")]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted.tolist()


def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray | None = None) -> float:
    """Spearman correlation of ``x`` and ``y`` after removing the (rank-)linear effect of ``covariates``.

    All variables are rank-transformed; ranks of ``x`` and ``y`` are regressed on an intercept and the
    covariate ranks, and the residuals correlated (Pearson). Without covariates this is plain Spearman.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan
    design = [np.ones(len(x))]
    if covariates is not None:
        cov = np.asarray(covariates, float).reshape(len(x), -1)
        design += [rankdata(cov[:, j]) for j in range(cov.shape[1])]
    design = np.column_stack(design)

    def residual(v):
        r = rankdata(v)
        beta, *_ = np.linalg.lstsq(design, r, rcond=None)
        return r - design @ beta

    rx, ry = residual(x), residual(y)
    denominator = math.sqrt(float(rx @ rx) * float(ry @ ry))
    return float(rx @ ry / denominator) if denominator > 0 else math.nan


def bootstrap_partial_spearman(
    x: np.ndarray, y: np.ndarray, covariates: np.ndarray | None, n_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    n = len(x)
    out = np.empty(n_resamples)
    cov = None if covariates is None else np.asarray(covariates, float).reshape(n, -1)
    for b in range(n_resamples):
        idx = rng.integers(0, n, n)
        out[b] = partial_spearman(x[idx], y[idx], None if cov is None else cov[idx])
    return out
