"""Per-lesion segmentation metrics computed inside the field of view.

Predicted probabilities are quantised into ``n_bins`` equal-width bins, and for every image and
lesion we keep two histograms: probabilities of lesion pixels and of background pixels (FOV only).
From these histograms everything is exact up to the quantisation:

- AUPR (average precision, sklearn's step definition) and ROC-AUC, pooled over a dataset or per image
- confusion counts, Dice, IoU, sensitivity, specificity at any threshold ``k / n_bins``
- the validation threshold that maximises pooled Dice

Histograms are tiny (``2 x n_bins`` integers per image and lesion) and additive, so pooled metrics
over any subset of images (bootstrap resamples, quality strata, ...) need no second inference pass.

Conventions:

- A prediction is positive when ``prob >= threshold``; thresholds live on the bin grid ``k / n_bins``.
- Channels where ``valid`` is False are skipped entirely (unknown, not negative).
- Per-image Dice/IoU are NaN when both target and prediction are empty; per-image AUPR is NaN when
  the image has no lesion pixels. Means over images ignore NaNs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from lesionbench.data.lesions import Lesion

DEFAULT_BINS = 1000


# ---------------------------------------------------------------------------------------------
# Metrics from a pair of histograms
# ---------------------------------------------------------------------------------------------


def _descending_cumulative(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TP and FP when thresholding at each bin, from the highest bin down."""
    return np.cumsum(pos[::-1], dtype=np.float64), np.cumsum(neg[::-1], dtype=np.float64)


def average_precision(pos: np.ndarray, neg: np.ndarray) -> float:
    """Area under the precision-recall curve as ``sum (R_k - R_{k-1}) P_k`` (sklearn definition)."""
    n_pos = pos.sum()
    if n_pos == 0:
        return math.nan
    tp, fp = _descending_cumulative(pos, neg)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.nan_to_num(tp / (tp + fp))
    recall = tp / n_pos
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos == 0 or n_neg == 0:
        return math.nan
    tp, fp = _descending_cumulative(pos, neg)
    tpr = np.concatenate([[0.0], tp / n_pos])
    fpr = np.concatenate([[0.0], fp / n_neg])
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def dice(self) -> float:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def iou(self) -> float:
        return _ratio(self.tp, self.tp + self.fp + self.fn)

    @property
    def sensitivity(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def specificity(self) -> float:
        return _ratio(self.tn, self.tn + self.fp)

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def accuracy(self) -> float:
        return _ratio(self.tp + self.tn, self.tp + self.fp + self.fn + self.tn)


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else math.nan


def threshold_to_bin(threshold: float, n_bins: int) -> int:
    return int(np.clip(round(threshold * n_bins), 0, n_bins))


def confusion_at(pos: np.ndarray, neg: np.ndarray, threshold: float) -> Confusion:
    k = threshold_to_bin(threshold, len(pos))
    tp, fp = int(pos[k:].sum()), int(neg[k:].sum())
    return Confusion(tp=tp, fp=fp, fn=int(pos.sum()) - tp, tn=int(neg.sum()) - fp)


def best_dice_threshold(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    """Threshold on the bin grid (excluding 0, i.e. "everything positive") that maximises Dice.

    Without any lesion pixel Dice is 0 at every threshold, and the argmax would pick the lowest one
    (almost everything positive); return the neutral 0.5 and NaN instead.
    """
    n_bins = len(pos)
    if pos.sum() == 0:
        return 0.5, math.nan
    tp_desc, fp_desc = _descending_cumulative(pos, neg)
    # Index k (1..n_bins-1) means "bins k..n-1 are positive": tp = tp_desc[n_bins - 1 - k].
    k = np.arange(1, n_bins)
    tp, fp = tp_desc[n_bins - 1 - k], fp_desc[n_bins - 1 - k]
    fn = pos.sum() - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        dice = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    if np.all(np.isnan(dice)):
        return 0.5, math.nan
    best = int(np.nanargmax(dice))
    return float(k[best] / n_bins), float(dice[best])


# ---------------------------------------------------------------------------------------------
# Accumulating histograms over a dataset
# ---------------------------------------------------------------------------------------------


@dataclass
class HistogramStore:
    """Per-image, per-lesion histograms of FOV pixel probabilities."""

    lesions: tuple[Lesion, ...]
    n_bins: int = DEFAULT_BINS
    sample_ids: list[str] = field(default_factory=list)
    pos: list[np.ndarray] = field(default_factory=list)  # each [C, n_bins]
    neg: list[np.ndarray] = field(default_factory=list)
    valid: list[np.ndarray] = field(default_factory=list)  # each [C] bool
    max_prob: list[np.ndarray] = field(default_factory=list)  # each [C], max prob inside FOV

    @torch.no_grad()
    def update(
        self,
        prob: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
        fov: torch.Tensor,
        sample_ids: Sequence[str],
    ) -> None:
        """Add a batch: ``prob``/``target`` ``[B, C, H, W]``, ``valid`` ``[B, C]``, ``fov`` ``[B, 1, H, W]``."""
        prob, target = prob.detach().float().cpu(), target.detach().cpu() > 0.5
        valid, fov = valid.detach().cpu().bool(), fov.detach().cpu().bool()
        bins = (prob * self.n_bins).long().clamp_(0, self.n_bins - 1)
        channels = len(self.lesions)
        for b, sample_id in enumerate(sample_ids):
            inside = fov[b, 0]
            pos = np.zeros((channels, self.n_bins), dtype=np.int64)
            neg = np.zeros((channels, self.n_bins), dtype=np.int64)
            max_prob = np.full(channels, np.nan)
            for c in range(channels):
                if not valid[b, c]:
                    continue
                idx, lesion = bins[b, c][inside], target[b, c][inside]
                pos[c] = torch.bincount(idx[lesion], minlength=self.n_bins).numpy()
                neg[c] = torch.bincount(idx[~lesion], minlength=self.n_bins).numpy()
                max_prob[c] = float(prob[b, c][inside].max()) if inside.any() else math.nan
            self.sample_ids.append(sample_id)
            self.pos.append(pos)
            self.neg.append(neg)
            self.valid.append(valid[b].numpy().copy())
            self.max_prob.append(max_prob)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``pos``, ``neg`` ``[N, C, n_bins]``, ``valid`` ``[N, C]``, ``max_prob`` ``[N, C]``."""
        if not self.sample_ids:
            raise ValueError("No images accumulated")
        return np.stack(self.pos), np.stack(self.neg), np.stack(self.valid), np.stack(self.max_prob)

    def save(self, path: Path | str) -> None:
        pos, neg, valid, max_prob = self.arrays()
        np.savez_compressed(
            path,
            sample_ids=np.array(self.sample_ids),
            lesions=np.array([lesion.value for lesion in self.lesions]),
            pos=pos.astype(np.int32),
            neg=neg.astype(np.int32),
            valid=valid,
            max_prob=max_prob,
        )

    @classmethod
    def load(cls, path: Path | str) -> HistogramStore:
        data = np.load(path)
        store = cls(tuple(Lesion(v) for v in data["lesions"]), n_bins=data["pos"].shape[-1])
        store.sample_ids = [str(s) for s in data["sample_ids"]]
        store.pos = list(data["pos"].astype(np.int64))
        store.neg = list(data["neg"].astype(np.int64))
        store.valid = list(data["valid"])
        store.max_prob = list(data["max_prob"])
        return store

    # -- results --------------------------------------------------------------------------------

    def select_thresholds(self) -> dict[Lesion, float]:
        """Per-lesion threshold maximising pooled Dice (call on the validation set)."""
        pos, neg, valid, _ = self.arrays()
        thresholds = {}
        for c, lesion in enumerate(self.lesions):
            rows = valid[:, c]
            thresholds[lesion] = best_dice_threshold(pos[rows, c].sum(0), neg[rows, c].sum(0))[0]
        return thresholds

    def per_image_rows(self, thresholds: Mapping[Lesion, float] | None = None) -> list[dict]:
        """One tidy row per (image, valid lesion)."""
        thresholds = thresholds or {}
        pos, neg, valid, max_prob = self.arrays()
        rows = []
        for i, sample_id in enumerate(self.sample_ids):
            for c, lesion in enumerate(self.lesions):
                if not valid[i, c]:
                    continue
                threshold = thresholds.get(lesion, 0.5)
                cm = confusion_at(pos[i, c], neg[i, c], threshold)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "lesion": lesion.value,
                        "threshold": threshold,
                        "lesion_pixels": cm.tp + cm.fn,
                        "fov_pixels": cm.tp + cm.fp + cm.fn + cm.tn,
                        "tp": cm.tp,
                        "fp": cm.fp,
                        "fn": cm.fn,
                        "tn": cm.tn,
                        "dice": cm.dice,
                        "iou": cm.iou,
                        "sensitivity": cm.sensitivity,
                        "specificity": cm.specificity,
                        "aupr": average_precision(pos[i, c], neg[i, c]),
                        "roc_auc": roc_auc(pos[i, c], neg[i, c]),
                        "max_prob": max_prob[i, c],
                    }
                )
        return rows

    def summary_rows(self, thresholds: Mapping[Lesion, float] | None = None) -> list[dict]:
        """One row per lesion: pooled and mean-per-image metrics plus image-level detection AUROC."""
        thresholds = thresholds or {}
        pos, neg, valid, max_prob = self.arrays()
        per_image = self.per_image_rows(thresholds)
        rows = []
        for c, lesion in enumerate(self.lesions):
            images = valid[:, c]
            if not images.any():
                continue
            p, n = pos[images, c].sum(0), neg[images, c].sum(0)
            threshold = thresholds.get(lesion, 0.5)
            cm = confusion_at(p, n, threshold)
            mine = [r for r in per_image if r["lesion"] == lesion.value]
            present = pos[images, c].sum(1) > 0
            rows.append(
                {
                    "lesion": lesion.value,
                    "threshold": threshold,
                    "n_images": int(images.sum()),
                    "n_images_with_lesion": int(present.sum()),
                    "aupr": average_precision(p, n),
                    "roc_auc": roc_auc(p, n),
                    "dice": cm.dice,
                    "iou": cm.iou,
                    "sensitivity": cm.sensitivity,
                    "specificity": cm.specificity,
                    "pixel_accuracy": cm.accuracy,
                    "dice_mean_image": _nanmean([r["dice"] for r in mine]),
                    "aupr_mean_image": _nanmean([r["aupr"] for r in mine]),
                    "image_auroc": _image_auroc(present, max_prob[images, c]),
                }
            )
        return rows

    def mean_aupr(self) -> float:
        """Mean pooled AUPR over lesions with at least one positive pixel (checkpoint criterion)."""
        values = [row["aupr"] for row in self.summary_rows()]
        return _nanmean(values)


def _nanmean(values: Sequence[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return float(np.mean(finite)) if finite else math.nan


def _image_auroc(present: np.ndarray, scores: np.ndarray) -> float:
    if present.all() or not present.any():
        return math.nan
    return float(roc_auc_score(present, scores))
