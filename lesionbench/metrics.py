"""Per-lesion segmentation metrics computed inside the field of view.

Predicted **logits** are quantised into equal-width bins on a fixed logit grid (:class:`LogitGrid`, by
default 0.01 wide from -50 to 50; logits outside the grid fall in the end bins), and for every image and
lesion we keep two histograms: logits of lesion pixels and of background pixels (FOV only). From these
histograms everything is exact up to the 0.01 logit resolution (ties within a bin bias AUPR down by
roughly 0.1 x the bin width relative to the logit spread; about -0.001 for logits spread with sd 1.5):

- AUPR (average precision, sklearn's step definition) and ROC-AUC, pooled over a dataset or per image
- confusion counts, Dice, IoU, sensitivity, specificity at any threshold on the grid
- the validation threshold that maximises pooled Dice

Why logits: equal-width *probability* bins (metric version 1: 1000 bins on [0, 1]) put every pixel with
p < 0.001 into one bin and every pixel with p >= 0.999 into another, so the ranking inside those bins was
lost. A model whose probabilities for a lesion all fall below 0.001 then scored AUPR = prevalence and
ROC-AUC = 0.5 however well it ranked the pixels. The sigmoid is monotone, so ranking by logit is ranking
by probability, without the squashing at both ends.

Histograms are small (``2 x n_bins`` integers per image and lesion) and additive, so pooled metrics over
any subset of images (bootstrap resamples, quality strata, ...) need no second inference pass.

Conventions:

- Thresholds are logits on the grid edges (``grid.edge(k)``). A pixel is positive at threshold
  ``edge(k)`` when its bin index is ``>= k``, i.e. its logit is ``>= edge(k)`` (up to float rounding of
  logits that fall exactly on an edge). Result tables report both the logit and its probability.
- Channels where ``valid`` is False are skipped entirely (unknown, not negative).
- Per-image Dice/IoU are NaN when both target and prediction are empty; per-image AUPR is NaN when
  the image has no lesion pixels. Means over images ignore NaNs.
- Image-level detection AUROC ranks images by their maximum logit inside the FOV (a maximum probability
  ties at 1.0 once logits pass ~17 in float32).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from lesionbench.data.lesions import Lesion

#: Version of the metric definition, written into every result file. 1 = probabilities in 1000
#: equal-width bins (results before 2026-11-18); 2 = logits on :class:`LogitGrid`.
METRIC_VERSION = 2


@dataclass(frozen=True)
class LogitGrid:
    """Equal-width bins on the logit axis.

    Bin ``k`` holds logits in ``[low + k * width, low + (k + 1) * width)``; logits below ``low`` fall in
    bin 0 and logits at or above ``high`` in the last bin.
    """

    low: float = -50.0
    width: float = 0.01
    n_bins: int = 10000

    @property
    def high(self) -> float:
        return self.low + self.n_bins * self.width

    def index(self, logits: torch.Tensor) -> torch.Tensor:
        """Bin index of every logit (float tensor without NaNs)."""
        return ((logits - self.low) / self.width).floor_().clamp_(0, self.n_bins - 1).long()

    def edge(self, k: int) -> float:
        """Logit at the lower edge of bin ``k`` (``k = n_bins`` is the upper end of the grid)."""
        return self.low + k * self.width

    def bin_of(self, threshold: float) -> int:
        """First bin counted positive at a logit ``threshold``; the inverse of :meth:`edge` on the grid."""
        return int(np.clip(round((threshold - self.low) / self.width), 0, self.n_bins))


DEFAULT_GRID = LogitGrid()

#: Threshold used for a lesion without a selected one (logit 0 = probability 0.5).
NEUTRAL_THRESHOLD = 0.0


def probability(logit: float) -> float:
    """Sigmoid of one logit as a Python float (no overflow warnings for extreme values)."""
    return float(expit(logit))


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


def confusion_at_bin(pos: np.ndarray, neg: np.ndarray, k: int) -> Confusion:
    """Confusion counts when bins ``k..n_bins-1`` are predicted positive."""
    tp, fp = int(pos[k:].sum()), int(neg[k:].sum())
    return Confusion(tp=tp, fp=fp, fn=int(pos.sum()) - tp, tn=int(neg.sum()) - fp)


def best_dice_bin(pos: np.ndarray, neg: np.ndarray) -> tuple[int | None, float]:
    """First positive bin ``k`` (1..n_bins-1; 0 would be "everything positive") that maximises Dice.

    Returns ``(None, nan)`` without any lesion pixel: Dice is 0 at every threshold there, and the argmax
    would pick the lowest one (almost everything positive).
    """
    n_bins = len(pos)
    if pos.sum() == 0:
        return None, math.nan
    tp_desc, fp_desc = _descending_cumulative(pos, neg)
    # Index k (1..n_bins-1) means "bins k..n-1 are positive": tp = tp_desc[n_bins - 1 - k].
    k = np.arange(1, n_bins)
    tp, fp = tp_desc[n_bins - 1 - k], fp_desc[n_bins - 1 - k]
    fn = pos.sum() - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        dice = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    if np.all(np.isnan(dice)):
        return None, math.nan
    best = int(np.nanargmax(dice))
    return int(k[best]), float(dice[best])


# ---------------------------------------------------------------------------------------------
# Accumulating histograms over a dataset
# ---------------------------------------------------------------------------------------------


@dataclass
class HistogramStore:
    """Per-image, per-lesion histograms of FOV pixel logits."""

    lesions: tuple[Lesion, ...]
    grid: LogitGrid = DEFAULT_GRID
    sample_ids: list[str] = field(default_factory=list)
    pos: list[np.ndarray] = field(default_factory=list)  # each [C, n_bins]
    neg: list[np.ndarray] = field(default_factory=list)
    valid: list[np.ndarray] = field(default_factory=list)  # each [C] bool
    max_logit: list[np.ndarray] = field(default_factory=list)  # each [C], max logit inside FOV

    @torch.no_grad()
    def update(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
        fov: torch.Tensor,
        sample_ids: Sequence[str],
    ) -> None:
        """Add a batch: ``logits``/``target`` ``[B, C, H, W]``, ``valid`` ``[B, C]``, ``fov``
        ``[B, 1, H, W]``."""
        logits, target = logits.detach().float().cpu(), target.detach().cpu() > 0.5
        if torch.isnan(logits).any():
            raise FloatingPointError(f"NaN logits in the batch of {list(sample_ids)}")
        valid, fov = valid.detach().cpu().bool(), fov.detach().cpu().bool()
        bins = self.grid.index(logits)
        channels, n_bins = len(self.lesions), self.grid.n_bins
        for b, sample_id in enumerate(sample_ids):
            inside = fov[b, 0]
            pos = np.zeros((channels, n_bins), dtype=np.int32)  # <= H*W per bin; sums upcast to int64
            neg = np.zeros((channels, n_bins), dtype=np.int32)
            max_logit = np.full(channels, np.nan)
            for c in range(channels):
                if not valid[b, c]:
                    continue
                idx, lesion = bins[b, c][inside], target[b, c][inside]
                pos[c] = torch.bincount(idx[lesion], minlength=n_bins).numpy()
                neg[c] = torch.bincount(idx[~lesion], minlength=n_bins).numpy()
                max_logit[c] = float(logits[b, c][inside].max()) if inside.any() else math.nan
            self.sample_ids.append(sample_id)
            self.pos.append(pos)
            self.neg.append(neg)
            self.valid.append(valid[b].numpy().copy())
            self.max_logit.append(max_logit)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``pos``, ``neg`` ``[N, C, n_bins]``, ``valid`` ``[N, C]``, ``max_logit`` ``[N, C]``."""
        if not self.sample_ids:
            raise ValueError("No images accumulated")
        return np.stack(self.pos), np.stack(self.neg), np.stack(self.valid), np.stack(self.max_logit)

    def save(self, path: Path | str) -> None:
        pos, neg, valid, max_logit = self.arrays()
        np.savez_compressed(
            path,
            metric_version=METRIC_VERSION,
            score="logit",
            grid_low=self.grid.low,
            grid_width=self.grid.width,
            grid_n_bins=self.grid.n_bins,
            sample_ids=np.array(self.sample_ids),
            lesions=np.array([lesion.value for lesion in self.lesions]),
            pos=pos.astype(np.int32),
            neg=neg.astype(np.int32),
            valid=valid,
            max_logit=max_logit,
        )

    @classmethod
    def load(cls, path: Path | str) -> HistogramStore:
        data = np.load(path)
        version = int(data["metric_version"]) if "metric_version" in data.files else 1
        if version != METRIC_VERSION:
            raise ValueError(
                f"{path} holds metric version {version} histograms (version 1 = probabilities in 1000 "
                f"equal-width bins); re-evaluate the checkpoint to get version {METRIC_VERSION}"
            )
        grid = LogitGrid(float(data["grid_low"]), float(data["grid_width"]), int(data["grid_n_bins"]))
        store = cls(tuple(Lesion(v) for v in data["lesions"]), grid=grid)
        store.sample_ids = [str(s) for s in data["sample_ids"]]
        store.pos = list(data["pos"])
        store.neg = list(data["neg"])
        store.valid = list(data["valid"])
        store.max_logit = list(data["max_logit"])
        return store

    # -- results --------------------------------------------------------------------------------

    def select_thresholds(self) -> dict[Lesion, float]:
        """Per-lesion logit threshold maximising pooled Dice (call on the validation set).

        Lesions without any lesion pixel get :data:`NEUTRAL_THRESHOLD`.
        """
        pos, neg, valid, _ = self.arrays()
        thresholds = {}
        for c, lesion in enumerate(self.lesions):
            rows = valid[:, c]
            k, _ = best_dice_bin(pos[rows, c].sum(0), neg[rows, c].sum(0))
            thresholds[lesion] = NEUTRAL_THRESHOLD if k is None else self.grid.edge(k)
        return thresholds

    def median_max_probability(self) -> dict[Lesion, float]:
        """Per lesion: median over images that contain it of the maximum probability inside the FOV.

        Below ~0.001 the lesion is silent: the model scores it near zero even where it is present.
        """
        pos, _, valid, max_logit = self.arrays()
        result = {}
        for c, lesion in enumerate(self.lesions):
            present = valid[:, c] & (pos[:, c].sum(1) > 0)
            result[lesion] = float(expit(np.median(max_logit[present, c]))) if present.any() else math.nan
        return result

    def per_image_rows(self, thresholds: Mapping[Lesion, float] | None = None) -> list[dict]:
        """One tidy row per (image, valid lesion); ``thresholds`` are logits."""
        thresholds = thresholds or {}
        pos, neg, valid, max_logit = self.arrays()
        rows = []
        for i, sample_id in enumerate(self.sample_ids):
            for c, lesion in enumerate(self.lesions):
                if not valid[i, c]:
                    continue
                threshold = thresholds.get(lesion, NEUTRAL_THRESHOLD)
                cm = confusion_at_bin(pos[i, c], neg[i, c], self.grid.bin_of(threshold))
                rows.append(
                    {
                        "sample_id": sample_id,
                        "lesion": lesion.value,
                        "threshold": probability(threshold),
                        "threshold_logit": threshold,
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
                        "max_prob": probability(max_logit[i, c]),
                        "max_logit": max_logit[i, c],
                    }
                )
        return rows

    def summary_rows(self, thresholds: Mapping[Lesion, float] | None = None) -> list[dict]:
        """One row per lesion: pooled and mean-per-image metrics plus image-level detection AUROC."""
        thresholds = thresholds or {}
        pos, neg, valid, max_logit = self.arrays()
        per_image = self.per_image_rows(thresholds)
        rows = []
        for c, lesion in enumerate(self.lesions):
            images = valid[:, c]
            if not images.any():
                continue
            p, n = pos[images, c].sum(0), neg[images, c].sum(0)
            threshold = thresholds.get(lesion, NEUTRAL_THRESHOLD)
            cm = confusion_at_bin(p, n, self.grid.bin_of(threshold))
            mine = [r for r in per_image if r["lesion"] == lesion.value]
            present = pos[images, c].sum(1) > 0
            rows.append(
                {
                    "lesion": lesion.value,
                    "threshold": probability(threshold),
                    "threshold_logit": threshold,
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
                    "image_auroc": _image_auroc(present, max_logit[images, c]),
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
    # A float16 logit can overflow to +-inf; sklearn rejects infinities, and clipping keeps the order.
    return float(roc_auc_score(present, np.clip(scores, -1e30, 1e30)))
