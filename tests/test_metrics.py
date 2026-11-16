from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from lesionbench.data.lesions import Lesion
from lesionbench.metrics import (
    HistogramStore,
    average_precision,
    best_dice_threshold,
    confusion_at,
    roc_auc,
)

N_BINS = 100
LESIONS = (Lesion.MA, Lesion.EX)


def quantised_sample(seed=0, n=5000):
    """Scores already on bin centres, so histogram metrics must equal sklearn exactly."""
    rng = np.random.default_rng(seed)
    labels = rng.random(n) < 0.1
    scores = np.clip(rng.normal(0.3 + 0.3 * labels, 0.2), 0, 0.999)
    scores = (np.floor(scores * N_BINS) + 0.5) / N_BINS
    bins = np.floor(scores * N_BINS).astype(int)
    pos = np.bincount(bins[labels], minlength=N_BINS)
    neg = np.bincount(bins[~labels], minlength=N_BINS)
    return labels, scores, pos, neg


def test_average_precision_matches_sklearn():
    labels, scores, pos, neg = quantised_sample()
    assert average_precision(pos, neg) == pytest.approx(average_precision_score(labels, scores), abs=1e-9)


def test_roc_auc_matches_sklearn():
    labels, scores, pos, neg = quantised_sample(1)
    assert roc_auc(pos, neg) == pytest.approx(roc_auc_score(labels, scores), abs=1e-9)


@pytest.mark.parametrize("threshold", [0.2, 0.45, 0.7])
def test_confusion_and_dice_match_sklearn(threshold):
    labels, scores, pos, neg = quantised_sample(2)
    cm = confusion_at(pos, neg, threshold)
    pred = scores >= threshold
    assert cm.tp == np.sum(pred & labels) and cm.fp == np.sum(pred & ~labels)
    assert cm.dice == pytest.approx(f1_score(labels, pred))


def test_best_threshold_is_the_argmax_of_dice():
    labels, scores, pos, neg = quantised_sample(3)
    threshold, dice = best_dice_threshold(pos, neg)
    grid = np.arange(1, N_BINS) / N_BINS
    brute = [f1_score(labels, scores >= t) for t in grid]
    assert dice == pytest.approx(max(brute))
    assert f1_score(labels, scores >= threshold) == pytest.approx(max(brute))


def test_best_threshold_without_lesion_pixels_is_neutral():
    # Dice is 0 everywhere; the argmax used to return the lowest bin (threshold 0.001).
    neg = np.random.default_rng(0).integers(0, 50, 100)
    threshold, dice = best_dice_threshold(np.zeros(100, dtype=np.int64), neg)
    assert threshold == 0.5 and math.isnan(dice)


def test_undefined_metrics_are_nan():
    empty = np.zeros(N_BINS, dtype=int)
    neg = np.ones(N_BINS, dtype=int)
    assert math.isnan(average_precision(empty, neg))
    assert math.isnan(roc_auc(empty, neg))
    assert math.isnan(confusion_at(empty, np.zeros(N_BINS, dtype=int), 0.5).dice)


def make_store():
    """Two 4x4 images; image 1 does not annotate EX and has an off-FOV corner."""
    g = torch.Generator().manual_seed(0)
    prob = torch.rand(2, 2, 4, 4, generator=g)
    target = (torch.rand(2, 2, 4, 4, generator=g) > 0.6).float()
    valid = torch.tensor([[True, True], [True, False]])
    fov = torch.ones(2, 1, 4, 4, dtype=torch.bool)
    fov[1, 0, 0, 0] = False
    store = HistogramStore(LESIONS, n_bins=N_BINS)
    store.update(prob, target, valid, fov, ["a", "b"])
    return store, prob, target, valid, fov


def test_store_pools_only_valid_fov_pixels():
    store, prob, target, valid, fov = make_store()
    pos, neg, _, _ = store.arrays()
    assert pos[1, 1].sum() == 0 and neg[1, 1].sum() == 0  # EX not annotated on image b
    assert pos[1, 0].sum() + neg[1, 0].sum() == 15  # one pixel outside FOV
    summary = {row["lesion"]: row for row in store.summary_rows()}
    assert summary["EX"]["n_images"] == 1 and summary["MA"]["n_images"] == 2
    # Pooled MA AUPR equals sklearn on the quantised FOV pixels of both images.
    inside = fov[:, 0]
    scores = ((prob[:, 0] * N_BINS).floor()[inside]).numpy()
    labels = target[:, 0][inside].numpy() > 0.5
    assert summary["MA"]["aupr"] == pytest.approx(average_precision_score(labels, scores))


def test_store_rows_and_round_trip(tmp_path):
    store, *_ = make_store()
    rows = store.per_image_rows({Lesion.MA: 0.3})
    assert [(r["sample_id"], r["lesion"]) for r in rows] == [("a", "MA"), ("a", "EX"), ("b", "MA")]
    assert rows[0]["threshold"] == 0.3
    store.save(tmp_path / "h.npz")
    loaded = HistogramStore.load(tmp_path / "h.npz")
    assert loaded.sample_ids == store.sample_ids and loaded.lesions == store.lesions
    assert loaded.summary_rows() == store.summary_rows()
