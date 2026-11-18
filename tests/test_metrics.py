from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from lesionbench.data.lesions import Lesion
from lesionbench.metrics import (
    DEFAULT_GRID,
    METRIC_VERSION,
    NEUTRAL_THRESHOLD,
    HistogramStore,
    LogitGrid,
    average_precision,
    best_dice_bin,
    confusion_at_bin,
    roc_auc,
)

GRID = LogitGrid(low=-5.0, width=0.1, n_bins=100)  # small grid for exact comparisons
LESIONS = (Lesion.MA, Lesion.EX)


def gridded_sample(seed=0, n=5000):
    """Logits snapped to bin centres of GRID, so histogram metrics must equal sklearn exactly."""
    rng = np.random.default_rng(seed)
    labels = rng.random(n) < 0.1
    logits = rng.normal(-1.0 + 1.5 * labels, 1.2)
    bins = GRID.index(torch.from_numpy(logits)).numpy()
    centres = GRID.low + (bins + 0.5) * GRID.width
    pos = np.bincount(bins[labels], minlength=GRID.n_bins)
    neg = np.bincount(bins[~labels], minlength=GRID.n_bins)
    return labels, centres, bins, pos, neg


def test_average_precision_matches_sklearn():
    labels, scores, _, pos, neg = gridded_sample()
    assert average_precision(pos, neg) == pytest.approx(average_precision_score(labels, scores), abs=1e-9)


def test_roc_auc_matches_sklearn():
    labels, scores, _, pos, neg = gridded_sample(1)
    assert roc_auc(pos, neg) == pytest.approx(roc_auc_score(labels, scores), abs=1e-9)


@pytest.mark.parametrize("k", [30, 50, 65])
def test_confusion_and_dice_match_sklearn(k):
    labels, scores, bins, pos, neg = gridded_sample(2)
    cm = confusion_at_bin(pos, neg, k)
    pred = bins >= k
    assert np.array_equal(pred, scores >= GRID.edge(k))  # "bin >= k" is "logit >= edge(k)"
    assert cm.tp == np.sum(pred & labels) and cm.fp == np.sum(pred & ~labels)
    assert cm.dice == pytest.approx(f1_score(labels, pred))


def test_best_dice_bin_is_the_argmax_of_dice():
    labels, _, bins, pos, neg = gridded_sample(3)
    k, dice = best_dice_bin(pos, neg)
    brute = [f1_score(labels, bins >= j) for j in range(1, GRID.n_bins)]
    assert dice == pytest.approx(max(brute))
    assert f1_score(labels, bins >= k) == pytest.approx(max(brute))


def test_best_dice_bin_without_lesion_pixels_is_none():
    # Dice is 0 everywhere; the argmax would return the lowest bin (almost everything positive).
    neg = np.random.default_rng(0).integers(0, 50, 100)
    k, dice = best_dice_bin(np.zeros(100, dtype=np.int64), neg)
    assert k is None and math.isnan(dice)


def test_undefined_metrics_are_nan():
    empty = np.zeros(GRID.n_bins, dtype=int)
    neg = np.ones(GRID.n_bins, dtype=int)
    assert math.isnan(average_precision(empty, neg))
    assert math.isnan(roc_auc(empty, neg))
    assert math.isnan(confusion_at_bin(empty, np.zeros(GRID.n_bins, dtype=int), 50).dice)


def test_grid_edges_and_clamping():
    grid = DEFAULT_GRID
    for k in (0, 1, 5000, grid.n_bins - 1, grid.n_bins):
        assert grid.bin_of(grid.edge(k)) == k
    assert grid.edge(grid.bin_of(0.0)) == 0.0  # logit 0 = probability 0.5 is on the grid
    logits = torch.tensor([-1e6, -math.inf, grid.low, -0.005, 0.0, 0.005, grid.high, math.inf])
    assert grid.index(logits).tolist() == [0, 0, 0, 4999, 5000, 5000, grid.n_bins - 1, grid.n_bins - 1]


# ---------------------------------------------------------------------------------------------
# The store on continuous logits (what the version 1 probability bins got wrong)
# ---------------------------------------------------------------------------------------------


def one_image_store(logits: np.ndarray, labels: np.ndarray, grid: LogitGrid = DEFAULT_GRID) -> HistogramStore:
    """All pixels in one image of one lesion (SE)."""
    shape = (1, 1, 1, logits.size)
    store = HistogramStore((Lesion.SE,), grid=grid)
    store.update(
        torch.from_numpy(logits.astype(np.float32)).reshape(shape),
        torch.from_numpy(labels.astype(np.float32)).reshape(shape),
        torch.tensor([[True]]),
        torch.ones(1, 1, 1, logits.size, dtype=torch.bool),
        ["img"],
    )
    return store


def version_1_aupr(logits: np.ndarray, labels: np.ndarray) -> float:
    """AUPR as metric version 1 computed it: probabilities in 1000 equal-width bins."""
    bins = np.clip((expit(logits.astype(np.float32)) * 1000).astype(int), 0, 999)
    pos, neg = np.bincount(bins[labels], minlength=1000), np.bincount(bins[~labels], minlength=1000)
    return average_precision(pos, neg)


@pytest.mark.parametrize("lesion_mean, background_mean", [(-11.0, -15.0), (20.0, 15.0), (0.5, -1.5)])
def test_store_matches_sklearn_on_continuous_logits(lesion_mean, background_mean):
    """Tiny (p < 0.001), saturated (p > 0.999) and ordinary probabilities alike."""
    rng = np.random.default_rng(0)
    labels = rng.random(200_000) < 0.01
    lesion = rng.normal(lesion_mean, 1.5, labels.size)
    background = rng.normal(background_mean, 1.5, labels.size)
    logits = np.where(labels, lesion, background)
    row = one_image_store(logits, labels).summary_rows()[0]
    exact_aupr = average_precision_score(labels, logits)
    assert row["aupr"] == pytest.approx(exact_aupr, abs=2e-3)
    assert row["roc_auc"] == pytest.approx(roc_auc_score(labels, logits), abs=1e-3)
    if lesion_mean != 0.5:  # the extreme cases: version 1 lost the ranking
        assert version_1_aupr(logits, labels) < exact_aupr - 0.3


def test_perfect_ranking_with_tiny_probabilities_is_perfect():
    rng = np.random.default_rng(1)
    labels = rng.random(50_000) < 0.02
    logits = np.where(labels, rng.uniform(-12, -10, labels.size), rng.uniform(-20, -14, labels.size))
    store = one_image_store(logits, labels)
    thresholds = store.select_thresholds()
    assert -14.0 <= thresholds[Lesion.SE] <= -12.0
    row = store.summary_rows(thresholds)[0]
    assert row["aupr"] == pytest.approx(1.0) and row["roc_auc"] == pytest.approx(1.0) and row["dice"] == 1.0
    assert row["threshold"] == pytest.approx(expit(row["threshold_logit"]))


def test_image_auroc_ranks_by_max_logit():
    # Four images whose maximum probability is 1.0 in float32 (logits 18-21); only 2 and 3 have the lesion.
    logits = torch.full((4, 1, 2, 2), -5.0)
    target = torch.zeros(4, 1, 2, 2)
    for i, top in enumerate((18.0, 19.0, 20.0, 21.0)):
        logits[i, 0, 0, 0] = top
        if i >= 2:
            target[i, 0, 0, 0] = 1
    assert torch.sigmoid(logits[:, 0, 0, 0]).eq(1.0).all()
    store = HistogramStore((Lesion.SE,))
    store.update(logits, target, torch.ones(4, 1, dtype=torch.bool), torch.ones(4, 1, 2, 2, dtype=torch.bool),
                 ["a", "b", "c", "d"])  # fmt: skip
    assert store.summary_rows()[0]["image_auroc"] == 1.0
    rows = store.per_image_rows()
    assert [r["max_logit"] for r in rows] == [18.0, 19.0, 20.0, 21.0]
    assert store.median_max_probability()[Lesion.SE] == pytest.approx(expit(20.5))


def test_nan_logits_raise():
    logits = torch.zeros(1, 1, 2, 2)
    logits[0, 0, 1, 1] = math.nan
    with pytest.raises(FloatingPointError, match="NaN"):
        HistogramStore((Lesion.SE,)).update(
            logits, torch.zeros(1, 1, 2, 2), torch.tensor([[True]]), torch.ones(1, 1, 2, 2, dtype=torch.bool),
            ["x"],
        )


def make_store():
    """Two 4x4 images; image 1 does not annotate EX and has an off-FOV corner."""
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 2, 4, 4, generator=g) * 2
    target = (torch.rand(2, 2, 4, 4, generator=g) > 0.6).float()
    valid = torch.tensor([[True, True], [True, False]])
    fov = torch.ones(2, 1, 4, 4, dtype=torch.bool)
    fov[1, 0, 0, 0] = False
    store = HistogramStore(LESIONS, grid=GRID)
    store.update(logits, target, valid, fov, ["a", "b"])
    return store, logits, target, valid, fov


def test_store_pools_only_valid_fov_pixels():
    store, logits, target, valid, fov = make_store()
    pos, neg, _, _ = store.arrays()
    assert pos[1, 1].sum() == 0 and neg[1, 1].sum() == 0  # EX not annotated on image b
    assert pos[1, 0].sum() + neg[1, 0].sum() == 15  # one pixel outside FOV
    summary = {row["lesion"]: row for row in store.summary_rows()}
    assert summary["EX"]["n_images"] == 1 and summary["MA"]["n_images"] == 2
    # Pooled MA AUPR equals sklearn on the binned FOV logits of both images.
    inside = fov[:, 0]
    scores = GRID.index(logits[:, 0])[inside].numpy()
    labels = target[:, 0][inside].numpy() > 0.5
    assert summary["MA"]["aupr"] == pytest.approx(average_precision_score(labels, scores))


def test_select_thresholds_is_neutral_without_lesion_pixels():
    store = one_image_store(np.linspace(-3, 3, 100), np.zeros(100, dtype=bool))
    assert store.select_thresholds() == {Lesion.SE: NEUTRAL_THRESHOLD}


def _same(a: list[dict], b: list[dict]) -> bool:
    """Row lists equal, NaN equal to NaN."""
    def norm(rows):
        nan = "nan"
        return [{k: nan if isinstance(v, float) and math.isnan(v) else v for k, v in r.items()} for r in rows]

    return norm(a) == norm(b)


def test_store_rows_and_round_trip(tmp_path):
    store, *_ = make_store()
    rows = store.per_image_rows({Lesion.MA: 0.3})
    assert [(r["sample_id"], r["lesion"]) for r in rows] == [("a", "MA"), ("a", "EX"), ("b", "MA")]
    assert rows[0]["threshold_logit"] == 0.3 and rows[0]["threshold"] == pytest.approx(expit(0.3))
    assert rows[1]["threshold_logit"] == NEUTRAL_THRESHOLD and rows[1]["threshold"] == 0.5
    store.save(tmp_path / "h.npz")
    assert int(np.load(tmp_path / "h.npz")["metric_version"]) == METRIC_VERSION
    loaded = HistogramStore.load(tmp_path / "h.npz")
    assert loaded.sample_ids == store.sample_ids and loaded.lesions == store.lesions and loaded.grid == GRID
    assert _same(loaded.summary_rows(), store.summary_rows())
    assert _same(loaded.per_image_rows({Lesion.MA: 0.3}), rows)


def test_version_1_histograms_are_refused(tmp_path):
    zeros = np.zeros((1, 1, 1000), dtype=np.int32)
    np.savez_compressed(tmp_path / "old.npz", sample_ids=np.array(["a"]), lesions=np.array(["SE"]), pos=zeros,
                        neg=zeros, valid=np.ones((1, 1), bool), max_prob=np.zeros((1, 1)))  # fmt: skip
    with pytest.raises(ValueError, match="metric version 1"):
        HistogramStore.load(tmp_path / "old.npz")
