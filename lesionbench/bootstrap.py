"""Bootstrap confidence intervals for the result tables.

Level 1 (scripts/bootstrap_results.py): for every result folder ``<run>/<eval-dir>/<test>_test`` every summary
metric of every lesion (``METRICS``) is recomputed on B resamples of the test images, drawn with replacement.
The resamples of a test set are the same for every run (:func:`image_weights` depends only on the test set,
the number of images, B and the seed), so differences between models are paired. Each folder is checked
first: the metrics recomputed from ``histograms.npz`` with every image drawn once must equal its
``summary.csv``.

Level 2 (:class:`BootstrapSet`, used by scripts/make_latex_tables.py ``--ci`` and the analyses): a mean over
seeds is bootstrapped by also resampling the seeds of each (model, training set) with replacement, so an
interval covers both the test images and the training runs. The seed draws are fixed per (model, training set,
seeds), so every table cell of one model uses the same draws.
"""

from __future__ import annotations

import csv
import math
import zlib
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path

import numpy as np

from lesionbench.metrics import METRIC_VERSION, LogitGrid, average_precision
from lesionbench.stats import (
    bootstrap_confusion,
    bootstrap_curves,
    bootstrap_image_auroc,
    bootstrap_nanmean,
    resample_counts,
    resampled_seed_mean,
    seed_draws,
)

#: Every metric of the result tables (summary.csv columns); pixel accuracy is not in any table.
METRICS = (
    "aupr", "roc_auc", "dice", "iou", "sensitivity", "specificity", "dice_mean_image", "aupr_mean_image",
    "image_auroc",
)  # fmt: skip
#: Largest accepted difference between a recomputed full-set metric and summary.csv.
TOLERANCE = 1e-9
#: (model, training set, test set, seed, lesion, metric)
Key = tuple[str, str, str, str, str, str]
KEY_FIELDS = ("model", "train", "test", "seed", "lesion", "metric")


def _stable_rng(seed: int, *labels: str) -> np.random.Generator:
    """A generator fixed by ``seed`` and ``labels`` (crc32, unlike ``hash``, is the same in every process)."""
    return np.random.default_rng([seed, *(zlib.crc32(label.encode()) for label in labels)])


def image_weights(test: str, n_images: int, n_resamples: int, seed: int) -> np.ndarray:
    """``[n_resamples, n_images]`` draw counts of the test set's images, the same for every run."""
    return resample_counts(n_images, n_resamples, _stable_rng(seed, "images", test))


def model_name(run_name: str) -> str:
    """The model of a run name ``<model>__<training set>__s<seed>`` (as scripts/collect_results.py)."""
    return run_name.split("__")[0]


def _value(text: str) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= TOLERANCE


def sample_ids(folder: Path) -> list[str]:
    with np.load(Path(folder) / "histograms.npz", allow_pickle=False) as data:
        return [str(s) for s in data["sample_ids"]]


def folder_samples(folder: Path, weights: np.ndarray) -> dict[Key, tuple[float, np.ndarray]]:
    """``key -> (full-set value, samples [B])`` for every lesion of the folder's summary.csv and every metric
    of ``METRICS``; ``weights`` ``[B, n_images]`` follow the image order of its histograms.npz.

    Raises ValueError when a full-set value recomputed from the histograms differs from summary.csv."""
    folder = Path(folder)
    with (folder / "summary.csv").open(newline="") as file:
        summary = list(csv.DictReader(file))
    with np.load(folder / "histograms.npz", allow_pickle=False) as data:
        version = int(data["metric_version"]) if "metric_version" in data.files else 1
        if version != METRIC_VERSION:
            raise ValueError(f"{folder}: metric version {version} histograms; need {METRIC_VERSION}")
        grid = LogitGrid(float(data["grid_low"]), float(data["grid_width"]), int(data["grid_n_bins"]))
        names = [str(v) for v in data["lesions"]]
        pos, neg = data["pos"], data["neg"]
        valid, max_logit = np.asarray(data["valid"]).astype(bool), data["max_logit"]
    if weights.shape[1] != len(pos):
        raise ValueError(f"{folder}: {len(pos)} images, weights for {weights.shape[1]}")
    all_weights = np.vstack([np.ones(len(pos)), weights])  # row 0: the full test set
    out: dict[Key, tuple[float, np.ndarray]] = {}
    for row in summary:
        lesion = row["lesion"]
        c = names.index(lesion)
        images = valid[:, c]
        p, n, w = pos[images, c], neg[images, c], all_weights[:, images]
        values = dict(zip(("aupr", "roc_auc"), bootstrap_curves(w, p, n), strict=True))
        k = grid.bin_of(float(row["threshold_logit"]))
        tp, fp = p[:, k:].sum(1), n[:, k:].sum(1)
        fn, tn = p.sum(1) - tp, n.sum(1) - fp
        values.update(bootstrap_confusion(w, np.stack([tp, fp, fn, tn], 1)))
        with np.errstate(invalid="ignore", divide="ignore"):
            dice_image = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
        values["dice_mean_image"] = bootstrap_nanmean(w, dice_image)
        aupr_image = [average_precision(p[i], n[i]) for i in range(len(p))]
        values["aupr_mean_image"] = bootstrap_nanmean(w, aupr_image)
        values["image_auroc"] = bootstrap_image_auroc(w, p.sum(1) > 0, max_logit[images, c])
        key = (model_name(row["run_name"]), row["train_datasets"], row["eval_dataset"], row["seed"], lesion)
        for metric in METRICS:
            full, expected = float(values[metric][0]), _value(row[metric])
            if not _same(full, expected):
                raise ValueError(
                    f"{folder} {lesion} {metric}: {full!r} recomputed from the histograms, {expected!r} in "
                    "summary.csv"
                )
            out[(*key, metric)] = (full, values[metric][1:])
    return out


def folder_job(job: tuple[Path, str, int, int]) -> dict[Key, tuple[float, np.ndarray]]:
    """:func:`folder_samples` of ``(folder, test set, number of resamples, seed)`` with the test set's
    resamples (:func:`image_weights`); importable, so a process pool can run it."""
    folder, test, n_resamples, seed = job
    return folder_samples(folder, image_weights(test, len(sample_ids(folder)), n_resamples, seed))


def save_samples(
    path: Path,
    entries: Mapping[Key, tuple[float, np.ndarray]],
    tests: Mapping[str, tuple[list[str], np.ndarray]],
    seed: int,
    source: str,
) -> None:
    """One samples file: the entries (``key -> (full-set value, samples)``, samples stored as float32) and,
    per test set, its image ids and draw counts."""
    keys = sorted(entries)
    n_resamples = {len(entries[key][1]) for key in keys} | {weights.shape[0] for _, weights in tests.values()}
    if len(n_resamples) != 1:
        raise ValueError(f"entries and weights hold different numbers of resamples {sorted(n_resamples)}")
    arrays = {
        f"key_{field}": np.array([key[i] for key in keys]) for i, field in enumerate(KEY_FIELDS)
    }
    arrays["point"] = np.array([entries[key][0] for key in keys], dtype=np.float64)
    arrays["samples"] = np.stack([entries[key][1] for key in keys]).astype(np.float32)
    arrays["tests"] = np.array(sorted(tests))
    for test, (ids, weights) in tests.items():
        arrays[f"ids_{test}"] = np.array(ids)
        arrays[f"weights_{test}"] = weights.astype(np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path, metric_version=METRIC_VERSION, seed=seed, n_resamples=n_resamples.pop(), source=source,
        created=date.today().isoformat(), **arrays,
    )  # fmt: skip


class BootstrapSet:
    """The samples of one or more files of scripts/bootstrap_results.py (e.g. the benchmark and an ablation
    folder). Files must share the number of resamples, the seed and, for every test set they share, the
    images and their draws; a key in two files is an error.

    ``two_level`` (default) resamples the seeds in :meth:`seed_mean`; False keeps them fixed (test-image
    uncertainty only)."""

    def __init__(self, paths: Iterable[Path], two_level: bool = True):
        self.paths = [Path(p) for p in paths]
        self.two_level = two_level
        self.index: dict[Key, tuple[int, int]] = {}
        self.points: list[np.ndarray] = []
        self.samples: list[np.ndarray] = []
        self.tests: dict[str, tuple[list[str], np.ndarray]] = {}
        meta = None
        for f, path in enumerate(self.paths):
            with np.load(path, allow_pickle=False) as data:
                this = (int(data["metric_version"]), int(data["seed"]), int(data["n_resamples"]))
                if this[0] != METRIC_VERSION:
                    raise SystemExit(f"{path}: metric version {this[0]}; need {METRIC_VERSION}")
                if meta is not None and this != meta:
                    raise SystemExit(
                        f"{path}: seed / resamples {this[1:]} differ from {self.paths[0]} {meta[1:]}"
                    )
                meta = this
                for test in (str(t) for t in data["tests"]):
                    ids, weights = [str(s) for s in data[f"ids_{test}"]], data[f"weights_{test}"]
                    if test in self.tests:
                        old_ids, old_weights = self.tests[test]
                        if ids != old_ids or not np.array_equal(weights, old_weights):
                            raise SystemExit(
                                f"{path}: the {test} images or their resamples differ between files"
                            )
                    self.tests[test] = (ids, weights)
                columns = [[str(v) for v in data[f"key_{field}"]] for field in KEY_FIELDS]
                for i, key in enumerate(zip(*columns, strict=True)):
                    if key in self.index:
                        raise SystemExit(f"{path}: {key} is also in {self.paths[self.index[key][0]]}")
                    self.index[key] = (f, i)
                self.points.append(data["point"])
                self.samples.append(data["samples"])
        if meta is None:
            raise SystemExit("no bootstrap samples files given")
        self.seed, self.n_resamples = meta[1], meta[2]

    def _locate(self, key: Key) -> tuple[int, int]:
        try:
            return self.index[key]
        except KeyError:
            fields = ", ".join(f"{name}={value}" for name, value in zip(KEY_FIELDS, key, strict=True))
            raise SystemExit(
                f"no bootstrap samples for {fields} in {', '.join(map(str, self.paths))} (rerun "
                "scripts/bootstrap_results.py after collecting new results?)"
            ) from None

    def point(self, *key: str) -> float:
        f, i = self._locate(key)
        return float(self.points[f][i])

    def run(self, *key: str) -> np.ndarray:
        """Samples ``[B]`` (float64) of one (model, training set, test set, seed, lesion, metric)."""
        f, i = self._locate(key)
        return self.samples[f][i].astype(np.float64)

    def draws(self, model: str, train: str, seeds: Iterable[str]) -> np.ndarray:
        """``[B, n_seeds]`` seed indices of (model, training set), fixed by the seeds and the file seed."""
        seeds = list(seeds)
        rng = _stable_rng(self.seed, "seeds", model, train, ",".join(seeds))
        return seed_draws(len(seeds), self.n_resamples, rng)

    def seed_mean(self, model: str, train: str, per_seed: Mapping[str, np.ndarray]) -> np.ndarray:
        """Samples of the mean over seeds of one statistic (``seed -> samples [B]``): with ``two_level`` the
        seeds are resampled as well (:meth:`draws`), otherwise each image resample averages all seeds."""
        seeds = sorted(per_seed, key=int)
        stacked = np.stack([per_seed[seed] for seed in seeds])
        if not self.two_level:
            return stacked.mean(0)
        return resampled_seed_mean(stacked, self.draws(model, train, seeds))
