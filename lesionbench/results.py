"""Result folders written by :func:`lesionbench.engine.evaluate_checkpoint`: atomic writing and one shared
completeness check (bug-review WP1 #12).

A result folder (``<run>/<eval-dir>/<dataset>_<split>[__<degradation>]``) holds ``summary.csv``,
``per_image.csv`` and ``histograms.npz``. They are written into ``<name>.partial/`` and swapped in only when
all three exist, so an interrupted evaluation never leaves new histograms beside an old summary.
:func:`folder_status` is the one test of whether a folder is complete and which metric version it holds;
scripts/evaluate_runs.py re-evaluates folders that fail it and scripts/collect_results.py skips and reports
them.
"""

from __future__ import annotations

import csv
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PARTIAL_SUFFIX = ".partial"
REPLACED_SUFFIX = ".replaced"
RESULT_FILES = ("summary.csv", "per_image.csv", "histograms.npz")


def is_result_folder_name(name: str) -> bool:
    """False for the temporary ``.partial`` / ``.replaced`` folders (dataset and tag names have no dot)."""
    return not name.endswith((PARTIAL_SUFFIX, REPLACED_SUFFIX))


def partial_folder(folder: Path) -> Path:
    return folder.with_name(folder.name + PARTIAL_SUFFIX)


def start_partial(folder: Path) -> Path:
    """An empty ``<folder>.partial/`` to write into (a leftover from an interrupted run is removed)."""
    partial = partial_folder(folder)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    return partial


def swap_in(partial: Path, folder: Path) -> None:
    """Replace ``folder`` (if any) by the finished ``partial`` folder."""
    missing = [name for name in RESULT_FILES if not (partial / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{partial} lacks {missing}; not swapping it in")
    old = folder.with_name(folder.name + REPLACED_SUFFIX)
    if old.exists():
        shutil.rmtree(old)
    if folder.exists():
        folder.rename(old)
    partial.rename(folder)
    if old.exists():
        shutil.rmtree(old)


@dataclass(frozen=True)
class FolderStatus:
    complete: bool
    metric_version: int | None = None
    reason: str = ""


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _version(row: dict) -> int:
    return int(row.get("metric_version") or 1)  # files of metric version 1 had no such column


def folder_status(folder: Path | str) -> FolderStatus:
    """Whether a result folder is complete and consistent, and its metric version.

    Complete means: the three files exist; ``summary.csv`` has one row per lesion; for each lesion the
    number of ``per_image.csv`` rows equals the summary's ``n_images``; the images of ``per_image.csv`` are
    exactly the histogram images with at least one valid lesion; and every file holds the same metric version.
    """
    folder = Path(folder)
    missing = [name for name in RESULT_FILES if not (folder / name).is_file()]
    if missing:
        return FolderStatus(False, None, f"missing {', '.join(missing)}")
    try:
        summary = _read_csv(folder / "summary.csv")
        per_image = _read_csv(folder / "per_image.csv")
        with np.load(folder / "histograms.npz", allow_pickle=False) as data:
            hist_ids = [str(s) for s in data["sample_ids"]]
            hist_valid = np.asarray(data["valid"]).astype(bool)
            hist_version = int(data["metric_version"]) if "metric_version" in data.files else 1
    except Exception as error:  # unreadable / truncated file
        return FolderStatus(False, None, f"unreadable: {type(error).__name__}: {error}")
    if not summary or not per_image:
        return FolderStatus(False, None, "empty summary.csv or per_image.csv")
    versions = {_version(r) for r in summary} | {_version(r) for r in per_image} | {hist_version}
    if len(versions) != 1:
        return FolderStatus(False, None, f"mixed metric versions {sorted(versions)}")
    version = versions.pop()
    lesions = Counter(r["lesion"] for r in summary)
    if any(n > 1 for n in lesions.values()):
        return FolderStatus(False, version, "a lesion appears twice in summary.csv")
    per_lesion = Counter(r["lesion"] for r in per_image)
    if set(per_lesion) != set(lesions):
        return FolderStatus(False, version, "summary.csv and per_image.csv cover different lesions")
    for row in summary:
        if "n_images" in row and int(row["n_images"]) != per_lesion[row["lesion"]]:
            rows = per_lesion[row["lesion"]]
            return FolderStatus(False, version, f"{row['lesion']}: n_images {row['n_images']} != {rows} rows")
    with_valid = {s for s, v in zip(hist_ids, hist_valid, strict=True) if v.any()}
    if {r["sample_id"] for r in per_image} != with_valid:
        return FolderStatus(False, version, "per_image.csv and histograms.npz hold different images")
    return FolderStatus(True, version)
