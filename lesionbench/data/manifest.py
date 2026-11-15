"""CSV manifests: the frozen, versioned index of every dataset and its splits.

Manifests are built once from the raw data (``scripts/build_manifests.py``) and
committed, so every experiment and every collaborator uses identical splits. Paths
are stored relative to the data root, which keeps manifests portable across machines.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from lesionbench.data.lesions import Lesion, parse_lesions
from lesionbench.data.records import SampleRecord, Split

_LIST_SEPARATOR = ";"
_MASK_COLUMNS = {lesion: f"mask_{lesion.value}" for lesion in Lesion}
FIELDNAMES = (
    "sample_id",
    "dataset",
    "split",
    "image",
    "annotated",
    "mask_threshold",
    "grade",
    *_MASK_COLUMNS.values(),
)


def write_manifest(records: Iterable[SampleRecord], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(_to_row(record) for record in records)


def read_manifest(path: Path | str) -> list[SampleRecord]:
    with Path(path).open(newline="") as file:
        return [_from_row(row) for row in csv.DictReader(file)]


def load_records(
    manifest_dir: Path | str,
    datasets: Iterable[str],
    splits: Iterable[Split | str] | None = None,
) -> list[SampleRecord]:
    """Read ``<manifest_dir>/<dataset>.csv`` for each dataset, keeping only ``splits``."""
    wanted = None if splits is None else {Split(split) for split in splits}
    return [
        record
        for dataset in datasets
        for record in read_manifest(Path(manifest_dir) / f"{dataset}.csv")
        if wanted is None or record.split in wanted
    ]


def _to_row(record: SampleRecord) -> dict[str, str]:
    row = {
        "sample_id": record.sample_id,
        "dataset": record.dataset,
        "split": record.split.value,
        "image": record.image.as_posix(),
        "annotated": _LIST_SEPARATOR.join(lesion.value for lesion in parse_lesions(record.annotated)),
        "mask_threshold": str(record.mask_threshold),
        "grade": "" if record.grade is None else str(record.grade),
    }
    for lesion, column in _MASK_COLUMNS.items():
        mask = record.masks.get(lesion)
        row[column] = mask.as_posix() if mask else ""
    return row


def _from_row(row: dict[str, str]) -> SampleRecord:
    annotated = row["annotated"].split(_LIST_SEPARATOR) if row["annotated"] else []
    return SampleRecord(
        sample_id=row["sample_id"],
        dataset=row["dataset"],
        split=Split(row["split"]),
        image=Path(row["image"]),
        annotated=frozenset(parse_lesions(annotated)),
        masks={lesion: Path(row[col]) for lesion, col in _MASK_COLUMNS.items() if row[col]},
        mask_threshold=int(row["mask_threshold"]),
        grade=int(row["grade"]) if row["grade"] else None,
    )
