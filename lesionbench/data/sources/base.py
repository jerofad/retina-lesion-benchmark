"""Base class and filesystem helpers shared by all dataset sources.

A *source* knows one public dataset's on-disk layout and turns it into a list of
:class:`SampleRecord`. It is the only place where dataset-specific folder names,
file suffixes and split conventions appear.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Mapping
from fnmatch import fnmatch
from pathlib import Path
from typing import ClassVar

from lesionbench.data.lesions import Lesion
from lesionbench.data.records import SampleRecord, Split
from lesionbench.data.splits import SplitPolicy

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"})

# Folders added by archive tools that must never be mistaken for dataset content.
_IGNORED_DIRS = frozenset({"__MACOSX"})


class DatasetNotFoundError(FileNotFoundError):
    """Raised when a dataset folder is missing or does not match the expected layout."""


class DatasetSource(ABC):
    """Indexes one raw dataset located at ``<data_root>/<dirname>``."""

    #: Registry key, used in sample ids, manifests and configs.
    name: ClassVar[str]
    #: Sub-folder of the data root, as created by ``scripts/download_datasets.sh``.
    dirname: ClassVar[str]
    #: Lesion types annotated by the dataset's protocol.
    lesions: ClassVar[frozenset[Lesion]]

    def __init__(self, split_policy: SplitPolicy | None = None) -> None:
        self.split_policy = split_policy or SplitPolicy()

    def index(self, data_root: Path | str) -> list[SampleRecord]:
        """Return the dataset's records, sorted by id, with paths relative to ``data_root``."""
        data_root = Path(data_root).absolute()
        root = data_root / self.dirname
        if not root.is_dir():
            raise DatasetNotFoundError(f"{self.name}: folder {root} not found (see docs/DATASETS.md)")

        records = sorted(self._index(root), key=lambda r: r.sample_id)
        if not records:
            raise DatasetNotFoundError(f"{self.name}: no images under {root} (see docs/DATASETS.md)")
        duplicates = [sid for sid, n in Counter(r.sample_id for r in records).items() if n > 1]
        if duplicates:
            raise ValueError(f"{self.name}: duplicate sample ids, e.g. {duplicates[:3]}")
        return [record.relative_to(data_root) for record in records]

    @abstractmethod
    def _index(self, root: Path) -> Iterable[SampleRecord]:
        """Yield records with absolute paths for the dataset rooted at ``root``."""

    def _record(
        self,
        key: str,
        split: Split,
        image: Path,
        masks: Mapping[Lesion, Path],
        *,
        annotated: frozenset[Lesion] | None = None,
        **kwargs,
    ) -> SampleRecord:
        return SampleRecord(
            sample_id=f"{self.name}/{key}",
            dataset=self.name,
            split=split,
            image=image,
            annotated=self.lesions if annotated is None else annotated,
            masks=dict(masks),
            **kwargs,
        )


def find_dir(root: Path, pattern: str) -> Path:
    """Return the single directory at or below ``root`` whose name matches ``pattern``.

    Searching recursively makes sources indifferent to the wrapper folders that
    different archive versions and mirrors add around the actual data.
    """
    candidates = [root, *root.rglob(pattern)]
    matches = [
        path
        for path in candidates
        if path.is_dir() and fnmatch(path.name, pattern) and not _IGNORED_DIRS & set(path.parts)
    ]
    if not matches:
        raise DatasetNotFoundError(f"No folder matching '{pattern}' under {root}")
    if len(matches) > 1:
        listing = "\n  ".join(str(m) for m in matches)
        raise DatasetNotFoundError(f"Several folders match '{pattern}' under {root}:\n  {listing}")
    return matches[0]


def list_images(directory: Path, recursive: bool = False) -> list[Path]:
    """Return image files in ``directory``, sorted, skipping hidden and non-image files."""
    paths = directory.rglob("*") if recursive else directory.iterdir()
    return sorted(
        path
        for path in paths
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and not path.name.startswith(".")
        and not _IGNORED_DIRS & set(path.parts)
    )


def index_by_stem(directory: Path, strip_suffix: str = "") -> dict[str, Path]:
    """Map image stems (minus an optional suffix such as ``"_EX"``) to paths, recursively."""
    index = {}
    for path in list_images(directory, recursive=True):
        stem = path.stem
        if strip_suffix and stem.endswith(strip_suffix):
            stem = stem[: -len(strip_suffix)]
        index[stem] = path
    return index
