"""Dataset-agnostic description of one annotated fundus image."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

from lesionbench.data.lesions import Lesion


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


@dataclass(frozen=True)
class SampleRecord:
    """One fundus image and its lesion annotations, as indexed from a raw dataset.

    Attributes:
        sample_id: Identifier unique across the benchmark, ``"<dataset>/<image key>"``.
        dataset: Registry name of the source dataset, e.g. ``"idrid"``.
        split: Partition the image belongs to.
        image: Path to the fundus image.
        annotated: Lesions the dataset's protocol labels on this image. A lesion that is
            annotated but has no entry in ``masks`` is *absent* (empty mask). A lesion
            that is not annotated is *unknown*: losses and metrics must ignore it.
        masks: Mask file per lesion. Keys are a subset of ``annotated``.
        mask_threshold: Smallest pixel value (1-255) counted as lesion when the mask is
            read. ``1`` for binary masks, higher for soft multi-expert consensus maps.
        grade: Image-level DR grade, if the dataset provides one.
    """

    sample_id: str
    dataset: str
    split: Split
    image: Path
    annotated: frozenset[Lesion]
    masks: Mapping[Lesion, Path] = field(default_factory=dict)
    mask_threshold: int = 1
    grade: int | None = None

    def __post_init__(self) -> None:
        not_annotated = set(self.masks) - self.annotated
        if not_annotated:
            names = sorted(lesion.value for lesion in not_annotated)
            raise ValueError(f"{self.sample_id}: masks given for non-annotated lesions {names}")
        if not 1 <= self.mask_threshold <= 255:
            raise ValueError(f"{self.sample_id}: mask_threshold must be in [1, 255]")

    def with_split(self, split: Split) -> SampleRecord:
        return replace(self, split=split)

    def relative_to(self, root: Path) -> SampleRecord:
        """Return a copy whose paths are relative to ``root``."""
        return replace(
            self,
            image=self.image.relative_to(root),
            masks={lesion: path.relative_to(root) for lesion, path in self.masks.items()},
        )
