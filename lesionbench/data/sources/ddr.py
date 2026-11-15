from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from lesionbench.data.lesions import CORE_LESIONS
from lesionbench.data.records import SampleRecord, Split
from lesionbench.data.sources.base import DatasetNotFoundError, DatasetSource, find_dir, list_images


class DDR(DatasetSource):
    """DDR lesion-segmentation subset (Li et al., Information Sciences 2019).

    757 images (383 train / 149 valid / 225 test) from many Chinese hospitals and
    camera models. Expected layout::

        DDR/**/lesion_segmentation/{train,valid,test}/
            image/007-1789-100.jpg
            label/{EX,HE,MA,SE}/007-1789-100.tif     ("segmentation label/" in some copies)
    """

    name = "ddr"
    dirname = "DDR"
    lesions = frozenset(CORE_LESIONS)

    _SPLIT_DIRS = {"train": Split.TRAIN, "valid": Split.VAL, "test": Split.TEST}
    _LABEL_DIR_NAMES = ("label", "segmentation label")

    def _index(self, root: Path) -> Iterable[SampleRecord]:
        segmentation_root = find_dir(root, "lesion_segmentation")
        for dirname, split in self._SPLIT_DIRS.items():
            split_dir = segmentation_root / dirname
            label_dir = self._label_dir(split_dir)
            for image in list_images(split_dir / "image"):
                masks = {
                    lesion: mask
                    for lesion in self.lesions
                    if (mask := label_dir / lesion.value / f"{image.stem}.tif").is_file()
                }
                yield self._record(image.stem, split, image, masks)

    def _label_dir(self, split_dir: Path) -> Path:
        for name in self._LABEL_DIR_NAMES:
            if (split_dir / name).is_dir():
                return split_dir / name
        raise DatasetNotFoundError(f"ddr: no label folder {self._LABEL_DIR_NAMES} in {split_dir}")
