from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from lesionbench.data.lesions import CORE_LESIONS, Lesion
from lesionbench.data.records import SampleRecord, Split
from lesionbench.data.sources.base import DatasetSource, find_dir, list_images
from lesionbench.data.splits import carve_validation


class IDRiD(DatasetSource):
    """Indian Diabetic Retinopathy Image Dataset, sub-challenge A (Porwal et al., 2018).

    81 images (54 train / 27 test), 4288x2848, Kowa VX-10 alpha. Expected layout, as
    extracted from the official ``A. Segmentation.zip``::

        IDRiD/**/A. Segmentation/
            1. Original Images/{a. Training Set, b. Testing Set}/IDRiD_01.jpg
            2. All Segmentation Groundtruths/{a. Training Set, b. Testing Set}/
                1. Microaneurysms/IDRiD_01_MA.tif
                2. Haemorrhages/IDRiD_01_HE.tif
                3. Hard Exudates/IDRiD_01_EX.tif
                4. Soft Exudates/IDRiD_01_SE.tif

    An image without a given lesion has no mask file for it. There is no official
    validation set, so one is carved from the training set.
    """

    name = "idrid"
    dirname = "IDRiD"
    lesions = frozenset(CORE_LESIONS)

    _SPLIT_DIRS = {"*Training Set": Split.TRAIN, "*Testing Set": Split.TEST}
    _LESION_DIRS = {
        Lesion.MA: "*Microaneurysms",
        Lesion.HE: "*Haemorrhages",
        Lesion.EX: "*Hard Exudates",
        Lesion.SE: "*Soft Exudates",
    }

    def _index(self, root: Path) -> Iterable[SampleRecord]:
        segmentation_root = find_dir(root, "A. Segmentation")
        image_root = find_dir(segmentation_root, "*Original Images")
        mask_root = find_dir(segmentation_root, "*Segmentation Groundtruths")

        records = []
        for split_pattern, split in self._SPLIT_DIRS.items():
            split_mask_root = find_dir(mask_root, split_pattern)
            lesion_dirs = {
                lesion: find_dir(split_mask_root, pattern) for lesion, pattern in self._LESION_DIRS.items()
            }
            for image in list_images(find_dir(image_root, split_pattern)):
                masks = {
                    lesion: mask
                    for lesion, directory in lesion_dirs.items()
                    if (mask := directory / f"{image.stem}_{lesion.value}.tif").is_file()
                }
                records.append(self._record(image.stem, split, image, masks))
        return carve_validation(records, self.split_policy)
