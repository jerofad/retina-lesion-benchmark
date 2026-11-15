from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from lesionbench.data.lesions import Lesion
from lesionbench.data.records import SampleRecord, Split
from lesionbench.data.sources.base import DatasetSource, find_dir, list_images
from lesionbench.data.splits import assign_splits


class FGADR(DatasetSource):
    """FGADR Seg-set (Zhou et al., IEEE TMI 2021): 1,842 images, 1280x1280, six lesion types.

    Expected layout::

        FGADR/**/Seg-set/
            Original_Images/0001_1.png
            Microaneurysms_Masks/0001_1.png
            Hemohedge_Masks/0001_1.png          (sic)
            HardExudate_Masks/0001_1.png
            SoftExudate_Masks/0001_1.png
            IRMA_Masks/0001_1.png
            Neovascularization_Masks/0001_1.png
            DR_Seg_Grading_Label.csv            (image file name, DR grade; no header)

    FGADR has no official split, so a train/val/test split stratified by DR grade is
    drawn with the source's split policy.

    The masks are anti-aliased (lesion edges carry intermediate grey levels), so
    they are binarised at mid-grey rather than at any non-zero value.
    """

    name = "fgadr"
    dirname = "FGADR"
    lesions = frozenset(Lesion)

    _IMAGE_DIR = "Original_Images"
    _GRADES_FILE = "DR_Seg_Grading_Label.csv"
    _MASK_THRESHOLD = 128
    _MASK_DIRS = {
        Lesion.MA: "Microaneurysms_Masks",
        Lesion.HE: "Hemohedge_Masks",
        Lesion.EX: "HardExudate_Masks",
        Lesion.SE: "SoftExudate_Masks",
        Lesion.IRMA: "IRMA_Masks",
        Lesion.NV: "Neovascularization_Masks",
    }

    def _index(self, root: Path) -> Iterable[SampleRecord]:
        segmentation_root = find_dir(root, "Seg-set")
        grades = _read_grades(segmentation_root / self._GRADES_FILE)
        records = [
            self._record(
                image.stem,
                Split.TRAIN,
                image,
                masks={
                    lesion: mask
                    for lesion, dirname in self._MASK_DIRS.items()
                    if (mask := segmentation_root / dirname / image.name).is_file()
                },
                grade=grades.get(image.name),
                mask_threshold=self._MASK_THRESHOLD,
            )
            for image in list_images(segmentation_root / self._IMAGE_DIR)
        ]
        policy = self.split_policy
        return assign_splits(
            records,
            {Split.VAL: policy.val_fraction, Split.TEST: policy.test_fraction},
            policy.seed,
            strata=lambda record: record.grade,
        )


def _read_grades(path: Path) -> dict[str, int]:
    """Read ``image name -> DR grade`` rows, skipping a header row if there is one."""
    if not path.is_file():
        return {}
    with path.open(newline="") as file:
        return {
            row[0].strip(): int(row[1])
            for row in csv.reader(file)
            if len(row) >= 2 and row[1].strip().isdigit()
        }
