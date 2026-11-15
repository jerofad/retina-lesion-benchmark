from __future__ import annotations

import math
import re
from collections.abc import Iterable
from pathlib import Path

from lesionbench.data.lesions import Lesion
from lesionbench.data.records import SampleRecord, Split
from lesionbench.data.sources.base import DatasetNotFoundError, DatasetSource, find_dir, list_images
from lesionbench.data.splits import SplitPolicy


class DIARETDB1(DatasetSource):
    """DIARETDB1 v2.1 (Kauppi et al., BMVC 2007): 89 images, 1500x1152, four expert annotators.

    The official v2.1 archive only holds per-expert XML annotations; run
    ``scripts/rasterize_diaretdb1.py`` once after download to produce the layout below::

        DiaRetDB1/**/ddb1_fundusimages/image001.png
        DiaRetDB1/**/ddb1_groundtruth/{hardexudates,softexudates,haemorrhages,redsmalldots}/image001.png
        DiaRetDB1/**/*train*.txt, *test*.txt     (official split lists, optional)

    Ground-truth images are soft maps of expert agreement in [0, 255]: the confidence-weighted
    (High 1, Medium 2/3, Low 1/3) mean over the four experts, as in the original protocol. A pixel counts as
    lesion when agreement >= ``consensus`` (default 0.75, the original paper's protocol).
    "Red small dots" are mapped to microaneurysms. Images not listed in a split file are
    assigned to the test split, since the dataset is used for external evaluation.
    """

    name = "diaretdb1"
    dirname = "DiaRetDB1"
    lesions = frozenset({Lesion.MA, Lesion.HE, Lesion.EX, Lesion.SE})

    _LESION_DIRS = {
        Lesion.MA: "redsmalldots",
        Lesion.HE: "haemorrhages",
        Lesion.EX: "hardexudates",
        Lesion.SE: "softexudates",
    }
    _SPLIT_LISTS = {"*train*.txt": Split.TRAIN, "*test*.txt": Split.TEST}

    def __init__(self, split_policy: SplitPolicy | None = None, consensus: float = 0.75) -> None:
        super().__init__(split_policy)
        if not 0 < consensus <= 1:
            raise ValueError(f"consensus must be in (0, 1], got {consensus}")
        self.consensus = consensus

    def _index(self, root: Path) -> Iterable[SampleRecord]:
        try:
            image_dir = find_dir(root, "ddb1_fundusimages")
        except DatasetNotFoundError as error:
            raise DatasetNotFoundError(
                f"{error}. Run scripts/rasterize_diaretdb1.py --dataset-dir {root} first."
            ) from error
        groundtruth_root = find_dir(root, "ddb1_groundtruth")
        official_splits = self._read_official_splits(root)
        mask_threshold = max(1, math.ceil(self.consensus * 255))

        for image in list_images(image_dir):
            masks = {
                lesion: mask
                for lesion, dirname in self._LESION_DIRS.items()
                if (mask := groundtruth_root / dirname / image.name).is_file()
            }
            split = official_splits.get(image.stem, Split.TEST)
            yield self._record(image.stem, split, image, masks, mask_threshold=mask_threshold)

    def _read_official_splits(self, root: Path) -> dict[str, Split]:
        splits = {}
        for pattern, split in self._SPLIT_LISTS.items():
            for listing in root.rglob(pattern):
                for stem in re.findall(r"image\d{3}", listing.read_text(errors="ignore")):
                    splits[stem] = split
        return splits
