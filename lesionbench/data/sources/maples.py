from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from lesionbench.data.lesions import Lesion
from lesionbench.data.records import SampleRecord, Split
from lesionbench.data.sources.base import DatasetSource, index_by_stem, list_images


class MaplesDR(DatasetSource):
    """MAPLES-DR (Lepetit-Aimon et al., Scientific Data 2024): 198 MESSIDOR images re-annotated.

    MAPLES-DR distributes annotations only; the fundus images come from MESSIDOR, which
    needs its own licence. Combine the two with the ``maples-dr`` Python package and
    export them to this layout (see docs/DATASETS.md)::

        MAPLES-DR/{train,test}/fundus/<id>.png
        MAPLES-DR/{train,test}/{microaneurysms,hemorrhages,exudates,
                                cotton_wool_spots,neovascularization}/<id>.png
    """

    name = "maples"
    dirname = "MAPLES-DR"
    lesions = frozenset({Lesion.MA, Lesion.HE, Lesion.EX, Lesion.SE, Lesion.NV})

    _SPLIT_DIRS = {"train": Split.TRAIN, "test": Split.TEST}
    _IMAGE_DIR = "fundus"
    _LESION_DIRS = {
        Lesion.MA: "microaneurysms",
        Lesion.HE: "hemorrhages",
        Lesion.EX: "exudates",
        Lesion.SE: "cotton_wool_spots",
        Lesion.NV: "neovascularization",
    }

    def _index(self, root: Path) -> Iterable[SampleRecord]:
        for dirname, split in self._SPLIT_DIRS.items():
            split_dir = root / dirname
            if not split_dir.is_dir():
                continue
            lesion_masks = {
                lesion: index_by_stem(split_dir / lesion_dir)
                for lesion, lesion_dir in self._LESION_DIRS.items()
                if (split_dir / lesion_dir).is_dir()
            }
            for image in list_images(split_dir / self._IMAGE_DIR):
                masks = {
                    lesion: by_stem[image.stem]
                    for lesion, by_stem in lesion_masks.items()
                    if image.stem in by_stem
                }
                yield self._record(image.stem, split, image, masks)
