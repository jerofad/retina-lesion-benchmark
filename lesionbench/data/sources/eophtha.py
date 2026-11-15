from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

from lesionbench.data.lesions import Lesion
from lesionbench.data.records import SampleRecord, Split
from lesionbench.data.sources.base import DatasetSource, find_dir, index_by_stem, list_images

logger = logging.getLogger(__name__)


class EOphtha(DatasetSource):
    """e-ophtha (Decencière et al., IRBM 2013), from the French OPHDIAT screening network.

    Two independent subsets, each annotating a single lesion type::

        e-ophtha/**/e_optha_EX/EX/<exam>/<image>.jpg
                               Annotation_EX/<exam>/<image>_EX.png
                               healthy/<exam>/<image>.jpg
        e-ophtha/**/e_optha_MA/MA/<exam>/<image>.jpg
                               Annotation_MA/<exam>/<image>.png
                               healthy/<exam>/<image>.jpg

    Every image is annotated for its subset's lesion only (healthy images have it absent),
    so the other lesion is *unknown*, not negative. e-ophtha is used for external
    evaluation, so every image goes to the test split.
    """

    name = "eophtha"
    dirname = "e-ophtha"
    lesions = frozenset({Lesion.MA, Lesion.EX})

    _SUBSETS = {Lesion.EX: "e_optha_EX", Lesion.MA: "e_optha_MA"}
    _HEALTHY_DIR = "healthy"

    def _index(self, root: Path) -> Iterable[SampleRecord]:
        for lesion, subset_name in self._SUBSETS.items():
            subset = find_dir(root, subset_name)
            annotations = index_by_stem(
                subset / f"Annotation_{lesion.value}", strip_suffix=f"_{lesion.value}"
            )
            for folder in (lesion.value, self._HEALTHY_DIR):
                for image in list_images(subset / folder, recursive=True):
                    mask = annotations.get(image.stem)
                    if mask is None and folder != self._HEALTHY_DIR:
                        logger.warning("e-ophtha: no %s annotation for %s", lesion.value, image)
                    yield self._record(
                        f"{lesion.value}/{image.stem}",
                        Split.TEST,
                        image,
                        masks={lesion: mask} if mask else {},
                        annotated=frozenset({lesion}),
                    )
