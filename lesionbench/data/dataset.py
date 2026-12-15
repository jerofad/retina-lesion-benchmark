"""PyTorch dataset producing multi-label lesion masks from sample records."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from torch.utils.data import Dataset

from lesionbench.data.io import read_image, read_mask
from lesionbench.data.lesions import CORE_LESIONS, Lesion
from lesionbench.data.preprocess import FundusPreprocessor
from lesionbench.data.records import SampleRecord

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LesionSegmentationDataset(Dataset):
    """Images and one binary mask channel per requested lesion, from any mix of datasets.

    Each item is a dict with:

    - ``image``: float32 ``[3, S, S]``, normalised with ``mean``/``std``
    - ``mask``: float32 ``[C, S, S]``, one channel per lesion in ``lesions``
    - ``valid``: bool ``[C]``, False where the image's dataset does not annotate that
      lesion. Losses and metrics must ignore those channels instead of treating them
      as negative.
    - ``fov``: bool ``[1, S, S]``, the field of view
    - ``sample_id``: str

    ``degradation`` (test time only, e.g. :class:`lesionbench.data.degrade.Degradation`) is called as
    ``degradation(image, fov, sample_id)`` on the uint8 image after preprocessing and augmentation, before
    normalisation. Masks and FOV are not changed.
    """

    def __init__(
        self,
        records: Sequence[SampleRecord],
        data_root: Path | str,
        lesions: Sequence[Lesion] = CORE_LESIONS,
        preprocessor: FundusPreprocessor | None = None,
        augmentation: A.BasicTransform | A.BaseCompose | None = None,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
        degradation: Callable[[np.ndarray, np.ndarray, str], np.ndarray] | None = None,
    ) -> None:
        if not records:
            raise ValueError("LesionSegmentationDataset needs at least one record")
        if not lesions:
            raise ValueError("LesionSegmentationDataset needs at least one lesion")
        self.records = list(records)
        self.data_root = Path(data_root)
        self.lesions = tuple(lesions)
        self.preprocessor = preprocessor or FundusPreprocessor()
        self.augmentation = augmentation
        self.degradation = degradation
        self._mean = np.asarray(mean, dtype=np.float32)
        self._std = np.asarray(std, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        record = self.records[index]
        image, masks, fov = self.load_preprocessed(index)
        if self.augmentation is not None:
            image, masks, fov = self._augment(image, masks, fov)
        if self.degradation is not None:
            image = self.degradation(image, fov, record.sample_id)

        normalised = (image.astype(np.float32) / 255.0 - self._mean) / self._std
        return {
            "image": torch.from_numpy(normalised.transpose(2, 0, 1).copy()),
            "mask": torch.from_numpy(masks.transpose(2, 0, 1).astype(np.float32)),
            "valid": torch.tensor([lesion in record.annotated for lesion in self.lesions]),
            "fov": torch.from_numpy(fov[None].copy()),
            "sample_id": record.sample_id,
        }

    def load_preprocessed(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the uint8 image, ``H x W x C`` boolean masks and FOV, before augmentation."""
        record = self.records[index]
        image = read_image(self.data_root / record.image)
        return self.preprocessor(image, self._read_masks(record, image.shape[:2]))

    def _read_masks(self, record: SampleRecord, shape: tuple[int, int]) -> np.ndarray:
        channels = []
        for lesion in self.lesions:
            path = record.masks.get(lesion)
            if path is None:  # absent or not annotated; ``valid`` tells the two apart
                channels.append(np.zeros(shape, dtype=bool))
                continue
            mask = read_mask(self.data_root / path, record.mask_threshold)
            if mask.shape != shape:
                raise ValueError(f"{record.sample_id}: {lesion.value} mask is {mask.shape}, image is {shape}")
            channels.append(mask)
        return np.stack(channels, axis=-1)

    def _augment(
        self, image: np.ndarray, masks: np.ndarray, fov: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # The FOV rides along as an extra mask channel so it gets the same geometric transform.
        stacked = np.concatenate([masks, fov[..., None]], axis=-1).astype(np.uint8)
        out = self.augmentation(image=image, mask=stacked)
        augmented = out["mask"].astype(bool)
        return out["image"], augmented[..., :-1], augmented[..., -1]
