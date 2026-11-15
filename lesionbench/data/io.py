"""Reading fundus images and lesion masks from disk."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path | str) -> np.ndarray:
    """Read an image as an ``H x W x 3`` uint8 RGB array."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(path: Path | str, threshold: int = 1) -> np.ndarray:
    """Read a lesion mask as an ``H x W`` boolean array.

    Datasets store masks as grey-level or colour images (IDRiD paints lesions red), so
    the maximum over colour channels is used. Pixels ``>= threshold`` are lesion.
    """
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask {path}")
    if mask.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit mask, got {mask.dtype} in {path}")
    if mask.ndim == 3:
        mask = mask[..., :3].max(axis=2)
    return mask >= threshold
