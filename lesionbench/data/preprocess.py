"""Deterministic geometry normalisation applied to every fundus image before augmentation.

Public datasets differ in resolution (1280x1280 to 4288x2848), aspect ratio and how the
circular field of view (FOV) is framed. Cropping to the FOV, padding to a square and
resizing gives every dataset the same geometry, so resolution differences are not an
uncontrolled source of domain shift.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FundusPreprocessor:
    """Crop to the FOV, pad to a square and resize to ``size x size``.

    Called with an ``H x W x 3`` uint8 image and ``H x W x C`` boolean masks; returns the
    transformed image, masks and the ``size x size`` boolean FOV.
    """

    size: int = 1024
    crop_to_fov: bool = True
    clahe: bool = False

    def __call__(self, image: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if image.shape[:2] != masks.shape[:2]:
            raise ValueError(f"Image {image.shape[:2]} and masks {masks.shape[:2]} differ in size")

        fov = fov_mask(image)
        if self.crop_to_fov:
            rows, cols = _bounding_slices(fov)
            image, masks, fov = image[rows, cols], masks[rows, cols], fov[rows, cols]

        image, masks, fov = (_pad_to_square(array) for array in (image, masks, fov))
        image = _resize_image(image, self.size)
        masks = np.stack([_resize_binary(m, self.size) for m in np.moveaxis(masks, -1, 0)], -1)
        fov = _resize_binary(fov, self.size)

        if self.clahe:
            image = apply_clahe(image)
        return image, masks, fov


def fov_mask(
    image: np.ndarray, threshold: int = 15, background_margin: int = 10, max_background: int = 50
) -> np.ndarray:
    """Estimate the circular field of view as the largest bright region of the red channel.

    Some cameras leave a dark-grey rather than black background (about 9% of DDR has red
    values of 16-30 outside the FOV), which a fixed threshold would count as FOV. The
    background level is therefore estimated from the four corners and the threshold raised to
    ``background + background_margin`` when the corners look like background (darker than
    ``max_background``); bright corners mean the FOV reaches them and the default is kept.
    Holes inside the region (dark lesions, vessels near the rim) are filled.
    """
    red = image[..., 0]
    background = _corner_level(red)
    if background < max_background:
        threshold = max(threshold, background + background_margin)

    candidate = (red > threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    if count <= 1:  # nothing above threshold: treat the whole image as FOV
        return np.ones(image.shape[:2], dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = (labels == largest).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(region, contours, -1, 1, thickness=cv2.FILLED)
    return region.astype(bool)


def _corner_level(channel: np.ndarray) -> int:
    """Median intensity of the four corner patches (each 2% of the image side)."""
    height, width = channel.shape
    k = max(1, min(height, width) // 50)
    corners = [channel[:k, :k], channel[:k, -k:], channel[-k:, :k], channel[-k:, -k:]]
    return int(np.median([np.median(corner) for corner in corners]))


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """Contrast-limited histogram equalisation on the lightness channel of an RGB image."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _bounding_slices(mask: np.ndarray) -> tuple[slice, slice]:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def _pad_to_square(array: np.ndarray) -> np.ndarray:
    height, width = array.shape[:2]
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    padding = [(top, side - height - top), (left, side - width - left)]
    padding += [(0, 0)] * (array.ndim - 2)
    return np.pad(array, padding)


def _interpolation(source_size: int, target_size: int) -> int:
    return cv2.INTER_AREA if target_size < source_size else cv2.INTER_LINEAR


def _resize_image(image: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=_interpolation(image.shape[0], size))


def _resize_binary(mask: np.ndarray, size: int) -> np.ndarray:
    """Resize a boolean mask by area coverage: an output pixel is lesion if >= 50% covered."""
    interpolation = _interpolation(mask.shape[0], size)
    return cv2.resize(mask.astype(np.float32), (size, size), interpolation=interpolation) >= 0.5
