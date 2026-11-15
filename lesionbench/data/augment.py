"""Training-time augmentation (random, applied after deterministic preprocessing)."""

from __future__ import annotations

import albumentations as A


def build_train_augmentation() -> A.Compose:
    """Geometric and mild photometric augmentation for fundus lesion segmentation.

    Photometric changes are deliberately mild: strong colour and blur perturbations are
    reserved for the synthetic-shift robustness experiments, where they must stay unseen.
    """
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Affine(rotate=(-180, 180), scale=(0.9, 1.1), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        ]
    )
