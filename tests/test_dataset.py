from __future__ import annotations

import cv2
import numpy as np
import torch

from fake_datasets import build_diaretdb1, build_eophtha, build_idrid, write_mask
from lesionbench.data import (
    CORE_LESIONS,
    FundusPreprocessor,
    Lesion,
    LesionSegmentationDataset,
    build_train_augmentation,
    get_source,
)
from lesionbench.data.io import read_mask
from lesionbench.data.preprocess import fov_mask

SIZE = 32


def make_dataset(tmp_path, builder, name, **kwargs):
    builder(tmp_path)
    records = get_source(name).index(tmp_path)
    return LesionSegmentationDataset(records, tmp_path, preprocessor=FundusPreprocessor(size=SIZE), **kwargs)


def test_item_shapes_and_types(tmp_path):
    dataset = make_dataset(tmp_path, build_idrid, "idrid")
    item = dataset[0]
    assert item["image"].shape == (3, SIZE, SIZE) and item["image"].dtype == torch.float32
    assert item["mask"].shape == (len(CORE_LESIONS), SIZE, SIZE)
    assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}
    assert item["valid"].tolist() == [True] * len(CORE_LESIONS)
    assert item["fov"].shape == (1, SIZE, SIZE) and item["fov"].dtype == torch.bool
    assert isinstance(item["sample_id"], str)


def test_colour_masks_are_read_as_lesion(tmp_path):
    dataset = make_dataset(tmp_path, build_idrid, "idrid")
    ma_channel = CORE_LESIONS.index(Lesion.MA)
    assert dataset[0]["mask"][ma_channel].sum() > 0


def test_valid_marks_lesions_the_dataset_does_not_annotate(tmp_path):
    dataset = make_dataset(tmp_path, build_eophtha, "eophtha")
    by_id = {dataset.records[i].sample_id: dataset[i] for i in range(len(dataset))}
    valid = dict(zip(CORE_LESIONS, by_id["eophtha/EX/C001"]["valid"].tolist(), strict=True))
    assert valid == {Lesion.MA: False, Lesion.HE: False, Lesion.EX: True, Lesion.SE: False}


def test_consensus_threshold_controls_soft_masks(tmp_path):
    write_mask(tmp_path / "soft.png", value=128)
    assert read_mask(tmp_path / "soft.png", threshold=128).any()
    assert not read_mask(tmp_path / "soft.png", threshold=192).any()
    dataset = make_dataset(tmp_path, build_diaretdb1, "diaretdb1")  # default consensus 0.75
    assert dataset[0]["mask"].sum() == 0


def test_preprocessor_crops_to_fov_and_pads_to_square():
    image = np.zeros((40, 100, 3), dtype=np.uint8)
    image[5:35, 30:70] = 200  # FOV occupies a 30x40 box
    masks = np.zeros((40, 100, 1), dtype=bool)
    masks[5:35, 30:70] = True
    out_image, out_masks, fov = FundusPreprocessor(size=40)(image, masks)
    assert out_image.shape == (40, 40, 3) and out_masks.shape == (40, 40, 1)
    assert fov[5:35, 0].all() and fov[5:35, -1].all()  # FOV spans the full width after cropping
    assert not fov[:5].any() and not fov[35:].any()  # 5 padded rows above and below
    np.testing.assert_array_equal(out_masks[..., 0], fov)


def test_fov_mask_ignores_grey_background_and_fills_holes():
    image = np.full((100, 100, 3), 20, dtype=np.uint8)  # dark-grey background, as in some DDR images
    cv2.circle(image, (50, 50), 40, (120, 60, 30), thickness=-1)
    cv2.circle(image, (50, 50), 5, (10, 5, 5), thickness=-1)  # dark lesion inside the FOV
    expected = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(expected, (50, 50), 40, 1, thickness=-1)
    np.testing.assert_array_equal(fov_mask(image), expected.astype(bool))


def test_fov_mask_keeps_default_threshold_when_fov_fills_corners():
    image = np.full((60, 60, 3), 120, dtype=np.uint8)
    np.testing.assert_array_equal(fov_mask(image), np.ones((60, 60), dtype=bool))


def test_augmentation_keeps_masks_binary_and_aligned(tmp_path):
    dataset = make_dataset(tmp_path, build_idrid, "idrid", augmentation=build_train_augmentation())
    for index in range(3):
        item = dataset[index]
        assert item["mask"].shape == (len(CORE_LESIONS), SIZE, SIZE)
        assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}
        assert item["fov"].shape == (1, SIZE, SIZE)
