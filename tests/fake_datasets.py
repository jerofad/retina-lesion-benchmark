"""Builders for miniature copies of each raw dataset's on-disk layout.

They mirror the layouts documented in the source classes, so the tests pin down
exactly which folder structures the indexers accept.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

HEIGHT, WIDTH = 48, 64


def write_fundus(path: Path) -> None:
    """A black image with a bright disc, so FOV detection has something to find."""
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.circle(image, (WIDTH // 2, HEIGHT // 2), HEIGHT // 2 - 2, (180, 90, 40), thickness=-1)
    _write(path, image)


def write_mask(path: Path, value: int = 255, colour: bool = False) -> None:
    """A mask with one ``value``-valued lesion blob near the centre."""
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask[20:28, 28:36] = value
    if colour:  # IDRiD-style: lesion painted in the red channel
        mask = np.stack([np.zeros_like(mask), np.zeros_like(mask), mask], axis=-1)  # BGR
    _write(path, mask)


def _write(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), array):
        raise OSError(f"could not write {path}")


def build_idrid(root: Path) -> None:
    seg = root / "IDRiD" / "IDRiD_release" / "A. Segmentation"
    images, gts = seg / "1. Original Images", seg / "2. All Segmentation Groundtruths"
    lesion_dirs = {
        "MA": "1. Microaneurysms",
        "HE": "2. Haemorrhages",
        "EX": "3. Hard Exudates",
        "SE": "4. Soft Exudates",
    }
    splits = {"a. Training Set": range(1, 11), "b. Testing Set": range(55, 58)}
    for split_dir, numbers in splits.items():
        for lesion_dir in lesion_dirs.values():  # folders exist even when empty
            (gts / split_dir / lesion_dir).mkdir(parents=True, exist_ok=True)
        for n in numbers:
            stem = f"IDRiD_{n:02d}"
            write_fundus(images / split_dir / f"{stem}.jpg")
            for abbr, lesion_dir in lesion_dirs.items():
                if abbr == "SE" and n != 1:  # only IDRiD_01 has soft exudates
                    continue
                write_mask(gts / split_dir / lesion_dir / f"{stem}_{abbr}.tif", colour=True)
    (images / "a. Training Set" / "Thumbs.db").write_text("not an image")


def build_ddr(root: Path) -> None:
    seg = root / "DDR" / "DDR-dataset" / "lesion_segmentation"
    for split, count in {"train": 3, "valid": 2, "test": 2}.items():
        for i in range(count):
            stem = f"007-{split}-{i}"
            write_fundus(seg / split / "image" / f"{stem}.jpg")
            for abbr in ("EX", "HE", "MA", "SE"):
                write_mask(seg / split / "label" / abbr / f"{stem}.tif")


def build_fgadr(root: Path, count: int = 20) -> None:
    seg = root / "FGADR" / "Seg-set"
    dirs = [
        "Microaneurysms_Masks",
        "Hemohedge_Masks",
        "HardExudate_Masks",
        "SoftExudate_Masks",
        "IRMA_Masks",
        "Neovascularization_Masks",
    ]
    rows = []
    for i in range(count):
        name = f"{i:04d}_1.png"
        write_fundus(seg / "Original_Images" / name)
        for directory in dirs:
            write_mask(seg / directory / name)
        rows.append(f"{name},{i % 4}")
    (seg / "DR_Seg_Grading_Label.csv").write_text("\n".join(rows) + "\n")


def build_diaretdb1(root: Path) -> None:
    base = root / "DiaRetDB1" / "ddb1_v02_01"
    images = base / "resources" / "images" / "ddb1_fundusimages"
    gt = base / "resources" / "images" / "ddb1_groundtruth"
    for n in range(1, 5):
        stem = f"image{n:03d}"
        write_fundus(images / f"{stem}.png")
        for lesion_dir in ("hardexudates", "softexudates", "haemorrhages", "redsmalldots"):
            write_mask(gt / lesion_dir / f"{stem}.png", value=128)  # half the experts agree
    (base / "ddb1_v02_01_train.txt").write_text("images/image001.png\nimages/image002.png\n")
    (base / "ddb1_v02_01_test.txt").write_text("images/image003.png\nimages/image004.png\n")


def build_eophtha(root: Path) -> None:
    base = root / "e-ophtha"
    write_fundus(base / "e_optha_EX" / "EX" / "E001" / "C001.jpg")
    write_mask(base / "e_optha_EX" / "Annotation_EX" / "E001" / "C001_EX.png")
    write_fundus(base / "e_optha_EX" / "healthy" / "E002" / "C002.jpg")
    write_fundus(base / "e_optha_MA" / "MA" / "E003" / "C003.jpg")
    write_mask(base / "e_optha_MA" / "Annotation_MA" / "E003" / "C003.png")
    write_fundus(base / "e_optha_MA" / "healthy" / "E004" / "C004.jpg")
    write_fundus(base / "e_optha_MA" / "healthy" / "E004" / "C005.jpg")


def build_maples(root: Path) -> None:
    base = root / "MAPLES-DR"
    for split, stems in {
        "train": ["20051019_38557_0100_PP", "20051020_43808_0100_PP"],
        "test": ["20051020_44261_0100_PP"],
    }.items():
        for stem in stems:
            write_fundus(base / split / "fundus" / f"{stem}.png")
            for lesion_dir in ("microaneurysms", "hemorrhages", "exudates", "cotton_wool_spots"):
                write_mask(base / split / lesion_dir / f"{stem}.png")


BUILDERS = {
    "idrid": build_idrid,
    "ddr": build_ddr,
    "fgadr": build_fgadr,
    "diaretdb1": build_diaretdb1,
    "eophtha": build_eophtha,
    "maples": build_maples,
}
