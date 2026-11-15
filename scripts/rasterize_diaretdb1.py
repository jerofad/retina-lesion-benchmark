"""Turn the DIARETDB1 v2.1 XML annotations into per-lesion expert-agreement maps.

The official v2.1 archive ships one XML file per image and expert (circles, ellipses and
polygons, each with a confidence level), not raster masks. This script rebuilds the
agreement maps of the original protocol (Kauppi et al., BMVC 2007 / CMMM 2013):

    per expert : rasterise its marks of a lesion type, pixel value = confidence
                 (High = 1, Medium = 2/3, Low = 1/3; overlapping marks keep the maximum)
    per image  : average the experts' maps -> agreement in [0, 1]

and writes them in the layout ``lesionbench.data.sources.DIARETDB1`` reads::

    DiaRetDB1/ddb1_fundusimages/image001.png                 (symlink to images/)
    DiaRetDB1/ddb1_groundtruth/<lesion>/image001.png         (uint8, ceil(agreement * 255))

Values are rounded up so that ``agreement >= consensus`` and the adapter's threshold
``pixel >= ceil(consensus * 255)`` agree for every reachable agreement level (multiples of 1/12).

Example:
    python scripts/rasterize_diaretdb1.py --dataset-dir data/raw/DiaRetDB1
"""

from __future__ import annotations

import argparse
import math
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CONFIDENCE = {"High": 1.0, "Medium": 2 / 3, "Low": 1 / 3}

# XML marking type -> sub-folder expected by the DIARETDB1 source adapter.
# Disc, Fundus_area, IRMA and Neovascularisation are not part of the lesion benchmark.
LESION_DIRS = {
    "Red_small_dots": "redsmalldots",
    "Haemorrhages": "haemorrhages",
    "Hard_exudates": "hardexudates",
    "Soft_exudates": "softexudates",
}

ANNOTATION_NAME = re.compile(r"(?P<image>diaretdb1_image\d{3})_(?P<expert>\d{2})_plain\.xml$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/DiaRetDB1"))
    return parser.parse_args()


def _point(element: ET.Element) -> tuple[int, int]:
    x, y = element.text.split(",")
    return round(float(x)), round(float(y))


def draw_marking(canvas: np.ndarray, marking: ET.Element, value: float) -> None:
    """Fill one marking into ``canvas`` with ``value``, keeping the maximum where marks overlap."""
    shape = np.zeros(canvas.shape, dtype=np.uint8)
    if (region := marking.find("circleregion")) is not None:
        centre = _point(region.find("centroid/coords2d"))
        radius = round(float(region.find("radius").text))
        cv2.circle(shape, centre, max(radius, 1), 1, thickness=-1)
    elif (region := marking.find("ellipseregion")) is not None:
        centre = _point(region.find("centroid/coords2d"))
        radii = {r.get("direction"): round(float(r.text)) for r in region.findall("radius")}
        angle = float(region.findtext("angle", default="0"))
        axes = (max(radii.get("x", 1), 1), max(radii.get("y", radii.get("x", 1)), 1))
        cv2.ellipse(shape, centre, axes, angle, 0, 360, 1, thickness=-1)
    elif (region := marking.find("polygonregion")) is not None:
        # The first coords2d is the centroid; the vertices are the direct children.
        vertices = np.array([_point(c) for c in region.findall("coords2d")], dtype=np.int32)
        if len(vertices) >= 3:
            cv2.fillPoly(shape, [vertices], 1)
        elif len(vertices):
            cv2.polylines(shape, [vertices], False, 1, thickness=1)
    else:
        raise ValueError(f"Unknown region type in marking: {[c.tag for c in marking]}")
    np.maximum(canvas, shape * value, out=canvas)


def expert_maps(annotation: Path, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Return one confidence map per benchmark lesion for a single expert annotation."""
    maps = {lesion: np.zeros(shape, dtype=np.float32) for lesion in LESION_DIRS}
    for marking in ET.parse(annotation).getroot().iter("marking"):
        lesion = marking.findtext("markingtype", default="").strip()
        if lesion not in maps:
            continue
        confidence = marking.findtext("confidencelevel", default="").strip()
        if confidence not in CONFIDENCE:
            raise ValueError(f"{annotation.name}: unknown confidence level {confidence!r}")
        draw_marking(maps[lesion], marking, CONFIDENCE[confidence])
    return maps


def find_release(dataset_dir: Path) -> Path:
    matches = [p.parent for p in dataset_dir.rglob("groundtruth") if (p.parent / "images").is_dir()]
    if len(matches) != 1:
        raise SystemExit(f"Expected one DIARETDB1 release (images/ + groundtruth/) under {dataset_dir}")
    return matches[0]


def main() -> int:
    args = parse_args()
    release = find_release(args.dataset_dir)
    image_out = args.dataset_dir / "ddb1_fundusimages"
    gt_out = args.dataset_dir / "ddb1_groundtruth"
    image_out.mkdir(parents=True, exist_ok=True)
    for dirname in LESION_DIRS.values():
        (gt_out / dirname).mkdir(parents=True, exist_ok=True)

    annotations: dict[str, list[Path]] = defaultdict(list)
    for path in sorted((release / "groundtruth").iterdir()):
        if match := ANNOTATION_NAME.match(path.name):
            annotations[match["image"]].append(path)

    images = sorted((release / "images").glob("diaretdb1_image*.png"))
    if not images:
        raise SystemExit(f"No images under {release / 'images'}")
    expert_counts = defaultdict(int)
    for image in images:
        experts = annotations.get(image.stem, [])
        if not experts:
            raise SystemExit(f"No annotations for {image.name}")
        expert_counts[len(experts)] += 1
        height, width = cv2.imread(str(image), cv2.IMREAD_UNCHANGED).shape[:2]

        totals = {lesion: np.zeros((height, width), dtype=np.float32) for lesion in LESION_DIRS}
        for annotation in experts:
            for lesion, confidence in expert_maps(annotation, (height, width)).items():
                totals[lesion] += confidence

        short = image.stem.removeprefix("diaretdb1_")  # image001
        for lesion, total in totals.items():
            agreement = total / len(experts)
            encoded = np.ceil(agreement * 255 - 1e-4).clip(0, 255).astype(np.uint8)
            cv2.imwrite(str(gt_out / LESION_DIRS[lesion] / f"{short}.png"), encoded)

        link = image_out / f"{short}.png"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(image, image_out))

    print(f"Wrote agreement maps for {len(images)} images to {gt_out}")
    print(f"Experts per image: {dict(expert_counts)}")
    print(f"Threshold for consensus 0.75: pixel >= {math.ceil(0.75 * 255)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
