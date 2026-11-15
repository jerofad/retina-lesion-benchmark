"""Save a grid of preprocessed images with lesion overlays, to check a dataset loads correctly.

Run this after building a manifest for a newly downloaded dataset: misplaced masks,
wrong lesion mapping or a wrong consensus threshold are obvious at a glance.

Example:
    python scripts/visualize_samples.py --manifest data/manifests/idrid.csv \
        --data-root data/raw --out outputs/idrid_samples.png
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from lesionbench.data import FundusPreprocessor, Lesion, LesionSegmentationDataset, read_manifest

# RGB overlay colour per lesion.
LESION_COLOURS = {
    Lesion.MA: (255, 255, 0),
    Lesion.HE: (255, 0, 0),
    Lesion.EX: (0, 255, 255),
    Lesion.SE: (0, 255, 0),
    Lesion.IRMA: (255, 0, 255),
    Lesion.NV: (255, 128, 0),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def overlay(image: np.ndarray, masks: np.ndarray, lesions: tuple[Lesion, ...]) -> np.ndarray:
    result = image.copy()
    for channel, lesion in enumerate(lesions):
        result[masks[..., channel]] = LESION_COLOURS[lesion]
    return result


def main() -> None:
    args = parse_args()
    records = read_manifest(args.manifest)
    lesions = tuple(Lesion)
    dataset = LesionSegmentationDataset(
        records, args.data_root, lesions=lesions, preprocessor=FundusPreprocessor(size=args.size)
    )

    indices = random.Random(args.seed).sample(range(len(dataset)), min(args.num_samples, len(dataset)))
    rows = []
    for index in indices:
        image, masks, _ = dataset.load_preprocessed(index)
        row = np.concatenate([image, overlay(image, masks, lesions)], axis=1)
        cv2.putText(
            row, records[index].sample_id, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), cv2.cvtColor(np.concatenate(rows, axis=0), cv2.COLOR_RGB2BGR))
    legend = ", ".join(f"{lesion.value}={colour}" for lesion, colour in LESION_COLOURS.items())
    print(f"Wrote {args.out} ({len(rows)} samples). Overlay colours (RGB): {legend}")


if __name__ == "__main__":
    main()
