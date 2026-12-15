"""Write a training set as an nnU-Net raw dataset (lesionbench.models.nnunet); our train/val split = fold 0.

The training set is one dataset or several joined with "+" (``idrid+ddr+fgadr``: their pooled train and val
splits, as slurm/train.sbatch pools them for the other models).

The images are exactly what every other model is trained on before augmentation: the benchmark protocol's
preprocessing (``--config``'s data block: FOV crop, pad to square, resize to 1024 px, uint8 RGB). Only the
``train`` and ``val`` splits are written; test images never reach nnU-Net.

    <nnUNet_raw>/Dataset<ID>_<Name>/
        imagesTr/<case>_0000.png   RGB (PIL, so no BGR mix-up); nnU-Net's NaturalImage2DIO reads 3 channels
        labelsTr/<case>.png        uint8 bitmask of the lesions: bit k = lesion k of LESION_ORDER (MA 1, HE 2,
                                   EX 4, SE 8), so overlapping lesions are kept
        dataset.json               one region per lesion (the bitmask values that contain it), sigmoid outputs
        splits_final.json          one fold: our train / val split (copied into nnUNet_preprocessed by
                                   slurm/nnunet_plan.sbatch; nnU-Net would otherwise make its own 5 folds)
        cases.csv                  case -> sample_id, split (case = <dataset>_<running number>)

``channel_names`` R, G, B is nnU-Net's own convention for natural RGB images (its RoadSegmentation example):
per-image z-score normalisation per channel.

Example:
    python scripts/nnunet_export.py idrid --dataset-id 901 --out $LB_ROOT/outputs/nnunet/raw
    python scripts/nnunet_export.py idrid+ddr+fgadr --dataset-id 904 --out $LB_ROOT/outputs/nnunet/raw
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from lesionbench.config import load_config
from lesionbench.data import FundusPreprocessor, LesionSegmentationDataset, load_records
from lesionbench.data.lesions import parse_lesions

logger = logging.getLogger("nnunet_export")

#: Bit k of a label value = lesion LESION_ORDER[k]. The run's lesion order (data.lesions of the protocol).
LESION_ORDER = ("MA", "HE", "EX", "SE")
#: Training set (one dataset, or several joined with "+") -> the name in Dataset<ID>_<Name>.
DATASET_NAMES = {"idrid": "IDRiD", "ddr": "DDR", "fgadr": "FGADR", "idrid+ddr+fgadr": "Combined"}
PROTOCOL = "configs/benchmark/unet.yaml"


def bitmask(masks: np.ndarray) -> np.ndarray:
    """``H x W x L`` booleans (LESION_ORDER) -> ``H x W`` uint8 with bit k set where lesion k is."""
    if masks.shape[-1] != len(LESION_ORDER):
        raise ValueError(f"expected {len(LESION_ORDER)} lesion channels, got {masks.shape[-1]}")
    out = np.zeros(masks.shape[:2], dtype=np.uint8)
    for k in range(masks.shape[-1]):
        out |= masks[..., k].astype(np.uint8) << k
    return out


def unpack(label: np.ndarray) -> np.ndarray:
    """Inverse of :func:`bitmask`."""
    return np.stack([(label >> k) & 1 for k in range(len(LESION_ORDER))], axis=-1).astype(bool)


def region_labels() -> dict:
    """dataset.json ``labels``: background 0, each lesion = every label value with its bit set."""
    values = range(1, 2 ** len(LESION_ORDER))
    return {
        "background": 0,
        **{name: [v for v in values if v >> k & 1] for k, name in enumerate(LESION_ORDER)},
    }


def dataset_json(name: str, n_training: int, source: str) -> dict:
    return {
        "name": name,
        "description": f"{source}: lesionbench-preprocessed train+val images (FOV crop, 1024 px), "
        "lesions as regions",
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": region_labels(),
        # Only for nnU-Net's own exported label maps (a pixel gets the last region above 0.5): each lesion is
        # written as its own bit, so nnU-Net's region metrics read single-lesion pixels correctly.
        "regions_class_order": [2**k for k in range(len(LESION_ORDER))],
        "numTraining": n_training,
        "file_ending": ".png",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("dataset", choices=sorted(DATASET_NAMES))
    parser.add_argument("--dataset-id", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True, help="nnUNet_raw folder")
    parser.add_argument(
        "--config", default=PROTOCOL, help="benchmark config whose data block is the protocol"
    )
    parser.add_argument("--data-root", default=None, help="override the config's data.root")
    parser.add_argument("--force", action="store_true", help="replace an existing export")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )

    data = load_config(args.config).data
    if tuple(lesion.value for lesion in data.lesion_tuple) != LESION_ORDER:
        raise SystemExit(f"protocol lesions {data.lesions} differ from the label bit order {LESION_ORDER}")
    root = args.data_root or data.root
    name = f"Dataset{args.dataset_id:03d}_{DATASET_NAMES[args.dataset]}"
    folder = args.out / name
    if folder.exists():
        if not args.force:
            raise SystemExit(f"{folder} exists (use --force to replace it)")
        shutil.rmtree(folder)
    for sub in ("imagesTr", "labelsTr"):
        (folder / sub).mkdir(parents=True)

    preprocessor = FundusPreprocessor(size=data.image_size, crop_to_fov=data.crop_to_fov, clahe=data.clahe)
    cases, split = [], {"train": [], "val": []}
    for part in ("train", "val"):
        records = load_records(data.manifests, args.dataset.split("+"), [part])
        dataset = LesionSegmentationDataset(
            records, root, lesions=parse_lesions(LESION_ORDER), preprocessor=preprocessor
        )
        for index, record in enumerate(records):
            missing = set(LESION_ORDER) - {lesion.value for lesion in record.annotated}
            if missing:
                raise SystemExit(
                    f"{record.sample_id}: {sorted(missing)} not annotated (nnU-Net export needs all)"
                )
            image, masks, _ = dataset.load_preprocessed(index)
            case = f"{record.dataset}_{len(cases):04d}"
            Image.fromarray(image).save(folder / "imagesTr" / f"{case}_0000.png")
            Image.fromarray(bitmask(masks)).save(folder / "labelsTr" / f"{case}.png")
            cases.append({"case": case, "sample_id": record.sample_id, "split": part})
            split[part].append(case)
        logger.info("%s %s: %d images", args.dataset, part, len(records))

    (folder / "dataset.json").write_text(
        json.dumps(dataset_json(name, len(cases), args.dataset), indent=2) + "\n"
    )
    (folder / "splits_final.json").write_text(json.dumps([split], indent=2) + "\n")
    with (folder / "cases.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["case", "sample_id", "split"])
        writer.writeheader()
        writer.writerows(cases)
    logger.info("wrote %s: %d train + %d val cases", folder, len(split["train"]), len(split["val"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
