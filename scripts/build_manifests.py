"""Index the raw datasets and write one CSV manifest per dataset.

Example:
    python scripts/build_manifests.py --data-root data/raw
    python scripts/build_manifests.py --data-root /mnt/data/retina --datasets idrid ddr
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from lesionbench.data import SOURCES, SampleRecord, Split, SplitPolicy, get_source, write_manifest
from lesionbench.data.lesions import Lesion
from lesionbench.data.sources import DatasetNotFoundError

logger = logging.getLogger("build_manifests")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        "--data-root", type=Path, required=True, help="folder holding one sub-folder per dataset"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--datasets", nargs="+", choices=sorted(SOURCES), default=sorted(SOURCES))
    parser.add_argument("--seed", type=int, default=SplitPolicy.seed)
    parser.add_argument("--val-fraction", type=float, default=SplitPolicy.val_fraction)
    parser.add_argument("--test-fraction", type=float, default=SplitPolicy.test_fraction)
    return parser.parse_args()


def summarise(records: list[SampleRecord]) -> str:
    splits = Counter(record.split for record in records)
    split_text = ", ".join(f"{split.value}={splits[split]}" for split in Split if splits[split])
    masks = Counter(lesion for record in records for lesion in record.masks)
    mask_text = ", ".join(f"{lesion.value}={masks[lesion]}" for lesion in Lesion if masks[lesion])
    return f"{len(records)} images ({split_text}); images with mask file: {mask_text or 'none'}"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    policy = SplitPolicy(args.val_fraction, args.test_fraction, args.seed)

    written = 0
    for name in args.datasets:
        try:
            records = get_source(name, split_policy=policy).index(args.data_root)
        except DatasetNotFoundError as error:
            logger.warning("skipping %s: %s", name, error)
            continue
        path = args.out_dir / f"{name}.csv"
        write_manifest(records, path)
        logger.info("%-10s -> %s | %s", name, path, summarise(records))
        written += 1

    if written == 0:
        logger.error("No dataset found under %s", args.data_root)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
