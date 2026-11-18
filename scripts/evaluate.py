"""Evaluate a trained checkpoint on any dataset/split.

Thresholds come from the checkpoint; for a checkpoint that predates the current metric version they are
re-selected on its validation set (see lesionbench.engine.evaluate_checkpoint).

Example:
    python scripts/evaluate.py outputs/smoke_unet_idrid/best.pt --dataset diaretdb1 --splits test
"""

from __future__ import annotations

import argparse
import logging
import sys

from lesionbench.engine import evaluate_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--out-dir", default=None, help="default: <checkpoint dir>/eval")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--data-root", default=None, help="override the data root stored in the checkpoint")
    parser.add_argument("--manifests", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    evaluate_checkpoint(
        args.checkpoint,
        args.dataset,
        args.splits,
        out_dir=args.out_dir,
        max_samples=args.max_samples,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        data_root=args.data_root,
        manifests=args.manifests,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
