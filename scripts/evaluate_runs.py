"""Evaluate every finished run (``DONE`` + ``best.pt``) on a dataset/split it has not been evaluated on yet.

Used when a test set arrives after training (e.g. DIARETDB1), or to add a new external test set to all
runs. Thresholds come from each checkpoint, exactly as in the evaluation at the end of training.
Run it from the repository root (checkpoint configs hold paths relative to it).

Example:
    python scripts/evaluate_runs.py /scratch/$USER/Retina-Lesion-Segmentation/outputs/benchmark \
        --dataset diaretdb1 --splits test
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from lesionbench.engine import evaluate_checkpoint

logger = logging.getLogger("evaluate_runs")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("outputs", type=Path, help="folder holding one sub-folder per run")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--runs", default="*", help="glob on run names, e.g. 'unet__*'")
    parser.add_argument("--force", action="store_true", help="re-evaluate even if results exist")
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )

    runs = sorted(p for p in args.outputs.glob(args.runs) if (p / "best.pt").is_file())
    todo, failed = [], []
    for run in runs:
        if not (run / "DONE").is_file():
            logger.info("skip %s: not finished", run.name)
            continue
        splits = [
            s
            for s in args.splits
            if args.force or not (run / "eval" / f"{args.dataset}_{s}" / "summary.csv").is_file()
        ]
        if splits:
            todo.append((run, splits))
    logger.info("%d finished runs need %s/%s", len(todo), args.dataset, "+".join(args.splits))
    for run, splits in todo:
        if args.dry_run:
            logger.info("would evaluate %s on %s", run.name, splits)
            continue
        try:
            evaluate_checkpoint(
                run / "best.pt", args.dataset, splits, device=args.device, num_workers=args.num_workers
            )
        except Exception:
            logger.exception("evaluating %s failed", run.name)
            failed.append(run.name)
    if failed:
        logger.error("%d runs failed: %s", len(failed), ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
