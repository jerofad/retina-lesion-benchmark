"""Evaluate every finished run (``DONE`` + a checkpoint) on the datasets/splits it has no current results for.

Uses:

- a test set that arrives after training (e.g. DIARETDB1), or a new external test set for all runs;
- upgrading results to the current metric version (``lesionbench.metrics.METRIC_VERSION``) with
  ``--upgrade-metric``: every result folder of an older version is moved out of ``eval/`` (version 1 to
  ``eval_v1_probbins/``, never deleted), then the requested datasets are evaluated again.

``eval/`` never mixes metric versions: a run whose ``eval/`` still holds older results is refused (and
reported) unless ``--upgrade-metric`` is given.

Thresholds: a checkpoint written with the current metric version supplies its own, exactly as in the
evaluation at the end of training. An older checkpoint holds probability thresholds picked on the old grid,
so thresholds are re-selected once per run on its validation set (as training selects them), cached in
``eval/val_thresholds.json`` and reused for every test set.

Another checkpoint: ``--checkpoint last.pt --eval-dir final_epoch`` scores each run's final-epoch weights
(no epoch selection) into ``<run>/final_epoch/`` instead of ``<run>/eval/``, with thresholds re-selected on
validation for those weights. The folder name must not start with ``eval`` (scripts/collect_results.py reads
every ``eval*`` folder as best-checkpoint results); collect it with ``collect_results.py --eval-dir``.

Run it from the repository root (checkpoint configs hold paths relative to it).

Examples:
    python scripts/evaluate_runs.py /scratch/$USER/Retina-Lesion-Segmentation/outputs/benchmark \
        --dataset diaretdb1 --splits test
    python scripts/evaluate_runs.py /scratch/$USER/Retina-Lesion-Segmentation/outputs/benchmark \
        --dataset idrid ddr fgadr diaretdb1 --splits test --upgrade-metric --runs 'unet__*'
    python scripts/evaluate_runs.py /scratch/$USER/Retina-Lesion-Segmentation/outputs/benchmark \
        --dataset idrid ddr fgadr diaretdb1 --splits test --checkpoint last.pt --eval-dir final_epoch
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

import torch

from lesionbench.data import Lesion
from lesionbench.engine import (
    checkpoint_metric_version,
    evaluate_checkpoint,
    load_checkpoint,
    load_thresholds_json,
    resolve_device,
    select_validation_thresholds,
    thresholds_json,
)
from lesionbench.metrics import METRIC_VERSION

logger = logging.getLogger("evaluate_runs")

VAL_THRESHOLDS = "val_thresholds.json"


def old_results_dir(version: int) -> str:
    """Where ``--upgrade-metric`` moves result folders of an older metric version (inside the run folder)."""
    return "eval_v1_probbins" if version == 1 else f"eval_v{version}"


def results_version(folder: Path) -> int | None:
    """Metric version of a result folder (1 when not recorded); None if it has no complete summary.csv."""
    path = folder / "summary.csv"
    if not path.is_file() or path.stat().st_size == 0:
        return None
    with path.open(newline="") as file:
        row = next(csv.DictReader(file), None)
    if row is None:
        return None
    return int(row.get("metric_version") or 1)


def validation_thresholds(run: Path, epoch: int, args: argparse.Namespace) -> dict[Lesion, float]:
    """Thresholds re-selected on the run's validation set, cached in <eval-dir>/val_thresholds.json."""
    path = run / args.eval_dir / VAL_THRESHOLDS
    if path.is_file():
        thresholds, info = load_thresholds_json(path)
        if (
            info.get("metric_version") == METRIC_VERSION
            and info.get("checkpoint_epoch") == epoch
            and info.get("checkpoint", "best.pt") == args.checkpoint
        ):
            logger.info("%s: thresholds from %s", run.name, path)
            return thresholds
        logger.info("%s: %s is stale (%s); selecting again", run.name, path, info)
    device = resolve_device(args.device or "auto")
    model, config, _ = load_checkpoint(run / args.checkpoint, device)
    thresholds = select_validation_thresholds(model, config, device, num_workers=args.num_workers)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = thresholds_json(
        thresholds,
        checkpoint=args.checkpoint,
        checkpoint_epoch=epoch,
        source="reselected_on_val",
        val_datasets=list(config.data.val),
    )
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    logger.info(
        "%s: thresholds re-selected on %s: %s", run.name, "+".join(config.data.val),
        " ".join(f"{k.value}={v:.2f}" for k, v in thresholds.items()),
    )  # fmt: skip
    return thresholds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("outputs", type=Path, help="folder holding one sub-folder per run")
    parser.add_argument("--dataset", nargs="+", required=True, help="one or more datasets")
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--runs", default="*", help="glob on run names, e.g. 'unet__*'")
    parser.add_argument("--force", action="store_true", help="re-evaluate even if current results exist")
    parser.add_argument(
        "--upgrade-metric",
        action="store_true",
        help=f"move results of older metric versions out of eval/, then evaluate (version {METRIC_VERSION})",
    )
    parser.add_argument("--checkpoint", default="best.pt", help="checkpoint file inside each run folder")
    parser.add_argument(
        "--eval-dir", default="eval", help="result folder inside each run folder (default eval)"
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if Path(args.eval_dir).is_absolute() or ".." in Path(args.eval_dir).parts:
        parser.error("--eval-dir must be a folder name inside the run folder")
    if args.eval_dir != "eval" and Path(args.eval_dir).parts[0].startswith("eval"):
        parser.error("--eval-dir must not start with 'eval' (collect_results reads every eval* folder)")
    if args.upgrade_metric and args.eval_dir != "eval":
        parser.error("--upgrade-metric only applies to eval/")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )

    runs = sorted(p for p in args.outputs.glob(args.runs) if (p / args.checkpoint).is_file())
    failed, evaluated = [], 0
    for run in runs:
        if not (run / "DONE").is_file():
            logger.info("skip %s: not finished", run.name)
            continue
        eval_dir = run / args.eval_dir
        old = {}
        if eval_dir.is_dir():
            for folder in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
                version = results_version(folder)
                if version is not None and version != METRIC_VERSION:
                    old[folder] = version
        if old and not args.upgrade_metric:
            logger.error(
                "%s: %s/ holds metric version %s results (%s); rerun with --upgrade-metric",
                run.name, args.eval_dir, sorted(set(old.values())), " ".join(p.name for p in old),
            )  # fmt: skip
            failed.append(run.name)
            continue
        todo = {}
        for dataset in args.dataset:
            splits = [
                s
                for s in args.splits
                if args.force
                or results_version(eval_dir / f"{dataset}_{s}") != METRIC_VERSION
                or eval_dir / f"{dataset}_{s}" in old
            ]
            if splits:
                todo[dataset] = splits
        if not todo and not old:
            continue
        if args.dry_run:
            for folder, version in old.items():
                logger.info("would move %s -> %s", folder, run / old_results_dir(version) / folder.name)
            logger.info("would evaluate %s on %s", run.name, todo)
            continue
        try:
            for folder, version in old.items():
                target = run / old_results_dir(version) / folder.name
                if target.exists():
                    raise FileExistsError(f"{target} exists; not overwriting it with {folder}")
                target.parent.mkdir(exist_ok=True)
                folder.rename(target)
                logger.info("%s: moved %s (metric version %d) -> %s", run.name, folder.name, version, target)
            checkpoint = torch.load(run / args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
            epoch, version = checkpoint["epoch"], checkpoint_metric_version(checkpoint)
            del checkpoint
            thresholds = None  # current-version checkpoints supply their own
            if version != METRIC_VERSION and todo:
                thresholds = validation_thresholds(run, epoch, args)
            for dataset, splits in todo.items():
                evaluate_checkpoint(
                    run / args.checkpoint, dataset, splits, out_dir=eval_dir, device=args.device,
                    num_workers=args.num_workers, thresholds=thresholds, threshold_source="reselected_on_val",
                )  # fmt: skip
            evaluated += 1
        except Exception:
            logger.exception("evaluating %s failed", run.name)
            failed.append(run.name)
    logger.info("%d runs evaluated, %d failed", evaluated, len(failed))
    if failed:
        logger.error("failed: %s", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
