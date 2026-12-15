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

Degraded test images (docs/QUALITY_ROBUSTNESS_PLAN.md, Part C): ``--degradation all`` (or tags such as
``blur-s2``; ``none`` = identity check) with ``--degradations-file configs/quality/degradations.json`` writes
``<dataset>_<split>__<tag>/`` folders. ``--thresholds-from final_epoch`` then gives every condition exactly
the thresholds of that clean evaluation: the run's own checkpoint thresholds (current metric version) or
the cache ``<run>/final_epoch/val_thresholds.json`` (older checkpoints). It refuses a run whose cache is
missing or stale instead of re-selecting.

Result folders are complete only if ``lesionbench.results.folder_status`` says so (all three files,
consistent rows and histogram IDs, one metric version); incomplete ones are re-evaluated. The threshold cache
records the checkpoint's epoch, validation AUPR, file size and modification time, and is reused only while
all of them match. A cache written before these were recorded is reused if its epoch and checkpoint match
and it is newer than the checkpoint file.

Run it from the repository root (checkpoint configs hold paths relative to it).

Examples:
    python scripts/evaluate_runs.py /scratch/$USER/Retina-Lesion-Segmentation/outputs/benchmark \
        --dataset diaretdb1 --splits test
    python scripts/evaluate_runs.py /scratch/$USER/Retina-Lesion-Segmentation/outputs/benchmark \
        --dataset idrid ddr fgadr diaretdb1 --splits test --upgrade-metric --runs 'unet__*'
    python scripts/evaluate_runs.py /scratch/$USER/Retina-Lesion-Segmentation/outputs/benchmark \
        --dataset idrid ddr fgadr diaretdb1 --splits test --checkpoint last.pt --eval-dir final_epoch
    python scripts/evaluate_runs.py /scratch/$USER/Retina-Lesion-Segmentation/outputs/benchmark \
        --dataset ddr --runs '*__ddr__*' --checkpoint last.pt --eval-dir degraded \
        --thresholds-from final_epoch --degradation all --degradations-file configs/quality/degradations.json
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import sys
from pathlib import Path

import torch

from lesionbench.data import Lesion
from lesionbench.data.degrade import resolve_degradations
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
from lesionbench.results import folder_status, is_result_folder_name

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


def checkpoint_fingerprint(path: Path, checkpoint: dict) -> dict:
    """What a cached threshold file must match to belong to this checkpoint file."""
    stat = path.stat()
    return {
        "checkpoint": path.name,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_val_mean_aupr": float(checkpoint.get("val_mean_aupr", math.nan)),
        "checkpoint_size": stat.st_size,
        "checkpoint_mtime_ns": stat.st_mtime_ns,
    }


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def cache_problem(path: Path, info: dict, fingerprint: dict) -> str | None:
    """Why the thresholds cached at ``path`` (fields ``info``) do not belong to the checkpoint, or None."""
    if info.get("metric_version") != METRIC_VERSION:
        return f"metric version {info.get('metric_version')}"
    if info.get("checkpoint", "best.pt") != fingerprint["checkpoint"]:
        return f"written for {info.get('checkpoint', 'best.pt')}"
    if info.get("checkpoint_epoch") != fingerprint["checkpoint_epoch"]:
        return f"epoch {info.get('checkpoint_epoch')} != {fingerprint['checkpoint_epoch']}"
    keys = ("checkpoint_val_mean_aupr", "checkpoint_size", "checkpoint_mtime_ns")
    if all(k in info for k in keys):
        changed = [k for k in keys if not _same(info[k], fingerprint[k])]
        return f"checkpoint changed ({', '.join(changed)})" if changed else None
    # Written before the file fingerprint was recorded: valid if written after the checkpoint file.
    if path.stat().st_mtime_ns < fingerprint["checkpoint_mtime_ns"]:
        return "older than the checkpoint file"
    return None


def cached_thresholds(path: Path, fingerprint: dict) -> tuple[dict[Lesion, float] | None, str]:
    """The thresholds cached at ``path`` if they belong to the checkpoint, else ``(None, reason)``."""
    if not path.is_file():
        return None, "missing"
    thresholds, info = load_thresholds_json(path)
    problem = cache_problem(path, info, fingerprint)
    return (None, problem) if problem else (thresholds, "")


def validation_thresholds(run: Path, fingerprint: dict, args: argparse.Namespace) -> dict[Lesion, float]:
    """Thresholds re-selected on the run's validation set, cached in <eval-dir>/val_thresholds.json."""
    path = run / args.eval_dir / VAL_THRESHOLDS
    thresholds, problem = cached_thresholds(path, fingerprint)
    if thresholds is not None:
        logger.info("%s: thresholds from %s", run.name, path)
        return thresholds
    if problem != "missing":
        logger.info("%s: %s is stale (%s); selecting again", run.name, path, problem)
    device = resolve_device(args.device or "auto")
    model, config, _ = load_checkpoint(run / args.checkpoint, device)
    thresholds = select_validation_thresholds(model, config, device, num_workers=args.num_workers)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = thresholds_json(
        thresholds,
        **fingerprint,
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
    parser.add_argument(
        "--degradation",
        nargs="+",
        default=None,
        help="degraded images: tags such as blur-s2, 'none' (identity), 'all' (needs --degradations-file)",
    )
    parser.add_argument("--degradations-file", type=Path, default=None, help="calibrated severities (JSON)")
    parser.add_argument(
        "--thresholds-from",
        default=None,
        help="use exactly the thresholds of the evaluation in <run>/DIR (e.g. final_epoch); refuse if stale",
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
    try:
        degradations = (
            resolve_degradations(args.degradation, args.degradations_file) if args.degradation else []
        )
    except ValueError as error:
        parser.error(str(error))
    if degradations and args.eval_dir in ("eval", "final_epoch"):
        parser.error("degraded results need their own --eval-dir (e.g. degraded)")
    if args.thresholds_from and args.thresholds_from == args.eval_dir:
        parser.error("--thresholds-from must name another evaluation folder")
    suffixes = [f"__{d.tag}" for d in degradations] or [""]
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
            for folder in sorted(
                p for p in eval_dir.iterdir() if p.is_dir() and is_result_folder_name(p.name)
            ):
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
            splits = []
            for s in args.splits:
                folders = [eval_dir / f"{dataset}_{s}{suffix}" for suffix in suffixes]
                needed = args.force or any(folder in old for folder in folders)
                for folder in folders:
                    status = folder_status(folder)
                    if not (status.complete and status.metric_version == METRIC_VERSION):
                        needed = True
                        if folder.exists():
                            reason = status.reason or f"metric version {status.metric_version}"
                            logger.info(
                                "%s: %s incomplete (%s); evaluating again", run.name, folder.name, reason
                            )
                if needed:
                    splits.append(s)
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
            fingerprint = checkpoint_fingerprint(run / args.checkpoint, checkpoint)
            version = checkpoint_metric_version(checkpoint)
            del checkpoint
            thresholds = None  # current-version checkpoints supply their own
            if version != METRIC_VERSION and todo:
                if args.thresholds_from:
                    source = run / args.thresholds_from / VAL_THRESHOLDS
                    thresholds, problem = cached_thresholds(source, fingerprint)
                    if thresholds is None:
                        raise RuntimeError(f"no usable thresholds in {source} ({problem}); not re-selecting")
                    logger.info("%s: thresholds from %s", run.name, source)
                else:
                    thresholds = validation_thresholds(run, fingerprint, args)
            for dataset, splits in todo.items():
                evaluate_checkpoint(
                    run / args.checkpoint, dataset, splits, out_dir=eval_dir, device=args.device,
                    num_workers=args.num_workers, thresholds=thresholds, threshold_source="reselected_on_val",
                    degradations=degradations or None,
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
