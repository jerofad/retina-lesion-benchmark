"""Collect the results of every run into tidy CSVs and report which runs are finished, running or failed.

Writes to ``--out`` (default ``<outputs>/results``):

    summary_all.csv     every eval/<dataset>_<split>/summary.csv, one row per run x test set x lesion
    per_image_all.csv   every per_image.csv, one row per run x image x lesion
    seeds_mean_sd.csv   mean, sd and n over seeds per model x training set x test set x lesion
    runs_status.csv     one row per run: state, epochs done, best epoch / val AUPR, SLURM state, evaluations

Every row gets a ``model`` column: the run-name prefix before ``__`` (``<model>__<dataset>__s<seed>``).

Only results of one metric version are collected (``--metric-version``, default the current
``lesionbench.metrics.METRIC_VERSION``), so tables never mix versions. Result folders are read from every
``eval*`` folder of a run (``eval/`` and e.g. ``eval_v1_probbins/``, where scripts/evaluate_runs.py
--upgrade-metric moves old results); rows without a ``metric_version`` column are version 1. Tables of an
older version go to ``<outputs>/results_metric_v<N>`` unless ``--out`` is given.

``--eval-dir NAME`` collects only ``<run>/NAME/`` instead, e.g. the final-epoch results written by
``evaluate_runs.py --checkpoint last.pt --eval-dir final_epoch``; its tables go to ``<outputs>/results_NAME``.

Only complete result folders are collected (``lesionbench.results.folder_status``); incomplete ones and
leftover ``.partial`` folders are skipped and reported. Results on degraded images
(``<dataset>_<split>__<tag>``, e.g. ``--eval-dir degraded``) carry ``degradation`` and
``degradation_severity`` columns; rows without them are clean (``none`` / ``0``), and both columns are part
of every row key and seed group.

Example:
    python scripts/collect_results.py /scratch/$USER/Retina-Lesion-Segmentation/outputs/benchmark \
        --runlist runs/benchmark.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from lesionbench.metrics import METRIC_VERSION
from lesionbench.results import folder_status, is_result_folder_name

METRICS = ("aupr", "dice", "dice_mean_image", "aupr_mean_image", "iou", "sensitivity", "specificity",
           "roc_auc", "image_auroc")  # fmt: skip
GROUP = (
    "model",
    "train_datasets",
    "eval_dataset",
    "eval_split",
    "degradation",
    "degradation_severity",
    "lesion",
)


def read_csv(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def model_name(run_name: str) -> str:
    return run_name.split("__")[0]


def row_version(row: dict) -> int:
    """Metric version of a result row; rows written before versions were recorded are version 1."""
    return int(row.get("metric_version") or 1)


def result_folders(run: Path, eval_dir: str | None = None) -> list[Path]:
    """Every ``<dataset>_<split>`` folder under the run's ``eval*`` folders, or under ``eval_dir`` only."""
    parents = [run / eval_dir] if eval_dir else sorted(run.glob("eval*"))
    return [
        folder
        for parent in parents
        if parent.is_dir()
        for folder in sorted(p for p in parent.iterdir() if p.is_dir() and is_result_folder_name(p.name))
    ]


def with_degradation(row: dict) -> dict:
    """Clean results have no degradation columns: fill them in as ``none`` / ``0``."""
    return {**row, "degradation": row.get("degradation") or "none",
            "degradation_severity": row.get("degradation_severity") or "0"}  # fmt: skip


def slurm_states() -> dict[str, str]:
    """Job name -> SLURM state of the user's queued/running jobs (empty without SLURM)."""
    if not shutil.which("squeue"):
        return {}
    result = subprocess.run(
        ["squeue", "--me", "-h", "-o", "%j|%T"], capture_output=True, text=True, check=False
    )
    return dict(line.split("|", 1) for line in result.stdout.splitlines() if "|" in line)


def run_status(run: Path, slurm: dict[str, str]) -> dict:
    history = read_csv(run / "history.csv")
    epochs_total = None
    if (run / "config.yaml").is_file():
        import yaml

        epochs_total = (
            (yaml.safe_load((run / "config.yaml").read_text()) or {}).get("train", {}).get("epochs")
        )
    done = json.loads((run / "DONE").read_text()) if (run / "DONE").is_file() else None
    sessions = json.loads((run / "env.json").read_text())["sessions"] if (run / "env.json").is_file() else []
    if done:
        state = "done"
    elif run.name in slurm:
        state = slurm[run.name].lower()
    elif history or sessions:
        state = "incomplete"  # not finished and not in the queue: failed or killed
    else:
        state = "not started"
    scores = [
        (float(r["val_mean_aupr"]), int(r["epoch"])) for r in history if r["val_mean_aupr"] not in ("", "nan")
    ]
    best = max(scores) if scores else (math.nan, None)
    evaluated = sorted(p.name for p in (run / "eval").glob("*") if (p / "summary.csv").is_file())
    versions = set()
    for folder in (run / "eval").glob("*"):
        rows = read_csv(folder / "summary.csv")
        if rows:
            versions.add(row_version(rows[0]))
    return {
        "run_name": run.name,
        "model": model_name(run.name),
        "state": state,
        "slurm_state": slurm.get(run.name, ""),
        "epochs_done": len(history),
        "epochs_total": epochs_total,
        "best_epoch": done["best_epoch"] if done else best[1],
        "best_val_mean_aupr": done["best_val_mean_aupr"] if done else best[0],
        "mean_epoch_seconds": round(statistics.mean(float(r["seconds"]) for r in history), 1)
        if history
        else None,
        "peak_mem_gb": max((float(r.get("peak_mem_gb") or "nan") for r in history), default=None),
        "evaluated": " ".join(evaluated),
        "eval_metric_versions": " ".join(str(v) for v in sorted(versions)),
        "sessions": len(sessions),
        "slurm_jobs": " ".join(s.get("slurm", {}).get("SLURM_JOB_ID", "") for s in sessions).strip(),
        "git_commit": (sessions[-1].get("git") or {}).get("commit", "")[:10] if sessions else "",
        "git_dirty": (sessions[-1].get("git") or {}).get("dirty", "") if sessions else "",
    }


def seed_table(summary: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in summary:
        groups[tuple(row[k] for k in GROUP)].append(row)
    table = []
    for key, rows in sorted(groups.items()):
        out = dict(zip(GROUP, key, strict=True))
        out["n_runs"] = len(rows)
        out["seeds"] = " ".join(sorted(r["seed"] for r in rows))
        for metric in METRICS:
            values = [float(r[metric]) for r in rows if r.get(metric) not in (None, "", "nan")]
            out[f"{metric}_mean"] = statistics.mean(values) if values else math.nan
            out[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else math.nan
        table.append(out)
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("outputs", type=Path, help="folder holding one sub-folder per run")
    parser.add_argument(
        "--runlist", type=Path, default=None, help="TSV with a run_name column (lists runs not started yet)"
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--metric-version",
        type=int,
        default=METRIC_VERSION,
        help="collect results of this metric version only",
    )
    parser.add_argument(
        "--eval-dir", default=None, help="collect only <run>/EVAL_DIR/ (e.g. final_epoch) instead of eval*"
    )
    args = parser.parse_args()
    version = args.metric_version
    default_out = "results" if not args.eval_dir else f"results_{args.eval_dir.replace('/', '_')}"
    if version != METRIC_VERSION:
        default_out += f"_metric_v{version}"
    out = args.out or args.outputs / default_out
    out.mkdir(parents=True, exist_ok=True)

    names = {p.name for p in args.outputs.iterdir() if p.is_dir() and (p / "config.yaml").is_file()}
    if args.runlist:
        with args.runlist.open(newline="") as file:
            names |= {row["run_name"] for row in csv.DictReader(file, delimiter="\t")}
    slurm = slurm_states()
    status = [run_status(args.outputs / name, slurm) for name in sorted(names)]

    summary, per_image, other_versions, incomplete = [], [], defaultdict(set), []
    for name in sorted(names):
        run_dir = args.outputs / name
        parents = [run_dir / args.eval_dir] if args.eval_dir else sorted(run_dir.glob("eval*"))
        leftovers = [p for parent in parents if parent.is_dir() for p in parent.iterdir()
                     if p.is_dir() and not is_result_folder_name(p.name)]  # fmt: skip
        incomplete += [(p, "temporary folder of an interrupted evaluation") for p in leftovers]
        for folder in result_folders(run_dir, args.eval_dir):
            state = folder_status(folder)
            if not state.complete:
                incomplete.append((folder, state.reason))
                continue
            rows = read_csv(folder / "summary.csv")
            if not rows:
                continue
            if row_version(rows[0]) != version:
                other_versions[row_version(rows[0])].add(name)
                continue
            summary += [with_degradation({"model": model_name(name), **r}) for r in rows]
            per_image += [
                with_degradation({"model": model_name(name), **r}) for r in read_csv(folder / "per_image.csv")
            ]
    for folder, reason in incomplete:
        print(f"WARNING: skipped incomplete result folder {folder}: {reason}")
    duplicates = defaultdict(int)
    for row in summary:
        key = ("run_name", "eval_dataset", "eval_split", "degradation", "degradation_severity", "lesion")
        duplicates[tuple(row[k] for k in key)] += 1
    clashes = sorted(key for key, n in duplicates.items() if n > 1)
    if clashes:
        print(f"ERROR: {len(clashes)} results appear twice in metric version {version}, e.g. {clashes[0]}")
        return 1

    write_csv(out / "runs_status.csv", status)
    if summary:
        write_csv(out / "summary_all.csv", summary)
        write_csv(out / "per_image_all.csv", per_image)
        write_csv(out / "seeds_mean_sd.csv", seed_table(summary))

    counts = defaultdict(int)
    for row in status:
        counts[row["state"]] += 1
    print(f"{len(status)} runs: " + ", ".join(f"{state} {n}" for state, n in sorted(counts.items())))
    for row in status:
        if row["state"] == "incomplete":
            print(f"  incomplete (failed or killed?): {row['run_name']} after {row['epochs_done']} epochs")
    runs_collected = len({r["run_name"] for r in summary})
    print(f"{len(summary)} summary rows (metric version {version}) from {runs_collected} runs -> {out}")
    if not summary:
        print(f"  no metric version {version} results: tables already in {out}, if any, were not updated")
    for other, runs in sorted(other_versions.items()):
        print(f"  skipped results of metric version {other} from {len(runs)} runs (--metric-version {other})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
