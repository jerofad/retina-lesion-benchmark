"""Collect the results of every run into tidy CSVs and report which runs are finished, running or failed.

Writes to ``--out`` (default ``<outputs>/results``):

    summary_all.csv     every eval/<dataset>_<split>/summary.csv, one row per run x test set x lesion
    per_image_all.csv   every per_image.csv, one row per run x image x lesion
    seeds_mean_sd.csv   mean, sd and n over seeds per model x training set x test set x lesion
    runs_status.csv     one row per run: state, epochs done, best epoch / val AUPR, SLURM state, evaluations

Every row gets a ``model`` column: the run-name prefix before ``__`` (``<model>__<dataset>__s<seed>``).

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

METRICS = ("aupr", "dice", "dice_mean_image", "aupr_mean_image", "iou", "sensitivity", "specificity",
           "roc_auc", "image_auroc")  # fmt: skip
GROUP = ("model", "train_datasets", "eval_dataset", "eval_split", "lesion")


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
    args = parser.parse_args()
    out = args.out or args.outputs / "results"
    out.mkdir(parents=True, exist_ok=True)

    names = {p.name for p in args.outputs.iterdir() if p.is_dir() and (p / "config.yaml").is_file()}
    if args.runlist:
        with args.runlist.open(newline="") as file:
            names |= {row["run_name"] for row in csv.DictReader(file, delimiter="\t")}
    slurm = slurm_states()
    status = [run_status(args.outputs / name, slurm) for name in sorted(names)]

    summary, per_image = [], []
    for name in sorted(names):
        for folder in sorted((args.outputs / name / "eval").glob("*")):
            summary += [{"model": model_name(name), **r} for r in read_csv(folder / "summary.csv")]
            per_image += [{"model": model_name(name), **r} for r in read_csv(folder / "per_image.csv")]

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
    print(f"{len(summary)} summary rows from {len({r['run_name'] for r in summary})} runs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
