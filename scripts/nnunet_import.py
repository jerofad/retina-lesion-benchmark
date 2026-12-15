"""Turn a finished nnU-Net training (fold 0) into a lesionbench run folder (lesionbench.models.nnunet).

    <out>/nnunet__<dataset>__s<seed>/
        config.yaml        the protocol config (data block as in every benchmark run) with the nnU-Net model
                           block and nnU-Net's own training settings (epochs, lr, batch size, ...)
        nnunet/            plans.json and dataset.json of the trained model (the wrapper builds the network
                           them), nnU-Net's training log, progress.png, debug.json, the job records
        best.pt            <- fold_0/checkpoint_best.pth  (nnU-Net's choice: best EMA pseudo-Dice on val)
        last.pt            <- fold_0/checkpoint_final.pth (the last epoch, 1000 by default)
        thresholds.json    per-lesion thresholds of best.pt
        history.csv        one row per epoch from nnU-Net's training log (losses, pseudo-Dice, lr, seconds)
        env.json           one session per SLURM job of the training, plus the import
        DONE

Both checkpoints get per-lesion logit thresholds (maximum pooled Dice) and a mean AUPR on our validation
split, computed by lesionbench.engine exactly as for every other model. Evaluate afterwards with
slurm/nnunet_evaluate.sbatch (scripts/evaluate_runs.py on ``nnunet__*``: ``eval/`` from best.pt,
``final_epoch/`` from last.pt).

Checks: training finished (checkpoint_final present, checkpoint_latest removed); the split nnU-Net trained
with (nnUNet_preprocessed/.../splits_final.json) is the exported train/val split and its log says it used it.

Needs nnunetv2: run in the nnU-Net environment (``LB_VENV``, slurm/env.sh).

Example:
    python scripts/nnunet_import.py idrid --seed 0 --dataset-id 901 --nnunet-root $LB_ROOT/outputs/nnunet \
        --out $LB_OUT
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch

from lesionbench.config import config_from_dict, dump_config, load_config
from lesionbench.engine import (
    _git_info,
    _loader,
    build_dataset,
    resolve_device,
    run_inference,
    thresholds_json,
)
from lesionbench.metrics import METRIC_VERSION
from lesionbench.models import build_model

logger = logging.getLogger("nnunet_import")

#: Training set (one dataset, or several joined with "+") -> the name in Dataset<ID>_<Name>
#: (as scripts/nnunet_export.py names it).
DATASET_NAMES = {"idrid": "IDRiD", "ddr": "DDR", "fgadr": "FGADR", "idrid+ddr+fgadr": "Combined"}
PROTOCOL = "configs/benchmark/unet.yaml"
#: Files of the trained model kept with the run (provenance).
COPIED = ("plans.json", "dataset.json", "dataset_fingerprint.json")
FOLD_COPIED = ("debug.json", "progress.png")
JOBS_FILE = "lesionbench_jobs.jsonl"  # written by slurm/nnunet_train.sbatch, one JSON line per job


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def history_rows(logging_state: dict, lesions: list[str]) -> list[dict]:
    """nnU-Net's per-epoch log -> history.csv rows (``val_mean_aupr`` empty: nnU-Net does not compute it)."""
    n = len(logging_state["train_losses"])
    starts, ends = logging_state["epoch_start_timestamps"], logging_state["epoch_end_timestamps"]
    rows = []
    for i in range(n):
        dice = logging_state["dice_per_class_or_region"][i]
        rows.append({
            "epoch": i + 1,
            "train_loss": float(logging_state["train_losses"][i]),
            "val_loss": float(logging_state["val_losses"][i]),
            "val_mean_aupr": "",
            "val_pseudo_dice": float(logging_state["mean_fg_dice"][i]),
            "val_ema_pseudo_dice": float(logging_state["ema_fg_dice"][i]),
            **{f"val_pseudo_dice_{lesion}": float(d) for lesion, d in zip(lesions, dice, strict=True)},
            "lr": float(logging_state["lrs"][i]),
            "seconds": round(ends[i] - starts[i], 1),
        })  # fmt: skip
    return rows


def check_split(raw: Path, preprocessed: Path, fold: Path) -> None:
    exported = json.loads((raw / "splits_final.json").read_text())
    used = json.loads((preprocessed / "splits_final.json").read_text())
    if [{k: sorted(v) for k, v in s.items()} for s in used] != [
        {k: sorted(v) for k, v in s.items()} for s in exported
    ]:
        raise SystemExit(
            f"{preprocessed}/splits_final.json differs from the exported split {raw}/splits_final.json"
        )
    logs = sorted(fold.glob("training_log_*.txt"))
    if not logs or not any("Using splits from existing split file" in log.read_text() for log in logs):
        raise SystemExit(f"no training log in {fold} says nnU-Net used splits_final.json")


def config_for(protocol: str, dataset: str, seed: int, out: Path, model_dir: Path, debug: dict, plans: dict,
               configuration: str, trainer: str, mirroring_axes, epochs: int) -> dict:  # fmt: skip
    config = load_config(protocol).to_dict()
    config.update(run_name=f"nnunet__{dataset}__s{seed}", seed=seed, output_dir=str(out))
    config["data"]["train"] = config["data"]["val"] = dataset.split("+")  # several: pooled, as exported
    config["model"] = {
        "arch": "nnunet",
        "encoder": "nnunet",
        "encoder_weights": None,
        "params": {
            "model_dir": str(model_dir),
            "lesions": list(config["data"]["lesions"]),
            "configuration": configuration,
            "trainer": trainer,
            "mirroring_axes": list(mirroring_axes) if mirroring_axes is not None else None,
            "tile_step_size": 0.5,
            "use_gaussian": True,
            "use_mirroring": True,
        },
    }
    config["loss"] = {
        "name": "nnunet",
        "note": "nnU-Net default for regions: soft Dice + BCE, deep supervision",
    }
    # nnU-Net's own training settings (documentation only; nothing here is trained by lesionbench).
    config["train"].update(
        epochs=epochs,
        batch_size=int(plans["configurations"][configuration]["batch_size"]),
        lr=float(debug.get("initial_lr", 1e-2)),
        weight_decay=float(debug.get("weight_decay", 3e-5)),
        encoder_lr_mult=1.0,
        warmup_epochs=0,
        grad_clip=12.0,
        amp=True,
    )
    return config


def validate(model, config, device, num_workers: int | None) -> tuple[dict, float]:
    """Thresholds and mean AUPR on the run's validation split, as training computes them every epoch."""
    data = build_dataset(
        config, config.data.val, ["val"], augment=False, max_samples=config.data.max_val_samples
    )
    workers = num_workers if num_workers is not None else config.data.num_workers
    loader = _loader(data, config.train.batch_size, False, workers, config.seed)
    store, _ = run_inference(model, loader, config.data.lesion_tuple, device, config.train.amp)
    return store.select_thresholds(), store.mean_aupr()


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("dataset", choices=sorted(DATASET_NAMES))
    parser.add_argument("--seed", type=int, required=True, help="repeat index (results_s<seed>)")
    parser.add_argument("--dataset-id", type=int, required=True)
    parser.add_argument(
        "--nnunet-root", type=Path, required=True, help="holds raw/, preprocessed/, results_s<k>/"
    )
    parser.add_argument("--out", type=Path, required=True, help="benchmark output folder (LB_OUT)")
    parser.add_argument("--config", default=PROTOCOL)
    parser.add_argument("--trainer", default="nnUNetTrainer")
    parser.add_argument("--plans", default="nnUNetPlans")
    parser.add_argument("--configuration", default="2d")
    parser.add_argument("--run-name", default=None, help="override nnunet__<dataset>__s<seed> (smoke runs)")
    parser.add_argument("--results-dir", type=Path, default=None, help="default: <root>/results_s<seed>")
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="replace an imported run folder")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )

    name = f"Dataset{args.dataset_id:03d}_{DATASET_NAMES[args.dataset]}"
    results = args.results_dir or args.nnunet_root / f"results_s{args.seed}"
    model_folder = results / name / f"{args.trainer}__{args.plans}__{args.configuration}"
    fold = model_folder / "fold_0"
    final, best = fold / "checkpoint_final.pth", fold / "checkpoint_best.pth"
    if not final.is_file() or not best.is_file():
        raise SystemExit(
            f"{fold}: checkpoint_final.pth / checkpoint_best.pth missing (training not finished?)"
        )
    if (fold / "checkpoint_latest.pth").exists():
        raise SystemExit(f"{fold}: checkpoint_latest.pth still there (training did not finish cleanly)")
    check_split(args.nnunet_root / "raw" / name, args.nnunet_root / "preprocessed" / name, fold)

    run_name = args.run_name or f"nnunet__{args.dataset}__s{args.seed}"
    run_dir = args.out / run_name
    if run_dir.exists():
        if not args.force:
            raise SystemExit(f"{run_dir} exists (use --force to replace it)")
        shutil.rmtree(run_dir)
    keep = run_dir / "nnunet"
    keep.mkdir(parents=True)
    for file in COPIED:
        if (model_folder / file).is_file():
            shutil.copy2(model_folder / file, keep / file)
    for file in [*FOLD_COPIED, JOBS_FILE, *(p.name for p in fold.glob("training_log_*.txt"))]:
        source = fold / file if (fold / file).is_file() else model_folder / file
        if source.is_file():
            shutil.copy2(source, keep / file)

    checkpoints = {"best.pt": best, "last.pt": final}
    loaded = {
        key: torch.load(path, map_location="cpu", weights_only=False) for key, path in checkpoints.items()
    }
    final_state = loaded["last.pt"]
    plans = json.loads((keep / "plans.json").read_text())
    debug = json.loads((keep / "debug.json").read_text()) if (keep / "debug.json").is_file() else {}
    raw = config_for(
        args.config, args.dataset, args.seed, args.out, keep, debug, plans, args.configuration,
        final_state["trainer_name"], final_state.get("inference_allowed_mirroring_axes"),
        final_state["current_epoch"],
    )  # fmt: skip
    raw["run_name"] = run_name
    config = config_from_dict(raw)
    dump_config(config, run_dir / "config.yaml")

    device = resolve_device(args.device or "auto")
    lesions = config.data.lesion_tuple
    summary = {}
    for key, path in checkpoints.items():
        state = loaded[key]
        model = build_model(
            config.model, num_classes=len(lesions), image_size=config.data.image_size, pretrained=False
        )
        model.network.load_state_dict(state["network_weights"])
        model.to(device).eval()
        thresholds, score = validate(model, config, device, args.num_workers)
        atomic_save(
            {
                "model": model.state_dict(),
                "config": config.to_dict(),
                "epoch": int(state["current_epoch"]),
                "val_mean_aupr": score,
                "thresholds": {lesion.value: t for lesion, t in thresholds.items()},  # logits
                "metric_version": METRIC_VERSION,
                "nnunet": {
                    "checkpoint": str(path),
                    "sha256": sha256(path),
                    "trainer_name": state["trainer_name"],
                    "best_ema_pseudo_dice": state.get("_best_ema"),
                    "init_args": {k: v for k, v in state["init_args"].items() if k != "plans"},
                },
            },
            run_dir / key,
        )
        summary[key] = (int(state["current_epoch"]), score, thresholds)
        logger.info("%s <- %s: epoch %d, val mean AUPR %.4f, thresholds %s", key, path.name,
                    state["current_epoch"],
                    score, " ".join(f"{k.value}={v:.2f}" for k, v in thresholds.items()))  # fmt: skip
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    best_epoch, best_score, best_thresholds = summary["best.pt"]
    (run_dir / "thresholds.json").write_text(thresholds_json(best_thresholds, epoch=best_epoch))
    regions = [
        k
        for k in json.loads((keep / "dataset.json").read_text())["labels"]
        if k not in ("background", "ignore")
    ]
    rows = history_rows(final_state["logging"], regions)  # nnU-Net logs region Dice in dataset.json order
    with (run_dir / "history.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    sessions = []
    if (keep / JOBS_FILE).is_file():
        sessions = [json.loads(line) for line in (keep / JOBS_FILE).read_text().splitlines() if line.strip()]
    finished = datetime.fromtimestamp(final_state["logging"]["epoch_end_timestamps"][-1]).astimezone()
    if sessions:
        sessions[-1]["finished"] = finished.isoformat(timespec="seconds")
    sessions.append({
        "imported": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": ["scripts/nnunet_import.py", *sys.argv[1:]],
        "git": _git_info(),
        "slurm": {k: v for k, v in os.environ.items() if k in ("SLURM_JOB_ID", "SLURM_JOB_NAME")},
    })  # fmt: skip
    (run_dir / "env.json").write_text(json.dumps({"sessions": sessions}, indent=2))
    (run_dir / "DONE").write_text(json.dumps({
        "finished": finished.isoformat(timespec="seconds"),
        "epochs": int(final_state["current_epoch"]),
        "best_epoch": best_epoch,
        "best_val_mean_aupr": best_score,
        "best_selected_by": "nnU-Net (EMA pseudo-Dice on the validation split)",
        "evaluated": [],
        "metric_version": METRIC_VERSION,
    }, indent=2))  # fmt: skip
    logger.info("imported %s -> %s", model_folder, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
