"""Training loop and evaluation, shared by every model and dataset.

Protocol (docs/EXPERIMENTAL_PLAN.md, Phase 2): AdamW + (warmup) cosine schedule, AMP on CUDA,
checkpoint chosen by mean validation AUPR over lesions, per-lesion threshold chosen on validation
(max pooled Dice) and frozen for every test set.

Run directory layout (``<output_dir>/<run_name>/``)::

    config.yaml        resolved config
    env.json           provenance of every training session (git commit, versions, GPU, SLURM job)
    train.log          log (appended to when a run is resumed)
    history.csv        one row per epoch (loss, val AUPR per lesion, val median max probability per lesion,
                       lr, time, peak GPU memory)
    best.pt            best checkpoint (model state, config, logit thresholds, epoch, metric version)
    last.pt            resumable checkpoint (+ optimizer/scheduler/scaler state and history); after the
                       last epoch the optimizer state is dropped
    thresholds.json    per-lesion thresholds of best.pt (logit and probability)
    eval/<dataset>_<split>/per_image.csv   one row per image x lesion (tidy)
    eval/<dataset>_<split>/summary.csv     one row per lesion
    eval/<dataset>_<split>/histograms.npz  per-image logit histograms (for bootstrap etc.)
    <eval-dir>/<dataset>_<split>__<degradation>/  the same, on synthetically degraded test images
                       (evaluate_checkpoint(degradations=...); lesionbench/data/degrade.py)

Each result folder is written into ``<name>.partial/`` and swapped in only when complete
(lesionbench/results.py), so an interrupted evaluation never leaves a half-written folder behind.
    eval/val_thresholds.json  thresholds re-selected on validation for a checkpoint that predates the
                       current metric version (written by scripts/evaluate_runs.py --upgrade-metric)
    DONE               written once training and every evaluation target have finished

Every result file records the metric version (``lesionbench.metrics.METRIC_VERSION``); results of different
versions are never mixed (a run cannot resume from a ``last.pt`` of another version).

Randomness: model init uses ``config.seed``; shuffling and augmentation of epoch ``e`` are seeded from
``(config.seed, e)`` alone, with a different stream per DataLoader worker. A resumed run therefore sees
the same batches as an uninterrupted one.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
import socket
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from lesionbench.config import ExperimentConfig, config_from_dict, dump_config
from lesionbench.data import (
    FundusPreprocessor,
    Lesion,
    LesionSegmentationDataset,
    build_train_augmentation,
    load_records,
)
from lesionbench.data.degrade import NONE, Degradation
from lesionbench.losses import build_loss
from lesionbench.metrics import METRIC_VERSION, HistogramStore, probability
from lesionbench.models import build_model, param_groups
from lesionbench.results import start_partial, swap_in

logger = logging.getLogger("lesionbench")


# ---------------------------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------------------------


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataset(
    config: ExperimentConfig,
    datasets: Sequence[str],
    splits: Sequence[str],
    augment: bool,
    max_samples: int | None = None,
    degradation: Degradation | None = None,
) -> Subset | LesionSegmentationDataset:
    data = config.data
    records = load_records(data.manifests, datasets, splits)
    if not records:
        raise ValueError(f"No records for datasets={list(datasets)} splits={list(splits)}")
    dataset = LesionSegmentationDataset(
        records,
        data.root,
        lesions=data.lesion_tuple,
        preprocessor=FundusPreprocessor(size=data.image_size, crop_to_fov=data.crop_to_fov, clahe=data.clahe),
        augmentation=build_train_augmentation() if augment else None,
        degradation=degradation,
    )
    if max_samples is not None and max_samples < len(dataset):
        # Fixed subset that depends only on the seed, so smoke runs are reproducible.
        indices = sorted(random.Random(config.seed).sample(range(len(dataset)), max_samples))
        return Subset(dataset, indices)
    return dataset


def _loader(
    dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int, drop_last: bool = False
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        drop_last=drop_last,
        worker_init_fn=_seed_worker_augmentation,
    )


def epoch_seed(seed: int, epoch: int) -> int:
    """Seed for shuffling and augmentation in ``epoch``; depends on nothing else."""
    return (seed * 1_000_003 + epoch) % 2**63


def reseed_augmentation(dataset, seed: int) -> None:
    """Seed the albumentations pipeline of ``dataset`` (unwrapping ``Subset``); no-op without one.

    albumentations keeps its own random generators: neither ``torch.manual_seed`` nor the DataLoader's
    per-worker seeding reaches them, so without this every run augments differently whatever its seed.
    """
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    augmentation = getattr(dataset, "augmentation", None)
    if augmentation is None:
        return
    if not hasattr(augmentation, "set_random_seed"):
        name = type(augmentation).__name__
        raise TypeError(f"{name} has no set_random_seed (albumentations >= 2.0 needed)")
    augmentation.set_random_seed(seed % 2**32)


def _seed_worker_augmentation(worker_id: int) -> None:
    # ``info.seed`` is the loader's base seed (drawn from its generator for every new iterator, i.e. every
    # epoch) plus the worker id: deterministic, and distinct across workers and epochs.
    info = torch.utils.data.get_worker_info()
    reseed_augmentation(info.dataset, info.seed)


def _start_epoch_randomness(loader: DataLoader, seed: int, epoch: int) -> None:
    """Make the shuffle order and augmentation of ``epoch`` a function of ``(seed, epoch)`` only."""
    seed = epoch_seed(seed, epoch)
    loader.generator.manual_seed(seed)  # shuffle order and the workers' base seed
    if loader.num_workers == 0:
        reseed_augmentation(loader.dataset, seed)


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _setup_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    for handler in (logging.StreamHandler(), logging.FileHandler(run_dir / "train.log")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False


def _cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _atomic_save(obj, path: Path) -> None:
    """``torch.save`` via a temporary file, so a job killed mid-write never leaves a corrupt checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _git_info() -> dict | None:
    """Commit of the code that is running and whether the working tree had uncommitted changes."""
    repo = Path(__file__).resolve().parents[1]

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30, check=True
        ).stdout.strip()

    try:
        status = git("status", "--porcelain", "--untracked-files=no")
        return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(status), "changed_files": status.splitlines()[:50]}  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None


def _session_info(device: torch.device, start_epoch: int) -> dict:
    import albumentations
    import segmentation_models_pytorch
    import timm

    cuda = device.type == "cuda"
    slurm_keys = ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION",
                  "SLURM_JOB_ACCOUNT", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK")  # fmt: skip
    return {
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "start_epoch": start_epoch,
        "command": sys.argv,
        "hostname": socket.gethostname(),
        "git": _git_info(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "timm": timm.__version__,
        "smp": segmentation_models_pytorch.__version__,
        "albumentations": albumentations.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "slurm": {key: os.environ[key] for key in slurm_keys if key in os.environ},
    }


def _update_env_file(run_dir: Path, session: dict | None = None, **finished) -> None:
    """``env.json`` keeps one entry per training session (a resumed run has several)."""
    path = run_dir / "env.json"
    data = json.loads(path.read_text()) if path.is_file() else {"sessions": []}
    if session is not None:
        data["sessions"].append(session)
    if finished:
        data["sessions"][-1].update(finished)
    _atomic_write_text(path, json.dumps(data, indent=2))


#: Config keys that may change between a run and its resumption: where things are and how fast they
#: load, not what is trained. Evaluation targets only matter after training.
_RESUME_MAY_DIFFER = (
    "output_dir", "data.root", "data.manifests", "data.num_workers", "train.device", "train.num_threads",
    "train.log_every", "train.resume_save_minutes", "evaluate",
)  # fmt: skip


def _flatten(tree: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in tree.items():
        if isinstance(value, dict) and value:
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def _check_resumable(saved: dict, current: ExperimentConfig) -> None:
    def relevant(config: dict) -> dict:
        return {k: v for k, v in _flatten(config).items() if not k.startswith(_RESUME_MAY_DIFFER)}

    # Round-trip through the config class so defaults added since the checkpoint compare equal.
    old, new = relevant(config_from_dict(saved).to_dict()), relevant(current.to_dict())
    differing = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    if differing:
        details = "; ".join(f"{k}: {old.get(k)!r} -> {new.get(k)!r}" for k in differing)
        raise ValueError(
            f"Cannot resume {current.run_dir}: the config changed ({details}). "
            "Use --overwrite to retrain from scratch, or another run_name."
        )


def _check_metric_version(state: dict, path: Path) -> None:
    """A run's checkpoint selection compares val AUPRs across epochs, so they must share one metric."""
    version = state.get("metric_version", 1)
    if version != METRIC_VERSION:
        raise ValueError(
            f"Cannot resume from {path}: it was written with metric version {version}, this code computes "
            f"version {METRIC_VERSION}; its validation AUPRs and thresholds are not comparable. "
            "Use --overwrite to retrain from scratch."
        )


#: A lesion whose median maximum probability, over val images that contain it, is below this is "silent".
SILENT_PROBABILITY = 1e-3


def thresholds_json(thresholds: Mapping[Lesion, float], **info) -> str:
    """Logit thresholds with their probabilities (thresholds.json, eval/val_thresholds.json)."""
    return json.dumps(
        {
            "metric_version": METRIC_VERSION,
            **info,
            "thresholds": {
                lesion.value: {"logit": t, "probability": probability(t)} for lesion, t in thresholds.items()
            },
        },
        indent=2,
    )


def load_thresholds_json(path: Path | str) -> tuple[dict[Lesion, float], dict]:
    """Inverse of :func:`thresholds_json`: ``(logit thresholds, the other fields)``."""
    data = json.loads(Path(path).read_text())
    thresholds = {Lesion(k): float(v["logit"]) for k, v in data.pop("thresholds").items()}
    return thresholds, data


# ---------------------------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------------------------


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    lesions: tuple[Lesion, ...],
    device: torch.device,
    amp: bool = False,
    loss_fn: nn.Module | None = None,
) -> tuple[HistogramStore, float]:
    """Predict every batch, accumulate logit histograms and (optionally) the mean loss."""
    model.eval()
    store = HistogramStore(lesions)
    total_loss, batches = 0.0, 0
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        mask, valid, fov = (batch[k].to(device) for k in ("mask", "valid", "fov"))
        with _autocast(device, amp):
            logits = model(image)
        logits = logits.float()
        if loss_fn is not None:
            total_loss += float(loss_fn(logits, mask, valid, fov))
            batches += 1
        store.update(logits, mask, valid, fov, batch["sample_id"])
    return store, (total_loss / batches if batches else math.nan)


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------


def train(config: ExperimentConfig, resume: bool = True, overwrite: bool = False) -> Path:
    """Train ``config``, then evaluate its best checkpoint on every ``config.evaluate`` target.

    A run that finished (``DONE`` in its folder) is left untouched. An interrupted run continues from
    ``last.pt`` when ``resume`` is set; its config must match (see ``_RESUME_MAY_DIFFER``).
    ``overwrite`` deletes the run's previous outputs and trains from scratch.
    """
    run_dir = config.run_dir
    _setup_logging(run_dir)
    done, last = run_dir / "DONE", run_dir / "last.pt"
    if done.is_file() and not overwrite:
        logger.info("run %s already finished (%s exists); --overwrite retrains it", config.run_name, done)
        return run_dir

    state = None
    if resume and not overwrite and last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=False)
        _check_resumable(state["config"], config)
        _check_metric_version(state, last)
    else:
        _clear_run(run_dir)
        logger.info("=== run %s: training from scratch ===", config.run_name)
    start_epoch = 1 if state is None else state["epoch"] + 1

    dump_config(config, run_dir / "config.yaml")
    seed_everything(config.seed)
    device = resolve_device(config.train.device)
    if config.train.num_threads:
        torch.set_num_threads(config.train.num_threads)
    _update_env_file(run_dir, _session_info(device, start_epoch))
    lesions = config.data.lesion_tuple
    tc = config.train

    train_set = build_dataset(
        config, config.data.train, ["train"], config.data.augment, config.data.max_train_samples
    )
    val_set = build_dataset(config, config.data.val, ["val"], False, config.data.max_val_samples)
    # Drop an incomplete last batch: a batch of 1 breaks BatchNorm on pooled features (UPerNet, DeepLabV3+).
    # Shuffling changes which images are dropped, so every image is still seen across epochs.
    train_loader = _loader(
        train_set, tc.batch_size, True, config.data.num_workers, config.seed,
        drop_last=len(train_set) > tc.batch_size,
    )  # fmt: skip
    val_loader = _loader(val_set, tc.batch_size, False, config.data.num_workers, config.seed)
    logger.info(
        "run=%s device=%s train=%d images (%s) val=%d images (%s) lesions=%s size=%d seed=%d",
        config.run_name, device, len(train_set), "+".join(config.data.train), len(val_set),
        "+".join(config.data.val), [lesion.value for lesion in lesions], config.data.image_size, config.seed,
    )  # fmt: skip

    model = build_model(config.model, num_classes=len(lesions), image_size=config.data.image_size).to(device)
    logger.info(
        "model=%s encoder=%s weights=%s params=%s | %.1fM parameters, %.1fM trainable",
        config.model.arch, config.model.encoder, config.model.encoder_weights, config.model.params,
        sum(p.numel() for p in model.parameters()) / 1e6,
        sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6,
    )  # fmt: skip
    loss_fn = build_loss(config.loss)
    optimizer = torch.optim.AdamW(param_groups(model, tc.lr, tc.weight_decay, tc.encoder_lr_mult))
    steps_per_epoch = len(train_loader)
    scheduler = _cosine_with_warmup(optimizer, tc.warmup_epochs * steps_per_epoch, tc.epochs * steps_per_epoch)
    use_amp = tc.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score, best_epoch, history = -math.inf, 0, []
    if state is not None:
        model.load_state_dict(state["model"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
        elif state["epoch"] < tc.epochs:
            raise ValueError(f"{last} (epoch {state['epoch']}/{tc.epochs}) has no optimizer state to resume")
        best_score, best_epoch, history = state["best_score"], state["best_epoch"], state["history"]
        best_score, best_epoch = _incumbent_best(run_dir / "best.pt", state["epoch"], best_score, best_epoch)
        _write_csv(run_dir / "history.csv", history)  # drop rows of epochs that are about to be redone
        logger.info(
            "=== run %s: resuming after epoch %d/%d (best: epoch %d, val_mean_aupr %.4f) ===",
            config.run_name, state["epoch"], tc.epochs, best_epoch, best_score,
        )  # fmt: skip
        del state

    last_resume_save = time.time()
    for epoch in range(start_epoch, tc.epochs + 1):
        start = time.time()
        _start_epoch_randomness(train_loader, config.seed, epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        running, seen = 0.0, 0
        for step, batch in enumerate(train_loader, 1):
            image = batch["image"].to(device, non_blocking=True)
            mask, valid, fov = (batch[k].to(device) for k in ("mask", "valid", "fov"))
            with _autocast(device, use_amp):
                logits = model(image)
            loss = loss_fn(logits.float(), mask, valid, fov)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {step}: {loss.item()}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if tc.grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            seen += 1
            if step % tc.log_every == 0 or step == steps_per_epoch:
                logger.info("epoch %d step %d/%d loss %.4f", epoch, step, steps_per_epoch, running / seen)
        train_loss = running / max(1, seen)

        store, val_loss = run_inference(model, val_loader, lesions, device, use_amp, loss_fn)
        summary = {row["lesion"]: row for row in store.summary_rows()}
        score = store.mean_aupr()
        thresholds = store.select_thresholds()
        max_probability = store.median_max_probability()
        elapsed = time.time() - start

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_mean_aupr": score,
            **{f"val_aupr_{lesion.value}": summary.get(lesion.value, {}).get("aupr", math.nan) for lesion in lesions},
            **{f"val_maxprob_{lesion.value}": max_probability[lesion] for lesion in lesions},
            "lr": max(group["lr"] for group in optimizer.param_groups),  # base lr (encoder groups are lower)
            "seconds": round(elapsed, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
            if device.type == "cuda"
            else math.nan,
        }
        history.append(row)
        _write_csv(run_dir / "history.csv", history)
        logger.info(
            "epoch %d done in %.0fs | train_loss %.4f val_loss %.4f val_mean_aupr %.4f | %s",
            epoch, elapsed, train_loss, val_loss, score,
            " ".join(f"{k[9:]}={v:.3f}" for k, v in row.items() if k.startswith("val_aupr_")),
        )  # fmt: skip
        silent = {lesion.value: p for lesion, p in max_probability.items() if p < SILENT_PROBABILITY}
        if silent:
            logger.warning(
                "epoch %d: silent on val (median max probability on images with the lesion < %g): %s",
                epoch, SILENT_PROBABILITY, " ".join(f"{k}={v:.1e}" for k, v in silent.items()),
            )  # fmt: skip

        checkpoint = {
            "model": model.state_dict(),
            "config": config.to_dict(),
            "epoch": epoch,
            "val_mean_aupr": score,
            "thresholds": {lesion.value: t for lesion, t in thresholds.items()},  # logits
            "metric_version": METRIC_VERSION,
        }
        comparable = score if not math.isnan(score) else -math.inf
        if comparable > best_score or best_epoch == 0:
            best_score, best_epoch = comparable, epoch
            _atomic_save(checkpoint, run_dir / "best.pt")
            _atomic_write_text(run_dir / "thresholds.json", thresholds_json(thresholds, epoch=epoch))
            logger.info("new best checkpoint (epoch %d, val_mean_aupr %.4f)", epoch, score)

        final = epoch == tc.epochs
        if final or time.time() - last_resume_save >= tc.resume_save_minutes * 60:
            resumable = {**checkpoint, "history": history, "best_score": best_score, "best_epoch": best_epoch}
            if not final:  # nothing left to resume after the last epoch: keep last.pt small
                resumable["optimizer"] = optimizer.state_dict()
                resumable["scheduler"] = scheduler.state_dict()
                resumable["scaler"] = scaler.state_dict()
            _atomic_save(resumable, last)
            last_resume_save = time.time()

    del model, optimizer, scheduler, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for target in config.evaluate:
        evaluate_checkpoint(
            run_dir / "best.pt", target.dataset, target.splits, max_samples=target.max_samples,
            device=config.train.device,
        )  # fmt: skip

    finished = datetime.now().astimezone().isoformat(timespec="seconds")
    _update_env_file(run_dir, finished=finished)
    _atomic_write_text(
        done,
        json.dumps(
            {
                "finished": finished,
                "epochs": tc.epochs,
                "best_epoch": best_epoch,
                "best_val_mean_aupr": best_score,
                "evaluated": [f"{t.dataset}/{split}" for t in config.evaluate for split in t.splits],
                "metric_version": METRIC_VERSION,
            },
            indent=2,
        ),
    )
    logger.info("run %s finished (best epoch %d, val AUPR %.4f)", config.run_name, best_epoch, best_score)
    return run_dir


#: Files and folders a training run writes; removed before a run starts from scratch.
_RUN_OUTPUTS = ("DONE", "last.pt", "last.pt.tmp", "best.pt", "best.pt.tmp", "thresholds.json", "history.csv",
                "env.json", "eval")  # fmt: skip


def _clear_run(run_dir: Path) -> None:
    import shutil

    for name in _RUN_OUTPUTS:
        path = run_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def _incumbent_best(
    best_path: Path, resumed_epoch: int, best_score: float, best_epoch: int
) -> tuple[float, int]:
    """``best.pt`` can be newer than ``last.pt`` (it is written on every improvement, ``last.pt`` only every
    ``resume_save_minutes``). It is still a valid checkpoint of this config, so it stays the best unless a
    redone epoch beats it; otherwise the final evaluation and the reported best epoch would disagree."""
    if not best_path.is_file():
        return best_score, best_epoch
    best = torch.load(best_path, map_location="cpu", weights_only=False, mmap=True)
    if best["epoch"] > resumed_epoch:
        score = best["val_mean_aupr"] if not math.isnan(best["val_mean_aupr"]) else -math.inf
        logger.warning(
            "best.pt is from epoch %d, after the resumed epoch %d; keeping it as the best so far (%.4f)",
            best["epoch"], resumed_epoch, score,
        )  # fmt: skip
        return score, best["epoch"]
    return best_score, best_epoch


# ---------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------


def load_checkpoint(path: Path | str, device: torch.device) -> tuple[nn.Module, ExperimentConfig, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = config_from_dict(checkpoint["config"])
    # Weights come from the checkpoint; do not re-download pretrained weights to build the skeleton.
    model = build_model(
        config.model,
        num_classes=len(config.data.lesion_tuple),
        image_size=config.data.image_size,
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, config, checkpoint


def checkpoint_metric_version(checkpoint: Mapping) -> int:
    """Metric version a checkpoint's val AUPR and thresholds were computed with (1 if not recorded)."""
    return int(checkpoint.get("metric_version", 1))


def select_validation_thresholds(
    model: nn.Module,
    config: ExperimentConfig,
    device: torch.device,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> dict[Lesion, float]:
    """Per-lesion logit thresholds maximising pooled Dice on the run's validation set, as training selects
    them (same datasets, split, sample limit and AMP setting)."""
    data = build_dataset(
        config, config.data.val, ["val"], augment=False, max_samples=config.data.max_val_samples
    )
    loader = _loader(
        data,
        batch_size or config.train.batch_size,
        False,
        config.data.num_workers if num_workers is None else num_workers,
        config.seed,
    )
    store, _ = run_inference(model, loader, config.data.lesion_tuple, device, config.train.amp)
    return store.select_thresholds()


def evaluate_checkpoint(
    checkpoint_path: Path | str,
    dataset: str,
    splits: Iterable[str] = ("test",),
    out_dir: Path | str | None = None,
    max_samples: int | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    data_root: str | None = None,
    manifests: str | None = None,
    thresholds: Mapping[Lesion, float] | None = None,
    threshold_source: str = "given",
    degradations: Sequence[Degradation] | None = None,
) -> list[Path]:
    """Evaluate a checkpoint on each split of ``dataset``; returns the output folders.

    Thresholds are logits: ``thresholds`` when given (labelled ``threshold_source`` in the results),
    otherwise the checkpoint's own. A checkpoint that predates the current metric version holds probability
    thresholds picked on the old grid; they cannot be used, so they are re-selected on its validation set.

    ``degradations``: evaluate each split once per degradation instead of once clean, into
    ``<dataset>_<split>__<tag>`` (``tag`` e.g. ``blur-s2``; ``none`` = identity), with the same thresholds and
    the model loaded once. Their rows carry ``degradation``, ``degradation_severity`` and
    ``degradation_value`` columns; clean results have none.
    """
    checkpoint_path = Path(checkpoint_path)
    torch_device = resolve_device(device or "auto")
    model, config, checkpoint = load_checkpoint(checkpoint_path, torch_device)
    if data_root:
        config.data.root = data_root
    if manifests:
        config.data.manifests = manifests
    lesions = config.data.lesion_tuple
    if thresholds is not None:
        thresholds = dict(thresholds)
    elif checkpoint_metric_version(checkpoint) == METRIC_VERSION:
        thresholds = {Lesion(k): v for k, v in checkpoint["thresholds"].items()}
        threshold_source = "checkpoint"
    else:
        logger.warning(
            "%s predates metric version %d: re-selecting its thresholds on validation (%s)",
            checkpoint_path, METRIC_VERSION, "+".join(config.data.val),
        )  # fmt: skip
        thresholds = select_validation_thresholds(model, config, torch_device, batch_size, num_workers)
        threshold_source = "reselected_on_val"
    if set(thresholds) != set(lesions):
        raise ValueError(f"thresholds for {sorted(t.value for t in thresholds)}, model predicts {lesions}")
    out_root = Path(out_dir) if out_dir else checkpoint_path.parent / "eval"
    # Enough to tell any two runs apart without opening their configs (e.g. FLAIR vs ImageNet weights on
    # the same arch/encoder), so result tables can be built from the CSVs alone.
    meta = {
        "run_name": config.run_name,
        "arch": config.model.arch,
        "encoder": config.model.encoder,
        "encoder_weights": config.model.encoder_weights or "none",
        "model_params": json.dumps(config.model.params, sort_keys=True),
        "loss": json.dumps(config.loss, sort_keys=True),
        "image_size": config.data.image_size,
        "train_datasets": "+".join(config.data.train),
        "seed": config.seed,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_val_mean_aupr": checkpoint["val_mean_aupr"],
        "checkpoint_metric_version": checkpoint_metric_version(checkpoint),  # of checkpoint_val_mean_aupr
        "metric_version": METRIC_VERSION,  # of every metric in this row
        "threshold_source": threshold_source,
        "eval_dataset": dataset,
    }

    written = []
    conditions: list[Degradation | None] = list(degradations) if degradations else [None]
    for split, degradation in ((s, d) for s in splits for d in conditions):
        start = time.time()
        data = build_dataset(
            config, [dataset], [split], augment=False, max_samples=max_samples, degradation=degradation
        )
        loader = _loader(
            data,
            batch_size or config.train.batch_size,
            False,
            config.data.num_workers if num_workers is None else num_workers,
            config.seed,
        )
        store, _ = run_inference(model, loader, lesions, torch_device, config.train.amp)
        name = f"{dataset}_{split}" + (f"__{degradation.tag}" if degradation is not None else "")
        folder = out_root / name
        partial = start_partial(folder)
        store.save(partial / "histograms.npz")
        split_meta = {**meta, "eval_split": split}
        if degradation is not None:
            split_meta |= {
                "degradation": degradation.name,
                "degradation_severity": degradation.severity,
                "degradation_value": degradation.value if degradation.name != NONE else "",
            }
        _write_csv(partial / "per_image.csv", [{**split_meta, **r} for r in store.per_image_rows(thresholds)])
        summary = store.summary_rows(thresholds)
        _write_csv(partial / "summary.csv", [{**split_meta, **r} for r in summary])
        swap_in(partial, folder)
        logger.info("eval %s: %d images in %.0fs -> %s", name, len(store), time.time() - start, folder)
        for r in summary:
            logger.info(
                "  %-2s aupr %.3f dice %.3f (mean/img %.3f) roc_auc %.3f img_auroc %.3f "
                "thr %.3g (logit %.2f)",
                r["lesion"], r["aupr"], r["dice"], r["dice_mean_image"], r["roc_auc"], r["image_auroc"],
                r["threshold"], r["threshold_logit"],
            )  # fmt: skip
        written.append(folder)
    return written


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
