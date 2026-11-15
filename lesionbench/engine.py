"""Training loop and evaluation, shared by every model and dataset.

Protocol (docs/EXPERIMENTAL_PLAN.md, Phase 2): AdamW + (warmup) cosine schedule, AMP on CUDA,
checkpoint chosen by mean validation AUPR over lesions, per-lesion threshold chosen on validation
(max pooled Dice) and frozen for every test set.

Run directory layout (``<output_dir>/<run_name>/``)::

    config.yaml        resolved config
    train.log          log
    history.csv        one row per epoch (loss, val AUPR per lesion, lr, time)
    best.pt, last.pt   checkpoints (model state, config, thresholds, epoch)
    eval/<dataset>_<split>/per_image.csv   one row per image x lesion (tidy)
    eval/<dataset>_<split>/summary.csv     one row per lesion
    eval/<dataset>_<split>/histograms.npz  per-image probability histograms (for bootstrap etc.)
"""

from __future__ import annotations

import csv
import json
import logging
import math
import random
import time
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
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
from lesionbench.losses import build_loss
from lesionbench.metrics import HistogramStore
from lesionbench.models import build_model, param_groups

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
    )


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
    """Predict every batch, accumulate metric histograms and (optionally) the mean loss."""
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
        store.update(torch.sigmoid(logits), mask, valid, fov, batch["sample_id"])
    return store, (total_loss / batches if batches else math.nan)


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------


def train(config: ExperimentConfig) -> Path:
    run_dir = config.run_dir
    _setup_logging(run_dir)
    dump_config(config, run_dir / "config.yaml")
    seed_everything(config.seed)
    device = resolve_device(config.train.device)
    if config.train.num_threads:
        torch.set_num_threads(config.train.num_threads)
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
        "run=%s device=%s train=%d images (%s) val=%d images (%s) lesions=%s size=%d",
        config.run_name, device, len(train_set), "+".join(config.data.train), len(val_set),
        "+".join(config.data.val), [lesion.value for lesion in lesions], config.data.image_size,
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

    best_score, history = -math.inf, []
    for epoch in range(1, tc.epochs + 1):
        start = time.time()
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
        elapsed = time.time() - start

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_mean_aupr": score,
            **{f"val_aupr_{lesion.value}": summary.get(lesion.value, {}).get("aupr", math.nan) for lesion in lesions},
            "lr": max(group["lr"] for group in optimizer.param_groups),  # base lr (encoder groups are lower)
            "seconds": round(elapsed, 1),
        }
        history.append(row)
        _write_csv(run_dir / "history.csv", history)
        logger.info(
            "epoch %d done in %.0fs | train_loss %.4f val_loss %.4f val_mean_aupr %.4f | %s",
            epoch, elapsed, train_loss, val_loss, score,
            " ".join(f"{k[9:]}={v:.3f}" for k, v in row.items() if k.startswith("val_aupr_")),
        )  # fmt: skip

        checkpoint = {
            "model": model.state_dict(),
            "config": config.to_dict(),
            "epoch": epoch,
            "val_mean_aupr": score,
            "thresholds": {lesion.value: t for lesion, t in thresholds.items()},
        }
        torch.save(checkpoint, run_dir / "last.pt")
        comparable = score if not math.isnan(score) else -math.inf
        if comparable > best_score or epoch == 1:
            best_score = comparable
            torch.save(checkpoint, run_dir / "best.pt")
            (run_dir / "thresholds.json").write_text(json.dumps(checkpoint["thresholds"], indent=2))
            logger.info("new best checkpoint (epoch %d, val_mean_aupr %.4f)", epoch, score)

    for target in config.evaluate:
        evaluate_checkpoint(run_dir / "best.pt", target.dataset, target.splits, max_samples=target.max_samples)
    return run_dir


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
) -> list[Path]:
    """Evaluate a checkpoint on each split of ``dataset``; returns the output folders."""
    checkpoint_path = Path(checkpoint_path)
    torch_device = resolve_device(device or "auto")
    model, config, checkpoint = load_checkpoint(checkpoint_path, torch_device)
    if data_root:
        config.data.root = data_root
    if manifests:
        config.data.manifests = manifests
    lesions = config.data.lesion_tuple
    thresholds = {Lesion(k): v for k, v in checkpoint["thresholds"].items()}
    out_root = Path(out_dir) if out_dir else checkpoint_path.parent / "eval"
    meta = {
        "run_name": config.run_name,
        "arch": config.model.arch,
        "encoder": config.model.encoder,
        "train_datasets": "+".join(config.data.train),
        "seed": config.seed,
        "checkpoint_epoch": checkpoint["epoch"],
        "eval_dataset": dataset,
    }

    written = []
    for split in splits:
        start = time.time()
        data = build_dataset(config, [dataset], [split], augment=False, max_samples=max_samples)
        loader = _loader(
            data,
            batch_size or config.train.batch_size,
            False,
            config.data.num_workers if num_workers is None else num_workers,
            config.seed,
        )
        store, _ = run_inference(model, loader, lesions, torch_device, config.train.amp)
        folder = out_root / f"{dataset}_{split}"
        folder.mkdir(parents=True, exist_ok=True)
        store.save(folder / "histograms.npz")
        split_meta = {**meta, "eval_split": split}
        _write_csv(folder / "per_image.csv", [{**split_meta, **r} for r in store.per_image_rows(thresholds)])
        summary = store.summary_rows(thresholds)
        _write_csv(folder / "summary.csv", [{**split_meta, **r} for r in summary])
        logger.info("eval %s/%s: %d images in %.0fs -> %s", dataset, split, len(store), time.time() - start, folder)
        for r in summary:
            logger.info(
                "  %-2s aupr %.3f dice %.3f (mean/img %.3f) roc_auc %.3f img_auroc %.3f thr %.3f",
                r["lesion"], r["aupr"], r["dice"], r["dice_mean_image"], r["roc_auc"], r["image_auroc"],
                r["threshold"],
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
