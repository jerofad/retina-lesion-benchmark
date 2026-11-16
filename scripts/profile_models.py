"""Build every model of the given configs and measure GPU memory and speed at the configured settings.

Uses synthetic batches at ``data.image_size`` / ``train.batch_size`` with exactly the training step of
``lesionbench.engine.train`` (AMP, GradScaler, gradient clipping, same loss and optimiser groups), so the
numbers say whether a config fits on the GPU and how long an epoch takes without data loading.

``--build-only`` just builds each model with its pretrained weights: it downloads ImageNet weights into the
shared cache and checks that local foundation-model weights load (used by slurm/setup_env.sh).

Example:
    python scripts/profile_models.py configs/benchmark/*.yaml --out outputs/profile.csv
    python scripts/profile_models.py configs/benchmark/*.yaml --build-only --device cpu
"""

from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

import torch
from torch import nn

from lesionbench.config import load_config
from lesionbench.engine import _autocast, resolve_device
from lesionbench.losses import build_loss
from lesionbench.models import build_model, param_groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("configs", nargs="+")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides for every config"
    )
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=6, help="timed training steps (after 2 warm-up steps)")
    parser.add_argument("--out", type=Path, default=None, help="optional CSV with one row per config")
    return parser.parse_args()


def synthetic_batch(
    batch_size: int, size: int, channels: int, device: torch.device
) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    image = torch.randn(batch_size, 3, size, size, generator=generator)
    mask = (torch.rand(batch_size, channels, size, size, generator=generator) > 0.995).float()
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    fov = (((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (size / 2) ** 2)[None, None].expand(
        batch_size, 1, -1, -1
    )
    valid = torch.ones(batch_size, channels, dtype=torch.bool)
    return {k: v.to(device) for k, v in {"image": image, "mask": mask, "fov": fov, "valid": valid}.items()}


def profile(path: str, overrides: list[str], device: torch.device, steps: int, build_only: bool) -> dict:
    config = load_config(path, overrides)
    tc, channels, size = config.train, len(config.data.lesion_tuple), config.data.image_size
    row = {"config": Path(path).stem, "arch": config.model.arch, "encoder": config.model.encoder,
           "image_size": size, "batch_size": tc.batch_size}  # fmt: skip
    start = time.time()
    model = build_model(config.model, num_classes=channels, image_size=size)
    row["build_s"] = round(time.time() - start, 1)
    row["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    row["trainable_m"] = round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 1)
    if build_only:
        return row

    try:
        row.update(measure(model.to(device), config, device, steps))
        row["status"] = "ok"
    except torch.OutOfMemoryError:
        row["status"] = "OOM"
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return row


def measure(model: nn.Module, config, device: torch.device, steps: int) -> dict:
    """Seconds per training step / inference batch and peak memory; tensors are freed on return."""
    tc, channels, size = config.train, len(config.data.lesion_tuple), config.data.image_size
    loss_fn = build_loss(config.loss)
    optimizer = torch.optim.AdamW(param_groups(model, tc.lr, tc.weight_decay, tc.encoder_lr_mult))
    use_amp = tc.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    batch = synthetic_batch(tc.batch_size, size, channels, device)
    cuda = device.type == "cuda"
    out = {}

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize(device)

    def peak_gb() -> float | None:
        return round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if cuda else None

    def train_step() -> None:
        with _autocast(device, use_amp):
            logits = model(batch["image"])
        loss = loss_fn(logits.float(), batch["mask"], batch["valid"], batch["fov"])
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if tc.grad_clip:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        scaler.step(optimizer)
        scaler.update()

    model.train()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(2):
        train_step()
    sync()
    start = time.time()
    for _ in range(steps):
        train_step()
    sync()
    out["train_s_per_step"] = round((time.time() - start) / steps, 3)
    out["train_peak_gb"] = peak_gb()

    model.eval()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        with _autocast(device, use_amp):
            model(batch["image"])
        sync()
        start = time.time()
        for _ in range(steps):
            with _autocast(device, use_amp):
                model(batch["image"])
        sync()
    out["infer_s_per_batch"] = round((time.time() - start) / steps, 3)
    out["infer_peak_gb"] = peak_gb()
    return out


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory / 2**30
        print(f"device {torch.cuda.get_device_name(device)} ({total:.1f} GiB)", flush=True)
    rows, failed = [], 0
    for path in args.configs:
        try:
            row = profile(path, args.set, device, args.steps, args.build_only)
        except Exception as error:  # report every config, then fail at the end
            row = {"config": Path(path).stem, "status": f"ERROR {type(error).__name__}: {error}"}
        if args.build_only:
            row.setdefault("status", "ok")
        failed += row["status"] != "ok"
        rows.append(row)
        print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with args.out.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
