"""Helpers shared by the model builders: option parsing, freezing, loading local weight files."""

from __future__ import annotations

import argparse
import logging
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lesionbench.data.dataset import IMAGENET_MEAN, IMAGENET_STD

logger = logging.getLogger(__name__)

def split_params(params: Mapping[str, Any], defaults: Mapping[str, Any]) -> tuple[dict, dict]:
    """Split ``params`` into the builder's own options (``defaults`` filled in) and the rest."""
    own = {key: params.get(key, value) for key, value in defaults.items()}
    rest = {key: value for key, value in params.items() if key not in defaults}
    return own, rest

def freeze_module(module: nn.Module) -> None:
    """Stop training ``module``: no gradients, and it stays in eval mode (frozen BatchNorm statistics,
    no dropout) even when the parent model calls ``.train()``.
    """
    module.requires_grad_(False)
    module.eval()

    def train(self: nn.Module, mode: bool = True) -> nn.Module:
        return nn.Module.train(self, False)

    module.train = types.MethodType(train, module)

def looks_like_path(weights: str) -> bool:
    return weights.endswith((".pth", ".pt", ".bin", ".safetensors")) or "/" in weights

def load_state_dict_file(path: Path | str) -> dict[str, torch.Tensor]:
    """Read a state dict from ``.pth``/``.pt``/``.bin`` or ``.safetensors``.

    Unwraps the usual containers (``{"state_dict": ...}``, ``{"model": ...}``).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Weights not found: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    try:
        # MAE-style checkpoints (RETFound) also store the training args as an argparse.Namespace, a plain
        # container that is safe to allow. mmap leaves unused entries (optimizer state) on disk.
        with torch.serialization.safe_globals([argparse.Namespace]):
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as error:
        if "legacy" not in str(error):
            raise
        # Older torchvision downloads use the legacy tar format, which weights_only cannot read.
        # A path written in the experiment config is treated as a trusted local file.
        logger.warning("%s is in the legacy torch format; loading with weights_only=False", path)
        state = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    return state


def to_unit_range(image: torch.Tensor) -> torch.Tensor:
    """Undo the dataset's ImageNet normalisation: back to ``[0, 1]`` intensities."""
    mean = image.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return image * std + mean


def convert_input(model: nn.Module, input_norm: str) -> None:
    """Make ``model`` accept the dataset's ImageNet-normalised input when its weights expect another one.

    Done with a forward pre-hook, so parameter names and attributes (``model.encoder``) are unchanged.
    """
    if input_norm == "imagenet":
        return
    if input_norm != "unit":
        raise ValueError(f"input_norm must be 'imagenet' or 'unit', got {input_norm!r}")
    model.register_forward_pre_hook(lambda module, args: (to_unit_range(args[0]), *args[1:]))
