"""Architecture registry: every model is built from the same small config block.

Example config::

    model:
      arch: unet                 # see available_architectures()
      encoder: resnet34
      encoder_weights: imagenet  # "imagenet", null (random init) or a path to a local weights file
      params:                    # architecture-specific options, checked by the builder
        freeze_encoder: false

Contract shared by every builder: ``model(image)`` with ``image`` ``[B, 3, H, W]`` (ImageNet-normalised)
returns raw logits ``[B, num_classes, H, W]``, one channel per lesion (multi-label: apply a sigmoid, not
a softmax). Models whose pretraining used other input statistics convert inside ``forward``, so the data
pipeline stays the same for every model.

Optimiser parameter groups: a model may define ``param_groups(lr, weight_decay, encoder_lr_mult)``
returning a list of torch optimiser groups (e.g. layer-wise LR decay for ViTs). Otherwise
:func:`param_groups` puts the parameters under ``model.encoder`` at ``lr * encoder_lr_mult``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    arch: str = "unet"
    encoder: str = "resnet34"
    #: ``"imagenet"`` (or another smp weight name), ``None`` for random init, or a local weights path.
    encoder_weights: str | None = "imagenet"
    #: Architecture-specific options; each builder rejects keys it does not know.
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BuildContext:
    """What a builder needs to know besides the model config."""

    num_classes: int
    #: Training/inference resolution (square). Needed by encoders with a fixed input size (Swin, ViT).
    image_size: int | None = None
    #: False when rebuilding a skeleton for a checkpoint: builders must not load or download any weights.
    pretrained: bool = True


ModelBuilder = Callable[[ModelConfig, BuildContext], nn.Module]

_REGISTRY: dict[str, ModelBuilder] = {}


def register(*names: str) -> Callable[[ModelBuilder], ModelBuilder]:
    """Register ``builder`` under one or more ``arch`` names."""

    def decorator(builder: ModelBuilder) -> ModelBuilder:
        for name in names:
            if name in _REGISTRY:
                raise ValueError(f"Architecture {name!r} is registered twice")
            _REGISTRY[name] = builder
        return builder

    return decorator


def available_architectures() -> list[str]:
    return sorted(_REGISTRY)


def build_model(
    config: ModelConfig, num_classes: int, image_size: int | None = None, pretrained: bool = True
) -> nn.Module:
    if config.arch not in _REGISTRY:
        raise ValueError(f"Unknown arch {config.arch!r}; choose from {available_architectures()}")
    context = BuildContext(num_classes=num_classes, image_size=image_size, pretrained=pretrained)
    return _REGISTRY[config.arch](config, context)


def param_groups(
    model: nn.Module, lr: float, weight_decay: float, encoder_lr_mult: float = 1.0
) -> list[dict]:
    """Optimiser parameter groups; frozen parameters (``requires_grad=False``) are left out."""
    custom = getattr(model, "param_groups", None)
    if callable(custom):
        return custom(lr=lr, weight_decay=weight_decay, encoder_lr_mult=encoder_lr_mult)

    encoder = getattr(model, "encoder", None)
    encoder_ids = {id(p) for p in encoder.parameters()} if isinstance(encoder, nn.Module) else set()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if encoder_lr_mult == 1.0 or not encoder_ids:
        if encoder_lr_mult != 1.0:
            raise ValueError(f"encoder_lr_mult={encoder_lr_mult} needs a model with an .encoder attribute")
        return [{"params": trainable, "lr": lr, "weight_decay": weight_decay}]
    groups = [
        {"params": [p for p in trainable if id(p) in encoder_ids], "lr": lr * encoder_lr_mult},
        {"params": [p for p in trainable if id(p) not in encoder_ids], "lr": lr},
    ]
    return [{**g, "weight_decay": weight_decay} for g in groups if g["params"]]
