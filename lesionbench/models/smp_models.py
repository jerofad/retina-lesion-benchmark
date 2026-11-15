"""segmentation_models_pytorch architectures (CNN and transformer encoders).

``model.params`` options:

- ``freeze_encoder`` (bool, default false): train the decoder only; the encoder stays in eval mode.
- ``input_norm`` (``imagenet`` | ``unit``, default ``imagenet``): input the encoder weights expect. ``unit``
  converts the ImageNet-normalised batch back to ``[0, 1]`` intensities (FLAIR was trained that way).
- ``weights_prefix`` (str, default null): take only the checkpoint entries under this prefix (prefix
  removed) when ``encoder_weights`` is a local file, e.g. ``vision_model.model.`` for FLAIR.
- anything else is passed to the smp constructor (e.g. ``decoder_channels``, ``decoder_attention_type``).

timm encoders (``encoder: tu-<timm name>``) that need a fixed input size (Swin, ViT, MaxViT) get
``img_size`` = ``data.image_size`` automatically.
"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path

import segmentation_models_pytorch as smp
from torch import nn

from lesionbench.models.common import (
    convert_input,
    freeze_module,
    load_state_dict_file,
    looks_like_path,
    split_params,
)
from lesionbench.models.registry import BuildContext, ModelConfig, register

logger = logging.getLogger(__name__)

SMP_ARCHITECTURES: dict[str, type[nn.Module]] = {
    "unet": smp.Unet,
    "unetplusplus": smp.UnetPlusPlus,
    "deeplabv3plus": smp.DeepLabV3Plus,
    "manet": smp.MAnet,
    "fpn": smp.FPN,
    "segformer": smp.Segformer,
    "upernet": smp.UPerNet,
}


DEFAULTS = {"freeze_encoder": False, "input_norm": "imagenet", "weights_prefix": None}


@register(*SMP_ARCHITECTURES)
def build_smp(config: ModelConfig, context: BuildContext) -> nn.Module:
    own, extra = split_params(config.params, DEFAULTS)
    _check_smp_kwargs(config, extra)
    weights = config.encoder_weights if context.pretrained else None
    local_file = weights is not None and looks_like_path(weights)
    if needs_img_size(config.encoder):
        if context.image_size is None:
            raise ValueError(f"Encoder {config.encoder!r} has a fixed input size; pass image_size")
        extra.setdefault("img_size", context.image_size)

    model = SMP_ARCHITECTURES[config.arch](
        encoder_name=config.encoder,
        encoder_weights=None if local_file else weights,
        in_channels=3,
        classes=context.num_classes,
        activation=None,
        **extra,
    )
    if local_file:
        load_encoder_weights(model.encoder, Path(weights), own["weights_prefix"])
    convert_input(model, own["input_norm"])
    if own["freeze_encoder"]:
        freeze_module(model.encoder)
    return model


#: Constructor arguments the builder sets itself; they cannot come from ``model.params``.
_RESERVED = {"encoder_name", "encoder_weights", "in_channels", "classes", "activation"}


def _check_smp_kwargs(config: ModelConfig, extra: dict) -> None:
    """Reject misspelled options: smp's own encoders silently drop unknown keyword arguments.

    Keys outside the constructor signature are allowed only for timm (``tu-``) encoders, which receive
    them and raise on unknown ones.
    """
    reserved = _RESERVED & set(extra)
    if reserved:
        raise ValueError(f"model.params cannot set {sorted(reserved)}; use the model config fields")
    accepted = set(inspect.signature(SMP_ARCHITECTURES[config.arch].__init__).parameters) - {"self", "kwargs"}
    unknown = set(extra) - accepted
    if unknown and not config.encoder.startswith("tu-"):
        raise ValueError(
            f"Unknown model.params for arch {config.arch!r} / encoder {config.encoder!r}: {sorted(unknown)}"
        )


def needs_img_size(encoder: str) -> bool:
    """True for timm encoders built for one input size (their position/window tables depend on it)."""
    if not encoder.startswith("tu-"):
        return False
    import timm

    cfg = timm.models.get_pretrained_cfg(encoder[3:])
    return bool(cfg is not None and getattr(cfg, "fixed_input_size", False))


def load_encoder_weights(encoder: nn.Module, path: Path | str, prefix: str | None = None) -> None:
    """Load an encoder state dict from disk (e.g. torchvision ResNet weights cached offline)."""
    state = load_state_dict_file(path)
    if prefix:
        state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        if not state:
            raise ValueError(f"No entries under weights_prefix {prefix!r} in {path}")
    # torchvision classifiers carry an ``fc`` head the smp encoder drops; anything else is suspicious.
    state = {k: v for k, v in state.items() if not k.startswith("fc.")}
    # smp encoders override load_state_dict (and return None), so call the base implementation.
    missing, unexpected = nn.Module.load_state_dict(encoder, state, strict=False)
    if missing or unexpected:
        raise ValueError(f"Encoder weights {path} do not match: missing={missing}, unexpected={unexpected}")
    logger.info("Loaded encoder weights from %s", path)
