"""Plain-ViT encoders (RETFound, MedSAM, timm ViTs) with one shared multi-scale decoder.

A patch-16 ViT only sees the image at stride 16, where a microaneurysm (a few pixels at 1024 px) is
gone. So every ViT backbone gets the same decoder:

- four intermediate block outputs (evenly spaced in depth) turned into a feature pyramid at strides
  4/8/16/32 by (de)convolutions (ViTDet "simple feature pyramid"; shallow blocks feed the fine levels);
- a small convolutional branch on the raw image for strides 1 and 2, which keeps fine detail;
- a U-Net style top-down decoder over all six levels, GroupNorm (batch-size independent) throughout.

Comparing encoders under one decoder means differences come from the pretraining, not the head.

Config::

    model:
      arch: vitseg
      encoder: retfound            # retfound | medsam | timm:<timm ViT name>, e.g. timm:vit_base_patch16_224
      encoder_weights: weights/RETFound_mae_natureCFP.pth   # local file; "imagenet" only for timm:<name>
      params:
        freeze_encoder: false      # linear-probe style: train the decoder only
        layer_decay: 0.75          # layer-wise LR decay inside the encoder (null = none)
        grad_checkpointing: false  # recompute encoder blocks in backward (ViT-L at 1024 px needs it)
        decoder_channels: 256

The encoder learning rate is ``train.lr * train.encoder_lr_mult * layer_decay ** (depth + 1 - layer)``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import partial

import timm
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from lesionbench.models.common import (
    freeze_module,
    load_state_dict_file,
    looks_like_path,
    split_params,
    to_unit_range,
)
from lesionbench.models.registry import BuildContext, ModelConfig, register

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BackboneSpec:
    timm_name: str
    #: Input the pretrained weights expect: ``imagenet`` (mean/std normalised, the dataset default) or
    #: ``unit`` (``[0, 1]`` intensities, as in MedSAM's preprocessing).
    input_norm: str = "imagenet"
    #: Checkpoint layout: ``timm`` (timm / MAE / RETFound key names) or ``sam`` (``image_encoder.*``).
    checkpoint_format: str = "timm"


BACKBONES: dict[str, BackboneSpec] = {
    # RETFound (Zhou et al., Nature 2023): ViT-L/16 MAE-pretrained on colour fundus photographs.
    "retfound": BackboneSpec("vit_large_patch16_224"),
    # MedSAM (Ma et al., Nat. Commun. 2024): SAM ViT-B image encoder fine-tuned on medical images.
    # Reads the original checkpoint (medsam_vit_b.pth) or the transformers one (wanglab/medsam-vit-base).
    "medsam": BackboneSpec("samvit_base_patch16", input_norm="unit", checkpoint_format="sam"),
}

DEFAULTS = {
    "freeze_encoder": False,
    "layer_decay": None,
    "grad_checkpointing": False,
    "decoder_channels": 256,
}


def resolve_backbone(encoder: str) -> BackboneSpec:
    if encoder in BACKBONES:
        return BACKBONES[encoder]
    if encoder.startswith("timm:"):
        return BackboneSpec(encoder[5:])
    raise ValueError(f"Unknown vitseg encoder {encoder!r}; use one of {sorted(BACKBONES)} or timm:<name>")


def create_vit_backbone(config: ModelConfig, context: BuildContext) -> tuple[nn.Module, BackboneSpec]:
    """Build the timm ViT for ``config.encoder`` at ``context.image_size`` and load its weights."""
    spec = resolve_backbone(config.encoder)
    weights = config.encoder_weights if context.pretrained else None
    hub_weights = weights is not None and not looks_like_path(weights)
    if hub_weights and (weights != "imagenet" or config.encoder in BACKBONES):
        raise ValueError(
            f"encoder_weights={weights!r}: {config.encoder} needs a local checkpoint path"
            if config.encoder in BACKBONES
            else f"encoder_weights must be 'imagenet', null or a local path, got {weights!r}"
        )
    backbone = timm.create_model(
        spec.timm_name, pretrained=hub_weights, img_size=context.image_size, num_classes=0
    )
    patch = backbone.patch_embed.patch_size
    if tuple(patch) != (16, 16):
        raise ValueError(f"Expected a patch-16 ViT, got patch size {patch}")
    if weights is not None and not hub_weights:
        load_backbone_weights(backbone, weights, spec.checkpoint_format)
    return backbone, spec


def is_vit_encoder(encoder: str) -> bool:
    return encoder in BACKBONES or encoder.startswith("timm:")


def vit_param_groups(
    model: nn.Module,
    encoder: nn.Module,
    layer_decay: float | None,
    lr: float,
    weight_decay: float,
    encoder_lr_mult: float = 1.0,
) -> list[dict]:
    """Everything outside ``encoder`` at ``lr``; the ViT at ``lr * encoder_lr_mult``, decayed per block.

    Block ``i`` (of ``depth``) gets ``layer_decay ** (depth - i)``; embeddings the smallest factor.
    """
    depth = len(encoder.blocks)
    scales: dict[float, list[nn.Parameter]] = {}
    for name, param in encoder.named_parameters():
        if param.requires_grad:
            depth_from_top = depth + 1 - _vit_layer_id(name, depth)
            decay = layer_decay**depth_from_top if layer_decay else 1.0
            scales.setdefault(encoder_lr_mult * decay, []).append(param)
    encoder_ids = {id(p) for p in encoder.parameters()}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]
    groups = [{"params": rest, "lr": lr, "weight_decay": weight_decay}]
    groups += [
        {"params": params, "lr": lr * scale, "weight_decay": weight_decay}
        for scale, params in sorted(scales.items())
    ]
    return [g for g in groups if g["params"]]


def _vit_layer_id(name: str, depth: int) -> int:
    """0 for the embeddings, i + 1 for block i, depth + 1 for anything after the blocks."""
    if name.startswith("blocks."):
        return int(name.split(".")[1]) + 1
    if name.startswith(("patch_embed", "pos_embed", "cls_token", "reg_token", "norm_pre")):
        return 0
    return depth + 1


@register("vitseg")
def build_vitseg(config: ModelConfig, context: BuildContext) -> nn.Module:
    own, rest = split_params(config.params, DEFAULTS)
    if rest:
        raise ValueError(f"Unknown model.params for arch 'vitseg': {sorted(rest)}")
    if context.image_size is None or context.image_size % 32:
        raise ValueError(f"vitseg needs image_size divisible by 32, got {context.image_size}")
    backbone, spec = create_vit_backbone(config, context)
    model = ViTSegmenter(
        backbone,
        num_classes=context.num_classes,
        input_norm=spec.input_norm,
        decoder_channels=own["decoder_channels"],
        layer_decay=own["layer_decay"],
    )
    if own["grad_checkpointing"]:
        enable_block_checkpointing(backbone.blocks)
    if own["freeze_encoder"]:
        freeze_module(model.encoder)
    return model


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(32, channels), channels)


def _conv(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False), _norm(out_ch), nn.GELU()
    )


def _deconv(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2, bias=False), _norm(out_ch), nn.GELU())


class ViTSegmenter(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        input_norm: str = "imagenet",
        decoder_channels: int = 256,
        stem_channels: tuple[int, int] = (32, 64),
        layer_decay: float | None = None,
    ) -> None:
        super().__init__()
        if input_norm not in ("imagenet", "unit"):
            raise ValueError(f"input_norm must be 'imagenet' or 'unit', got {input_norm!r}")
        self.encoder = backbone
        self.depth = len(backbone.blocks)
        self.indices = [self.depth * k // 4 - 1 for k in (1, 2, 3, 4)]
        self.input_norm = input_norm
        self.layer_decay = layer_decay

        dim, c = backbone.embed_dim, decoder_channels
        self.pyramid = nn.ModuleList(
            [
                nn.Sequential(_deconv(dim, c), _deconv(c, c), _conv(c, c)),  # stride 4
                nn.Sequential(_deconv(dim, c), _conv(c, c)),  # stride 8
                # stride 16
                nn.Sequential(nn.Conv2d(dim, c, 1, bias=False), _norm(c), nn.GELU(), _conv(c, c)),
                nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(dim, c, 1, bias=False), _norm(c), nn.GELU()),  # 32
            ]
        )
        s1, s2 = stem_channels
        self.stem = nn.ModuleList(
            [nn.Sequential(_conv(3, s1), _conv(s1, s1)), nn.Sequential(_conv(s1, s2, 2))]  # strides 1, 2
        )

        # Top-down: 32 -> 16 -> 8 -> 4 (pyramid skips), -> 2 -> 1 (stem skips).
        skips = [c, c, c, s2, s1]
        outs = [c, c, c // 2, c // 4, max(c // 8, s1)]
        self.decoder = nn.ModuleList()
        prev = c
        for skip, out in zip(skips, outs, strict=True):
            self.decoder.append(nn.Sequential(_conv(prev + skip, out), _conv(out, out)))
            prev = out
        self.head = nn.Conv2d(prev, num_classes, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        stem1 = self.stem[0](image)
        stem2 = self.stem[1](stem1)

        x = to_unit_range(image) if self.input_norm == "unit" else image
        features = self.encoder.forward_intermediates(
            x, indices=self.indices, norm=False, output_fmt="NCHW", intermediates_only=True
        )
        p4, p8, p16, p32 = (level(f) for level, f in zip(self.pyramid, features, strict=True))

        x = p32
        for block, skip in zip(self.decoder, (p16, p8, p4, stem2, stem1), strict=True):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        return self.head(x)

    def param_groups(self, lr: float, weight_decay: float, encoder_lr_mult: float = 1.0) -> list[dict]:
        """Decoder at ``lr``; encoder at ``lr * encoder_lr_mult``, decayed per block if ``layer_decay``."""
        return vit_param_groups(self, self.encoder, self.layer_decay, lr, weight_decay, encoder_lr_mult)


def enable_block_checkpointing(blocks: nn.Module) -> None:
    """Recompute each block in the backward pass; parameter names are unchanged."""
    for block in blocks:
        block.forward = partial(_checkpointed, block.forward)


def _checkpointed(forward, x: torch.Tensor) -> torch.Tensor:
    if torch.is_grad_enabled():
        return checkpoint(forward, x, use_reentrant=False)
    return forward(x)


# ---------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------

#: Checkpoint entries that are expected to have no counterpart (MAE decoder, classifier heads).
_IGNORED_PREFIXES = ("decoder", "mask_token", "head", "fc_norm")
#: Model entries a checkpoint may lack: the final norm/neck are not used by the decoder.
_OPTIONAL_PREFIXES = ("norm.", "fc_norm.", "head", "neck.")


def load_backbone_weights(backbone: nn.Module, path: str, checkpoint_format: str) -> None:
    state = load_state_dict_file(path)
    if checkpoint_format == "sam":
        from timm.models.vision_transformer_sam import checkpoint_filter_fn

        if "vision_encoder.patch_embed.projection.weight" in state:
            state = _hf_sam_to_original(state)
        state = checkpoint_filter_fn(state, backbone)
    elif checkpoint_format == "timm":
        from timm.models.vision_transformer import checkpoint_filter_fn

        state = {k: v for k, v in state.items() if not k.startswith(_IGNORED_PREFIXES)}
        state = checkpoint_filter_fn(state, backbone)  # resamples pos_embed to the input size
    else:
        raise ValueError(f"Unknown checkpoint format {checkpoint_format!r}")
    state = _resize_position_tables(state, backbone.state_dict())

    missing, unexpected = backbone.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith(_OPTIONAL_PREFIXES)]
    if missing or unexpected:
        raise ValueError(f"Backbone weights {path} do not match: missing={missing}, unexpected={unexpected}")
    logger.info("Loaded backbone weights from %s", path)


_HF_SAM_RENAMES = (
    ("vision_encoder.", "image_encoder."),
    (".layers.", ".blocks."),
    (".layer_norm1.", ".norm1."),
    (".layer_norm2.", ".norm2."),
    ("patch_embed.projection.", "patch_embed.proj."),
    ("neck.conv1.", "neck.0."),
    ("neck.norm1.", "neck.1."),
    ("neck.conv2.", "neck.2."),
    ("neck.norm2.", "neck.3."),
)


def _hf_sam_to_original(state: dict) -> dict:
    """Hugging Face ``transformers`` SamModel names (e.g. ``wanglab/medsam-vit-base``) -> segment-anything.

    Only the vision encoder is kept; prompt encoder and mask decoder entries are dropped.
    """
    out = {}
    for key, value in state.items():
        if not key.startswith("vision_encoder."):
            continue
        for old, new in _HF_SAM_RENAMES:
            key = key.replace(old, new)
        out[key] = value
    return out


def _resize_position_tables(state: dict, target: dict) -> dict:
    """Fit SAM's position tables to the input size (they are sized for 1024 px).

    ``pos_embed`` ``[1, H, W, C]`` is resampled bicubically; relative tables ``rel_pos_{h,w}``
    ``[2S-1, C]`` linearly, as SAM itself does when sizes differ.
    """
    out = dict(state)
    for key, value in state.items():
        if key not in target or target[key].shape == value.shape:
            continue
        shape = target[key].shape
        if key == "pos_embed" and value.ndim == 4:
            resized = F.interpolate(value.permute(0, 3, 1, 2).float(), size=shape[1:3], mode="bicubic")
            out[key] = resized.permute(0, 2, 3, 1).to(value.dtype)
        elif "rel_pos" in key and value.ndim == 2:
            resized = F.interpolate(value.T[None].float(), size=shape[0], mode="linear")
            out[key] = resized[0].T.to(value.dtype)
    return out
