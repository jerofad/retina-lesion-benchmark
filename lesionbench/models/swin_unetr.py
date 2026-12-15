"""Swin-UNETR decoder (Hatamizadeh et al., 2022) on any encoder: Swin, plain ViT or CNN.

The decoder is a 2D port of MONAI's ``SwinUNETR`` decoder (residual conv blocks with InstanceNorm and
LeakyReLU, transposed-conv up-blocks), with ``feature_size`` F:

    image ----------------- encoder1: ResBlock(3 -> F) ------------------------------ decoder1 -> 1x1 conv
    stride 2  feature ----- encoder2: ResBlock(-> F) ----------------------------- decoder2 (2F -> F)
    stride 4  feature ----- encoder3: ResBlock(-> 2F) ------------------------ decoder3 (4F -> 2F)
    stride 8  feature ----- encoder4: ResBlock(-> 4F) -------------------- decoder4 (8F -> 4F)
    stride 16 feature ----- (raw if it has 8F channels, else ResBlock) - decoder5 (16F -> 8F)
    stride 32 feature ----- encoder10: ResBlock(-> 16F) ----------------/

Encoders and how their features reach the five skip levels:

- **Swin** (``encoder: tu-swin_*``, timm ImageNet weights): stages at strides 4/8/16/32. With F = 48 the
  Swin-T widths (96/192/384/768) are exactly MONAI's 2F/4F/8F/16F. MONAI's Swin uses patch size 2 and
  takes the stride-2 skip from its patch embedding; timm's ImageNet Swin uses patch size 4, so the
  stride-2 skip comes from a strided ResBlock on the full-resolution block instead.
- **Plain ViT** (``retfound``, ``medsam``, ``timm:<vit>``): as in UNETR, four evenly spaced blocks
  (all stride 16) are brought to strides 2/4/8 with transposed-conv blocks (x8, x4, x2); the last block
  is the stride-16 skip and, max-pooled, the stride-32 bottleneck.
- **CNN** (smp encoder names, e.g. ``resnet50`` with FLAIR weights): stages at strides 2/4/8/16/32.
- **RetSAM** (``encoder: retsam``, weights ``weights/retsam/retsam_lesion.pth``): RetSAM's MONAI Swin
  (patch 4, widths 128/256/512/1024), wired like the timm Swin: the four stage outputs before patch merging
  (strides 4/8/16/32), each layer-normalised as RetSAM's own decoders read them, and the stride-2 skip from
  the full-resolution block. The patch merging after the last stage (stride 64) is removed. The input is
  converted to RetSAM's statistics for the encoder only (lesionbench/models/retsam.py).

The decoder is the same for every encoder, so foundation models can be compared on equal terms.

Config::

    model:
      arch: swinunetr
      encoder: retfound          # tu-swin_tiny_patch4_window7_224 | retfound | medsam | timm:<vit>
                                 # | resnet50 | retsam
      encoder_weights: weights/retfound/RETFound_cfp_weights.pth   # or imagenet / null
      params:
        feature_size: 48
        freeze_encoder: false
        layer_decay: null          # ViT encoders only
        grad_checkpointing: false  # ViT, timm and RetSAM encoders
        input_norm: null           # CNN/timm only: imagenet | unit (ViT backbones fix their own)
        weights_prefix: null       # CNN local checkpoints only, e.g. vision_model.model. (FLAIR)
"""

from __future__ import annotations

import logging
from pathlib import Path

import segmentation_models_pytorch as smp
import timm
import torch
from torch import nn

from lesionbench.models.common import freeze_module, looks_like_path, split_params, to_unit_range
from lesionbench.models.registry import BuildContext, ModelConfig, register
from lesionbench.models.retsam import (
    STAGE_CHANNELS,
    load_retsam_encoder,
    retsam_input,
    retsam_stage_features,
    retsam_swin,
)
from lesionbench.models.smp_models import load_encoder_weights, needs_img_size
from lesionbench.models.vit_seg import (
    create_vit_backbone,
    enable_block_checkpointing,
    is_vit_encoder,
    vit_param_groups,
)

logger = logging.getLogger(__name__)

DEFAULTS = {
    "feature_size": 48,
    "freeze_encoder": False,
    "layer_decay": None,
    "grad_checkpointing": False,
    "input_norm": None,
    "weights_prefix": None,
}


# ---------------------------------------------------------------------------------------------
# MONAI building blocks (2D): UnetResBlock, UnetrUpBlock, UnetrPrUpBlock
# ---------------------------------------------------------------------------------------------


def _norm(channels: int) -> nn.InstanceNorm2d:
    return nn.InstanceNorm2d(channels)  # MONAI norm_name="instance" (no affine parameters)


class ResBlock(nn.Module):
    """Two 3x3 convs with InstanceNorm and LeakyReLU, plus a residual (1x1 conv when shape changes)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = _norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = _norm(out_ch)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.residual = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), _norm(out_ch))
            if in_ch != out_ch or stride != 1
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + self.residual(x))


class UpBlock(nn.Module):
    """x2 transposed conv, concatenate the skip, ResBlock."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2, bias=False)
        self.block = ResBlock(2 * out_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.block(torch.cat([self.up(x), skip], dim=1))


class ProgressiveUp(nn.Module):
    """UNETR's encoder path for ViT tokens: x2 transposed conv, then ``num_layers`` x (x2 up + ResBlock)."""

    def __init__(self, in_ch: int, out_ch: int, num_layers: int) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2, bias=False)]
        for _ in range(num_layers):
            layers += [nn.ConvTranspose2d(out_ch, out_ch, 2, stride=2, bias=False), ResBlock(out_ch, out_ch)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SwinUNETRDecoder(nn.Module):
    """``channels``: widths of the stride 2/4/8/16/32 features (``None`` at stride 2 if there is none)."""

    def __init__(self, channels: list[int | None], feature_size: int, num_classes: int) -> None:
        super().__init__()
        c2, c4, c8, c16, c32 = channels
        f = feature_size
        self.encoder1 = ResBlock(3, f)
        self.encoder2 = ResBlock(c2, f) if c2 else ResBlock(f, f, stride=2)
        self.from_full_res = c2 is None
        self.encoder3 = ResBlock(c4, 2 * f)
        self.encoder4 = ResBlock(c8, 4 * f)
        self.skip16 = nn.Identity() if c16 == 8 * f else ResBlock(c16, 8 * f)
        self.encoder10 = ResBlock(c32, 16 * f)
        self.decoder5 = UpBlock(16 * f, 8 * f)
        self.decoder4 = UpBlock(8 * f, 4 * f)
        self.decoder3 = UpBlock(4 * f, 2 * f)
        self.decoder2 = UpBlock(2 * f, f)
        self.decoder1 = UpBlock(f, f)
        self.out = nn.Conv2d(f, num_classes, 1)

    def forward(self, image: torch.Tensor, features: list[torch.Tensor | None]) -> torch.Tensor:
        s2, s4, s8, s16, s32 = features
        enc0 = self.encoder1(image)
        enc1 = self.encoder2(enc0 if self.from_full_res else s2)
        x = self.encoder10(s32)
        x = self.decoder5(x, self.skip16(s16))
        x = self.decoder4(x, self.encoder4(s8))
        x = self.decoder3(x, self.encoder3(s4))
        x = self.decoder2(x, enc1)
        x = self.decoder1(x, enc0)
        return self.out(x)


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------


class SwinUNETR(nn.Module):
    """``encoder`` + adapter to five skip levels + :class:`SwinUNETRDecoder`.

    ``kind`` is ``vit`` (timm ViT), ``timm`` (timm hierarchical, ``features_only``), ``cnn`` (smp encoder)
    or ``retsam`` (RetSAM's MONAI Swin without its last patch merging).
    """

    def __init__(
        self,
        encoder: nn.Module,
        kind: str,
        num_classes: int,
        feature_size: int = 48,
        input_norm: str = "imagenet",
        layer_decay: float | None = None,
    ) -> None:
        super().__init__()
        if input_norm not in ("imagenet", "unit"):
            raise ValueError(f"input_norm must be 'imagenet' or 'unit', got {input_norm!r}")
        if layer_decay and kind != "vit":
            raise ValueError("layer_decay is only supported for ViT encoders")
        self.encoder, self.kind, self.input_norm, self.layer_decay = encoder, kind, input_norm, layer_decay
        f = feature_size

        if kind == "vit":
            depth, dim = len(encoder.blocks), encoder.embed_dim
            self.indices = [depth * k // 4 - 1 for k in (1, 2, 3, 4)]
            self.adapter = nn.ModuleList(
                [ProgressiveUp(dim, f, 2), ProgressiveUp(dim, 2 * f, 1), ProgressiveUp(dim, 4 * f, 0)]
            )
            self.pool = nn.MaxPool2d(2)
            channels: list[int | None] = [f, 2 * f, 4 * f, dim, dim]
        elif kind == "timm":
            info = encoder.feature_info
            self.timm_channels = info.channels()
            reductions = info.reduction()
            if reductions == [4, 8, 16, 32]:
                channels = [None, *self.timm_channels]
            elif reductions == [2, 4, 8, 16, 32]:
                channels = list(self.timm_channels)
            else:
                raise ValueError(f"timm encoder strides {reductions} are not 4..32 or 2..32")
        elif kind == "retsam":
            channels = [None, *STAGE_CHANNELS]
        elif kind == "cnn":
            channels = list(encoder.out_channels[1:])
            if len(channels) != 5:
                raise ValueError(f"CNN encoder needs 5 stages (strides 2..32), got {encoder.out_channels}")
        else:
            raise ValueError(f"Unknown encoder kind {kind!r}")
        self.decoder = SwinUNETRDecoder(channels, feature_size, num_classes)

    def encode(self, image: torch.Tensor) -> list[torch.Tensor | None]:
        x = to_unit_range(image) if self.input_norm == "unit" else image
        if self.kind == "vit":
            hidden = self.encoder.forward_intermediates(
                x, indices=self.indices, norm=False, output_fmt="NCHW", intermediates_only=True
            )
            ups = [adapter(h) for adapter, h in zip(self.adapter, hidden[:3], strict=True)]
            return [*ups, hidden[3], self.pool(hidden[3])]
        if self.kind == "retsam":
            return [None, *retsam_stage_features(self.encoder, retsam_input(x))]
        if self.kind == "timm":
            features = [_to_nchw(f, c) for f, c in zip(self.encoder(x), self.timm_channels, strict=True)]
            return [None, *features] if len(features) == 4 else features
        return list(self.encoder(x)[1:])

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.decoder(image, self.encode(image))

    def param_groups(self, lr: float, weight_decay: float, encoder_lr_mult: float = 1.0) -> list[dict]:
        if self.kind == "vit":
            return vit_param_groups(self, self.encoder, self.layer_decay, lr, weight_decay, encoder_lr_mult)
        encoder_ids = {id(p) for p in self.encoder.parameters()}
        trainable = [p for p in self.parameters() if p.requires_grad]
        groups = [
            {"params": [p for p in trainable if id(p) not in encoder_ids], "lr": lr},
            {"params": [p for p in trainable if id(p) in encoder_ids], "lr": lr * encoder_lr_mult},
        ]
        return [{**g, "weight_decay": weight_decay} for g in groups if g["params"]]


def _to_nchw(feature: torch.Tensor, channels: int) -> torch.Tensor:
    """timm Swin returns channels-last feature maps."""
    if feature.shape[1] != channels and feature.shape[-1] == channels:
        return feature.permute(0, 3, 1, 2).contiguous()
    return feature


# ---------------------------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------------------------


@register("swinunetr")
def build_swinunetr(config: ModelConfig, context: BuildContext) -> nn.Module:
    own, rest = split_params(config.params, DEFAULTS)
    if rest:
        raise ValueError(f"Unknown model.params for arch 'swinunetr': {sorted(rest)}")
    if context.image_size is None or context.image_size % 32:
        raise ValueError(f"swinunetr needs image_size divisible by 32, got {context.image_size}")
    weights = config.encoder_weights if context.pretrained else None
    local_file = weights is not None and looks_like_path(weights)

    if is_vit_encoder(config.encoder):
        if own["input_norm"] is not None or own["weights_prefix"] is not None:
            raise ValueError("input_norm / weights_prefix are fixed by the ViT backbone definition")
        encoder, spec = create_vit_backbone(config, context)
        kind, input_norm = "vit", spec.input_norm
        if own["grad_checkpointing"]:
            enable_block_checkpointing(encoder.blocks)
    elif config.encoder == "retsam":
        if own["input_norm"] is not None or own["weights_prefix"] is not None:
            raise ValueError("input_norm / weights_prefix are fixed for the RetSAM encoder")
        if weights is not None and not local_file:
            raise ValueError(f"encoder retsam takes encoder_weights as a local file or null, got {weights!r}")
        encoder = retsam_swin(grad_checkpointing=own["grad_checkpointing"])
        encoder.layers4[0].downsample = None  # stride 64: beyond the decoder's deepest level
        if weights is not None:
            load_retsam_encoder(encoder, Path(weights))
        kind, input_norm = "retsam", "imagenet"  # converted to RetSAM's statistics inside encode()
    elif config.encoder.startswith("tu-"):
        if local_file or own["weights_prefix"] is not None:
            raise ValueError("timm (tu-) encoders take encoder_weights 'imagenet' or null, not a local file")
        kwargs = {"img_size": context.image_size} if needs_img_size(config.encoder) else {}
        encoder = timm.create_model(
            config.encoder[3:], features_only=True, pretrained=weights == "imagenet", **kwargs
        )
        kind, input_norm = "timm", own["input_norm"] or "imagenet"
        if own["grad_checkpointing"]:
            encoder.set_grad_checkpointing(True)
    else:
        if own["grad_checkpointing"]:
            raise ValueError("grad_checkpointing is supported for ViT, timm and RetSAM encoders only")
        # Only a config error when weights are actually loaded: a checkpoint skeleton (pretrained=False)
        # keeps the training config's weights_prefix but loads no encoder file.
        if context.pretrained and own["weights_prefix"] is not None and not local_file:
            raise ValueError("weights_prefix needs encoder_weights to be a local file")
        encoder = smp.encoders.get_encoder(
            config.encoder, in_channels=3, depth=5, weights=None if local_file else weights
        )
        if local_file:
            load_encoder_weights(encoder, Path(weights), own["weights_prefix"])
        kind, input_norm = "cnn", own["input_norm"] or "imagenet"

    model = SwinUNETR(
        encoder,
        kind,
        num_classes=context.num_classes,
        feature_size=own["feature_size"],
        input_norm=input_norm,
        layer_decay=own["layer_decay"],
    )
    if own["freeze_encoder"]:
        freeze_module(model.encoder)
    return model
