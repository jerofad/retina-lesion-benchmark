"""RetSAM (Wang et al., 2026, arXiv 2602.07012), fine-tuned end to end with its own decoder.

RetSAM is a retinal SwinUNETR, not a SAM model: MONAI's 2D ``SwinTransformer`` (patch 4, window 10, width 128,
depths 2/2/18/2, heads 4/8/16/32) with one SwinUNETR-style decoder per task (feature size 128). The public
checkpoint (Hugging Face ``JerryWzh/RetSAM_public``) has five task decoders; we keep the encoder and the
lesion decoder (``decoder_modules.4``, task ``lesion_s1``) and replace that decoder's output convolution with
a fresh one for our lesions. Everything is then trained with the benchmark protocol.

Layout (F = 128; strides relative to the input)::

    image ---------------------------- encoder1 (3 -> F) --------------------------- decoder1 (x4 up) -> out
    stride 4  patch embedding -------- encoder2 (F) ------------------------------- decoder2
    stride 8  stage 1 + merge -------- encoder3 (2F) ------------------------- decoder3
    stride 16 stage 2 + merge -------- encoder4 (4F) --------------------- decoder4
    stride 32 stage 3 + merge -------- (8F, raw) ------------------- decoder5
    stride 64 stage 4 + merge -------- encoder10 (16F) ------------/

This is MONAI's ``SwinUNETR`` except that the last up-block upsamples by the patch size (4) instead of 2,
which is why MONAI's class cannot be used directly. Module names follow RetSAM's ``Decoder_Module``, so its
weights load by renaming two prefixes (:func:`remap_retsam_state`).

Input: RetSAM normalises ``[0, 1]`` RGB with fundus statistics (``RETSAM_MEAN``/``RETSAM_STD``); the
ImageNet-normalised batch is converted inside ``forward``, so the data pipeline is the same for every model.

Test-set overlap (disclose with every result): RetSAM's stage-2 pretraining used pseudo-labels (from teachers
trained on private data) on all of DDR (13,673 images, which include the DDR lesion test images) and all of
DIARETDB1, with no held-out test split (RetSAM technical report, Table 2 and p. 28).

Config::

    model:
      arch: retsam
      encoder: retsam
      encoder_weights: weights/retsam/retsam_lesion.pth  # scripts/extract_retsam_weights.py; null: random
      params:
        freeze_encoder: false
        grad_checkpointing: false     # recompute the Swin blocks in backward (MONAI use_checkpoint)
        decoder_checkpointing: false  # recompute the stride-1 and stride-4 decoder blocks in backward

The encoder alone also fits the shared Swin-UNETR decoder (``arch: swinunetr``, ``encoder: retsam``, in
lesionbench/models/swin_unetr.py) through :func:`retsam_stage_features` and :func:`load_retsam_encoder`.

Needs ``monai`` (``pip install -e ".[retsam]"``); it is imported only when a RetSAM model is built.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping
from pathlib import Path

import torch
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

#: Input statistics of RetSAM's preprocessing (inference_modules/config.py in the RetSAM repository).
RETSAM_MEAN = (0.42575, 0.29737, 0.21294)
RETSAM_STD = (0.2767, 0.2024, 0.1686)

#: Architecture of the public checkpoint (RetSAM model card and inference_modules/config.py).
PATCH_SIZE = 4
WINDOW_SIZE = 10
FEATURE_SIZE = 128
DEPTHS = (2, 2, 18, 2)
NUM_HEADS = (4, 8, 16, 32)

#: Index of the lesion decoder among the public checkpoint's task decoders
#: (artery_vein, od_oc, tessellation, myopia, lesion_s1).
LESION_DECODER = 4

#: Every input side must be a multiple of this (patch 4, then four 2x merges).
SIZE_MULTIPLE = PATCH_SIZE * 2**4

#: Widths of the four stage outputs (before patch merging), at strides 4, 8, 16, 32.
STAGE_CHANNELS = tuple(FEATURE_SIZE * 2**i for i in range(len(DEPTHS)))

#: Patch merging after the last stage (stride 64, 16F channels). RetSAM's own decoder reads its output;
#: the shared Swin-UNETR decoder stops at stride 32, so that model drops it (:func:`load_retsam_encoder`).
LAST_MERGE_PREFIX = "layers4.0.downsample."

DEFAULTS = {"freeze_encoder": False, "grad_checkpointing": False, "decoder_checkpointing": False}


def retsam_swin(grad_checkpointing: bool = False) -> nn.Module:
    """RetSAM's encoder: MONAI's 2D ``SwinTransformer`` with the public checkpoint's settings."""
    from monai.networks.nets.swin_unetr import SwinTransformer

    return SwinTransformer(
        in_chans=3,
        embed_dim=FEATURE_SIZE,
        window_size=(WINDOW_SIZE, WINDOW_SIZE),
        patch_size=(PATCH_SIZE, PATCH_SIZE),
        depths=DEPTHS,
        num_heads=NUM_HEADS,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        use_checkpoint=grad_checkpointing,
        spatial_dims=2,
        downsample="merging",
        use_v2=False,
    )


def retsam_input(image: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalised batch -> RetSAM's input normalisation."""
    mean = image.new_tensor(RETSAM_MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(RETSAM_STD).view(1, 3, 1, 1)
    return (to_unit_range(image) - mean) / std


def retsam_stage_features(swin: nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    """Output of each Swin stage after its blocks and before its patch merging: strides 4, 8, 16, 32 with
    widths ``STAGE_CHANNELS`` (the features the shared Swin-UNETR decoder takes from a timm Swin).

    Each output is layer-normalised as RetSAM's decoders read the encoder (``proj_out(normalize=True)``,
    no parameters). The computation is MONAI 1.5.2's 2D ``BasicLayer.forward``, split before its
    ``downsample``: the merged map feeds the next stage exactly as in MONAI (tests/test_retsam.py checks
    this). A stage whose ``downsample`` was removed (the last one, for the shared decoder) ends there.
    ``x`` must already be in RetSAM's input normalisation (:func:`retsam_input`).
    """
    from einops import rearrange
    from monai.networks.nets.swin_unetr import compute_mask, get_window_size

    x = swin.pos_drop(swin.patch_embed(x))
    features = []
    for layer in (swin.layers1[0], swin.layers2[0], swin.layers3[0], swin.layers4[0]):
        b, _, h, w = x.shape
        window_size, shift_size = get_window_size((h, w), layer.window_size, layer.shift_size)
        x = rearrange(x.contiguous(), "b c h w -> b h w c")
        padded = [
            math.ceil(h / window_size[0]) * window_size[0],
            math.ceil(w / window_size[1]) * window_size[1],
        ]
        attn_mask = compute_mask(padded, window_size, shift_size, x.device)
        for block in layer.blocks:
            x = block(x, attn_mask)
        x = x.view(b, h, w, -1)
        features.append(swin.proj_out(rearrange(x, "b h w c -> b c h w"), normalize=True))
        if layer.downsample is not None:
            x = rearrange(layer.downsample(x), "b h w c -> b c h w")
    return features


class RetSAMDecoder(nn.Module):
    """RetSAM's ``Decoder_Module`` (same parameter names) for 2D input and patch size 4."""

    def __init__(
        self, num_classes: int, feature_size: int = FEATURE_SIZE, patch_size: int = PATCH_SIZE
    ) -> None:
        super().__init__()
        from monai.networks.blocks import UnetOutBlock, UnetrBasicBlock, UnetrUpBlock

        f = feature_size

        def basic(in_ch: int, out_ch: int) -> nn.Module:
            return UnetrBasicBlock(
                spatial_dims=2, in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1,
                norm_name="instance", res_block=True,
            )  # fmt: skip

        def up(in_ch: int, out_ch: int, factor: int = 2) -> nn.Module:
            return UnetrUpBlock(
                spatial_dims=2, in_channels=in_ch, out_channels=out_ch, kernel_size=3,
                upsample_kernel_size=factor, norm_name="instance", res_block=True,
            )  # fmt: skip

        self.encoder1 = basic(3, f)
        self.encoder2 = basic(f, f)
        self.encoder3 = basic(2 * f, 2 * f)
        self.encoder4 = basic(4 * f, 4 * f)
        self.encoder10 = basic(16 * f, 16 * f)
        self.decoder5 = up(16 * f, 8 * f)
        self.decoder4 = up(8 * f, 4 * f)
        self.decoder3 = up(4 * f, 2 * f)
        self.decoder2 = up(2 * f, f)
        self.decoder1 = up(f, f, factor=patch_size)  # stride 4 -> full resolution
        self.out = UnetOutBlock(spatial_dims=2, in_channels=f, out_channels=num_classes)
        #: Blocks at strides 1 and 4 hold most of the activation memory at 1024 px.
        self.checkpointing = False

    def _run(self, block: nn.Module, *args: torch.Tensor) -> torch.Tensor:
        if self.checkpointing and torch.is_grad_enabled():
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward(self, image: torch.Tensor, hidden: list[torch.Tensor]) -> torch.Tensor:
        enc0 = self._run(self.encoder1, image)
        enc1 = self._run(self.encoder2, hidden[0])
        enc2 = self.encoder3(hidden[1])
        enc3 = self.encoder4(hidden[2])
        dec4 = self.encoder10(hidden[4])
        dec3 = self.decoder5(dec4, hidden[3])
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self._run(self.decoder2, dec1, enc1)
        out = self._run(self.decoder1, dec0, enc0)
        return self.out(out)


class RetSAM(nn.Module):
    """MONAI Swin encoder (``.encoder``) + :class:`RetSAMDecoder` (``.decoder``); input converted inside."""

    def __init__(
        self, num_classes: int, grad_checkpointing: bool = False, decoder_checkpointing: bool = False
    ):
        super().__init__()
        self.encoder = retsam_swin(grad_checkpointing)
        self.decoder = RetSAMDecoder(num_classes)
        self.decoder.checkpointing = decoder_checkpointing
        self.register_buffer("input_mean", torch.tensor(RETSAM_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(RETSAM_STD).view(1, 3, 1, 1), persistent=False)

    def normalise(self, image: torch.Tensor) -> torch.Tensor:
        """ImageNet-normalised batch -> RetSAM's input normalisation."""
        return (to_unit_range(image) - self.input_mean) / self.input_std

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.normalise(image)
        hidden = self.encoder(x, normalize=True)  # RetSAM's setting: layer-normed stage outputs
        return self.decoder(x, hidden)


def remap_retsam_state(
    state: Mapping[str, torch.Tensor], decoder_index: int = LESION_DECODER
) -> dict[str, torch.Tensor]:
    """RetSAM names -> ours: ``swinViT.*`` -> ``encoder.*``, ``decoder_modules.<i>.*`` -> ``decoder.*``.

    The other task decoders are dropped; any other entry is an error (wrong file).
    """
    decoder_prefix = f"decoder_modules.{decoder_index}."
    out, unknown = {}, []
    for key, value in state.items():
        if key.startswith("swinViT."):
            out["encoder." + key[len("swinViT.") :]] = value
        elif key.startswith(decoder_prefix):
            out["decoder." + key[len(decoder_prefix) :]] = value
        elif not re.match(r"decoder_modules\.\d+\.", key):
            unknown.append(key)
    if unknown:
        raise ValueError(f"Unexpected entries in RetSAM weights ({len(unknown)}): {sorted(unknown)[:10]}")
    return out


def load_retsam_weights(model: RetSAM, path: Path | str, load_head: bool = False) -> None:
    """Load the encoder and lesion decoder from ``path`` (RetSAM names, see :func:`remap_retsam_state`).

    The output convolution ``decoder.out`` is left at its fresh initialisation unless ``load_head`` (only
    meaningful for a model built with RetSAM's own 5 lesion classes, as in the reference check). Every other
    parameter and buffer must be in the file with the right shape.
    """
    state = remap_retsam_state(load_state_dict_file(path))
    head = {k for k in model.state_dict() if k.startswith("decoder.out.")}
    if not load_head:
        state = {k: v for k, v in state.items() if k not in head}
    target = model.state_dict()
    wrong_shape = {k: (tuple(v.shape), tuple(target[k].shape)) for k, v in state.items()
                   if k in target and v.shape != target[k].shape}  # fmt: skip
    if wrong_shape:
        raise ValueError(f"RetSAM weights {path}: shape mismatch (file, model): {wrong_shape}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if load_head or k not in head]
    if missing or unexpected:
        raise ValueError(f"RetSAM weights {path} do not match: missing={missing}, unexpected={unexpected}")
    logger.info(
        "Loaded RetSAM weights from %s: %d encoder and %d decoder tensors (output layer %s)",
        path, sum(k.startswith("encoder.") for k in state), sum(k.startswith("decoder.") for k in state),
        "loaded" if load_head else "freshly initialised",
    )  # fmt: skip


def load_retsam_encoder(swin: nn.Module, path: Path | str) -> None:
    """Load RetSAM's encoder (``swinViT.*`` in ``path``) into ``swin`` (built by :func:`retsam_swin`).

    RetSAM's decoders in the file are not used. If ``swin`` has no last patch merging (removed for the
    shared Swin-UNETR decoder), its tensors (``LAST_MERGE_PREFIX``) are not used either. Everything else
    must match exactly (strict loading: a missing or unexpected tensor or a wrong shape raises).
    """
    state = remap_retsam_state(load_state_dict_file(path))
    encoder = {k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.")}
    n_decoder = len(state) - len(encoder)
    n_last_merge = 0
    if swin.layers4[0].downsample is None:
        last_merge = [k for k in encoder if k.startswith(LAST_MERGE_PREFIX)]
        n_last_merge = len(last_merge)
        for key in last_merge:
            del encoder[key]
    swin.load_state_dict(encoder, strict=True)
    logger.info(
        "Loaded RetSAM encoder from %s: %d tensors; not used: %d of the last patch merging, %d of RetSAM's "
        "lesion decoder", path, len(encoder), n_last_merge, n_decoder,
    )  # fmt: skip


@register("retsam")
def build_retsam(config: ModelConfig, context: BuildContext) -> nn.Module:
    own, rest = split_params(config.params, DEFAULTS)
    if rest:
        raise ValueError(f"Unknown model.params for arch 'retsam': {sorted(rest)}")
    if config.encoder != "retsam":
        raise ValueError(f"arch 'retsam' takes encoder: retsam, got {config.encoder!r}")
    if context.image_size is None or context.image_size % SIZE_MULTIPLE:
        raise ValueError(f"retsam needs image_size divisible by {SIZE_MULTIPLE}, got {context.image_size}")
    weights = config.encoder_weights if context.pretrained else None
    if weights is not None and not looks_like_path(weights):
        raise ValueError(f"retsam takes encoder_weights as a local file or null, got {weights!r}")

    model = RetSAM(
        context.num_classes,
        grad_checkpointing=own["grad_checkpointing"],
        decoder_checkpointing=own["decoder_checkpointing"],
    )
    if weights is not None:
        load_retsam_weights(model, weights)
    if own["freeze_encoder"]:
        freeze_module(model.encoder)
    return model
