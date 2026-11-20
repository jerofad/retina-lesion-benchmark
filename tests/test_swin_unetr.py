"""Swin-UNETR decoder on Swin, plain-ViT and CNN encoders."""

from __future__ import annotations

import pytest
import timm
import torch

from lesionbench.losses import build_loss
from lesionbench.models import ModelConfig, build_model, param_groups
from lesionbench.models.swin_unetr import SwinUNETRDecoder

SIZE = 64


def _model(encoder, weights=None, size=SIZE, **params):
    return build_model(ModelConfig("swinunetr", encoder, weights, params), num_classes=3, image_size=size)


@pytest.mark.parametrize(
    ("encoder", "size", "params"),
    [
        ("tu-swin_tiny_patch4_window7_224", 128, {}),
        ("resnet18", SIZE, {"input_norm": "unit"}),
        ("timm:vit_tiny_patch16_224", SIZE, {"feature_size": 24}),
        ("tu-convnext_atto", SIZE, {}),
    ],
)
def test_every_encoder_kind_gives_full_resolution_logits(encoder, size, params):
    model = _model(encoder, size=size, **params).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, size, size)).shape == (2, 3, size, size)


def test_swin_t_matches_the_monai_channel_plan():
    """Swin-T widths 96/192/384/768 are 2F/4F/8F/16F for F = 48: the stride-16 skip is used as is."""
    model = _model("tu-swin_tiny_patch4_window7_224", size=128)
    assert model.kind == "timm" and model.decoder.from_full_res
    assert isinstance(model.decoder.skip16, torch.nn.Identity)


def test_decoder_shapes():
    decoder = SwinUNETRDecoder([16, 32, 64, 128, 256], feature_size=16, num_classes=2)
    widths, strides = [16, 32, 64, 128, 256], [2, 4, 8, 16, 32]
    features = [torch.randn(1, c, SIZE // s, SIZE // s) for c, s in zip(widths, strides, strict=True)]
    assert decoder(torch.randn(1, 3, SIZE, SIZE), features).shape == (1, 2, SIZE, SIZE)


def test_vit_layer_decay_and_frozen_encoder():
    model = _model("timm:vit_tiny_patch16_224", layer_decay=0.5)
    groups = param_groups(model, lr=1.0, weight_decay=0.0, encoder_lr_mult=0.1)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    assert len(groups) == 1 + 14  # decoder + (embeddings, 12 blocks, final norm)

    frozen = _model("resnet18", freeze_encoder=True)
    frozen.train()
    assert not frozen.encoder.training
    grouped = {id(p) for g in param_groups(frozen, lr=1.0, weight_decay=0.0) for p in g["params"]}
    assert grouped.isdisjoint(id(p) for p in frozen.encoder.parameters())


@pytest.mark.parametrize(
    ("encoder", "params", "encoder_lr_mult"),
    [
        # as in the frozen MedSAM / RETFound configs: options that only matter for a trainable ViT
        ("timm:vit_tiny_patch16_224", {"layer_decay": 0.75, "grad_checkpointing": True}, 0.1),
        ("resnet18", {}, 1.0),  # as in the frozen FLAIR config: a CNN with BatchNorm
    ],
)
def test_frozen_encoder_is_unchanged_by_training(encoder, params, encoder_lr_mult):
    torch.manual_seed(0)
    model = _model(encoder, freeze_encoder=True, **params)
    groups = param_groups(model, lr=1e-2, weight_decay=1e-2, encoder_lr_mult=encoder_lr_mult)
    in_optimizer = [id(p) for g in groups for p in g["params"]]
    assert set(in_optimizer).isdisjoint(id(p) for p in model.encoder.parameters())
    assert sorted(in_optimizer) == sorted(id(p) for p in model.parameters() if p.requires_grad)
    if model.kind == "vit":
        assert all(p.requires_grad for p in model.adapter.parameters())
    encoder_before = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    trainable_before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    optimizer = torch.optim.AdamW(groups)
    loss_fn = build_loss({"name": "bce_dice"})
    model.train()
    assert not any(module.training for module in model.encoder.modules())
    for _ in range(2):
        target = (torch.rand(2, 3, SIZE, SIZE) > 0.9).float()
        valid, fov = torch.ones(2, 3, dtype=torch.bool), torch.ones(2, 1, SIZE, SIZE)
        loss = loss_fn(model(torch.randn(2, 3, SIZE, SIZE)), target, valid, fov)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert all(p.grad is None for p in model.encoder.parameters())
    encoder_after = model.encoder.state_dict()  # weights and BatchNorm running statistics
    assert all(torch.equal(encoder_after[k], v) for k, v in encoder_before.items())
    trainable_after = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert all(not torch.equal(p, trainable_before[n]) for n, p in trainable_after.items())


def test_vit_without_layer_decay_trains_the_encoder_at_the_base_rate():
    """RETFound base-rate config (layer_decay null, encoder_lr_mult 1.0) vs the benchmark (0.75, 0.1)."""

    def encoder_lrs(model, encoder_lr_mult):
        groups = param_groups(model, lr=3e-4, weight_decay=1e-4, encoder_lr_mult=encoder_lr_mult)
        ids = [id(p) for g in groups for p in g["params"]]
        assert len(ids) == len(set(ids)) == len(list(model.parameters()))
        lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
        return {lr_of[id(p)] for p in model.encoder.parameters()}

    base_rate = _model("timm:vit_tiny_patch16_224", grad_checkpointing=True)
    assert encoder_lrs(base_rate, 1.0) == {3e-4}
    benchmark = _model("timm:vit_tiny_patch16_224", layer_decay=0.75, grad_checkpointing=True)
    lrs = encoder_lrs(benchmark, 0.1)
    assert min(lrs) == pytest.approx(3e-5 * 0.75**13) and max(lrs) == pytest.approx(3e-5)  # depth 12


def test_cnn_encoder_lr_multiplier():
    model = _model("resnet18")
    groups = param_groups(model, lr=1.0, weight_decay=0.0, encoder_lr_mult=0.1)
    assert [g["lr"] for g in groups] == pytest.approx([1.0, 0.1])
    assert {id(p) for p in groups[1]["params"]} == {id(p) for p in model.encoder.parameters()}


def test_foundation_weights_load_through_swinunetr(tmp_path):
    from safetensors.torch import save_file

    vit = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
    torch.save({"model": vit.state_dict()}, tmp_path / "mae.pth")
    model = _model("timm:vit_tiny_patch16_224", str(tmp_path / "mae.pth"))
    key = "blocks.7.mlp.fc2.weight"
    assert torch.equal(model.encoder.state_dict()[key], vit.state_dict()[key])

    cnn = _model("resnet18")
    save_file(
        {"vision_model.model." + k: v.clone() for k, v in cnn.encoder.state_dict().items()},
        str(tmp_path / "flair.safetensors"),
    )
    model = _model("resnet18", str(tmp_path / "flair.safetensors"), weights_prefix="vision_model.model.")
    assert torch.equal(model.encoder.conv1.weight, cnn.encoder.conv1.weight)


def test_invalid_options():
    with pytest.raises(ValueError, match="layer_decay"):
        _model("resnet18", layer_decay=0.7)
    with pytest.raises(ValueError, match="grad_checkpointing"):
        _model("resnet18", grad_checkpointing=True)
    with pytest.raises(ValueError, match="fixed by the ViT"):
        _model("medsam", input_norm="imagenet")
    with pytest.raises(ValueError, match="divisible by 32"):
        _model("resnet18", size=48)
    with pytest.raises(ValueError, match="Unknown model.params"):
        _model("resnet18", feature_sise=24)
    # Skeleton build for checkpoint loading never touches the weights path.
    model = build_model(ModelConfig("swinunetr", "retfound", "/nonexistent.pth"), 3, SIZE, pretrained=False)
    assert model.kind == "vit"


def test_flair_style_checkpoint_rebuilds_without_weights(tmp_path):
    """evaluate_checkpoint rebuilds the model with pretrained=False from the *training* config, which
    still carries weights_prefix. That must not raise (it used to, after the whole training run)."""
    from safetensors.torch import save_file

    cnn = _model("resnet18")
    weights = tmp_path / "flair.safetensors"
    save_file(
        {"vision_model.model." + k: v.clone() for k, v in cnn.encoder.state_dict().items()}, str(weights)
    )
    config = ModelConfig(
        "swinunetr", "resnet18", str(weights), {"weights_prefix": "vision_model.model.", "input_norm": "unit"}
    )
    trained = build_model(config, num_classes=3, image_size=SIZE)
    weights.unlink()  # the skeleton build must not need the file either
    skeleton = build_model(config, num_classes=3, image_size=SIZE, pretrained=False)
    skeleton.load_state_dict(trained.state_dict())  # strict: identical architecture
    assert skeleton.input_norm == "unit"
    # Asking for a prefix without a local file is still an error when weights are really loaded.
    with pytest.raises(ValueError, match="weights_prefix needs"):
        _model("resnet18", "imagenet", weights_prefix="vision_model.model.")
