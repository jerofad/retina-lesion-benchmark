"""ViT segmenter: shapes, optimiser groups, checkpointing, RETFound/MAE and MedSAM/SAM weight loading."""

from __future__ import annotations

import argparse

import pytest
import timm
import torch

from lesionbench.models import ModelConfig, build_model, param_groups

TINY = "timm:vit_tiny_patch16_224"
SIZE = 64


def _vitseg(encoder=TINY, weights=None, size=SIZE, **params):
    return build_model(ModelConfig("vitseg", encoder, weights, params), num_classes=3, image_size=size)


def test_output_is_full_resolution():
    model = _vitseg().eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, SIZE, SIZE)).shape == (2, 3, SIZE, SIZE)
    assert model.indices == [2, 5, 8, 11]  # vit_tiny has 12 blocks


def test_image_size_must_be_divisible_by_32():
    with pytest.raises(ValueError, match="divisible by 32"):
        _vitseg(size=48)
    with pytest.raises(ValueError, match="Unknown model.params"):
        _vitseg(layer_decy=0.7)


def test_layer_decay_groups_cover_every_parameter_once():
    model = _vitseg(layer_decay=0.5)
    groups = param_groups(model, lr=1.0, weight_decay=0.0, encoder_lr_mult=0.1)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    lrs = {g["lr"] for g in groups}
    assert 1.0 in lrs  # decoder
    # 14 encoder layers (embeddings, 12 blocks, final norm): 0.1 * 0.5 ** (13 - layer)
    assert sorted(lrs - {1.0}) == pytest.approx(sorted(0.1 * 0.5 ** (13 - k) for k in range(14)))
    block0 = model.encoder.blocks[0].attn.qkv.weight
    assert next(g["lr"] for g in groups if any(p is block0 for p in g["params"])) == pytest.approx(0.1 * 0.5**12)


def test_frozen_encoder():
    model = _vitseg(freeze_encoder=True)
    model.train()
    assert not model.encoder.training
    groups = param_groups(model, lr=1.0, weight_decay=0.0)
    assert len(groups) == 1
    assert {id(p) for p in groups[0]["params"]}.isdisjoint(id(p) for p in model.encoder.parameters())


def test_grad_checkpointing_gives_the_same_gradients():
    torch.manual_seed(0)
    plain = _vitseg()
    checkpointed = _vitseg(grad_checkpointing=True)
    checkpointed.load_state_dict(plain.state_dict())
    x = torch.randn(1, 3, SIZE, SIZE)
    for model in (plain, checkpointed):
        model.train()
        model(x).square().mean().backward()
    a = plain.encoder.blocks[3].mlp.fc1.weight.grad
    b = checkpointed.encoder.blocks[3].mlp.fc1.weight.grad
    assert torch.allclose(a, b, atol=1e-6)


def test_mae_style_checkpoint_is_loaded_and_resized(tmp_path):
    """RETFound ships ``{"model": state, "args": Namespace, ...}`` with timm names at 224 px (+ MAE decoder)."""
    source = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
    state = dict(source.state_dict())
    state["mask_token"] = torch.zeros(1, 1, 192)
    state["decoder_embed.weight"] = torch.zeros(4, 192)
    torch.save({"model": state, "epoch": 3, "args": argparse.Namespace(lr=1e-3)}, tmp_path / "mae.pth")

    model = _vitseg(weights=str(tmp_path / "mae.pth"))
    key = "blocks.4.attn.qkv.weight"
    assert torch.equal(model.encoder.state_dict()[key], source.state_dict()[key])
    assert model.encoder.pos_embed.shape[1] == 1 + (SIZE // 16) ** 2  # resampled from 14x14


def test_wrong_checkpoint_is_rejected(tmp_path):
    other = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0)
    torch.save(other.state_dict(), tmp_path / "small.pth")
    with pytest.raises((ValueError, RuntimeError)):
        _vitseg(weights=str(tmp_path / "small.pth"))


def _to_sam_names(key: str) -> str:
    return "image_encoder." + key.replace("mlp.fc", "mlp.lin")


def _to_hf_names(key: str) -> str:
    for timm_name, hf_name in (
        ("blocks.", "layers."), ("norm1.", "layer_norm1."), ("norm2.", "layer_norm2."), ("mlp.fc", "mlp.lin"),
        ("patch_embed.proj.", "patch_embed.projection."), ("neck.0.", "neck.conv1."),
        ("neck.1.", "neck.layer_norm1."), ("neck.2.", "neck.conv2."), ("neck.3.", "neck.layer_norm2."),
    ):  # fmt: skip
        key = key.replace(timm_name, hf_name)
    return "vision_encoder." + key


@pytest.mark.parametrize("rename", [_to_sam_names, _to_hf_names], ids=["segment-anything", "transformers"])
def test_medsam_checkpoint(tmp_path, rename):
    """medsam_vit_b.pth (segment-anything names) and wanglab/medsam-vit-base (transformers names),
    both with 1024 px position tables."""
    source = timm.create_model("samvit_base_patch16", pretrained=False, img_size=128, num_classes=0)
    state = {rename(k): v for k, v in source.state_dict().items()}
    state["prompt_encoder.point_embeddings.0.weight"] = torch.zeros(1, 256)
    state["mask_decoder.iou_token.weight"] = torch.zeros(1, 256)
    torch.save(state, tmp_path / "medsam_vit_b.pth")

    model = _vitseg("medsam", str(tmp_path / "medsam_vit_b.pth"))
    assert model.input_norm == "unit"
    encoder = model.encoder.state_dict()
    assert torch.equal(encoder["blocks.1.mlp.fc1.weight"], source.state_dict()["blocks.1.mlp.fc1.weight"])
    assert encoder["pos_embed"].shape == (1, SIZE // 16, SIZE // 16, 768)  # resized from 8x8
    assert encoder["blocks.2.attn.rel_pos_h"].shape[0] == 2 * (SIZE // 16) - 1  # global-attention block
    with torch.no_grad():
        assert model.eval()(torch.randn(1, 3, SIZE, SIZE)).shape == (1, 3, SIZE, SIZE)


def test_named_backbones_need_a_local_checkpoint():
    with pytest.raises(ValueError, match="local checkpoint"):
        _vitseg("medsam", "imagenet")
    with pytest.raises(ValueError, match="Unknown vitseg encoder"):
        _vitseg("dinov9")
    # Skeleton build for checkpoint loading ignores the weights path entirely.
    model = build_model(ModelConfig("vitseg", "medsam", "/nonexistent/medsam.pth"), 3, SIZE, pretrained=False)
    assert model.input_norm == "unit"
