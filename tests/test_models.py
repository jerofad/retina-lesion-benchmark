"""Model registry: output contract, options, freezing, optimiser groups, checkpoint round trip."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from lesionbench.models import ModelConfig, available_architectures, build_model, param_groups
from lesionbench.models.smp_models import needs_img_size

SIZE = 64


def _encoder_for(arch: str) -> str:
    return {"segformer": "mit_b0", "vitseg": "timm:vit_tiny_patch16_224"}.get(arch, "resnet18")


@pytest.mark.parametrize("arch", available_architectures())
def test_every_architecture_returns_full_resolution_logits(arch):
    model = build_model(ModelConfig(arch, _encoder_for(arch), None), num_classes=4, image_size=SIZE).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, SIZE, SIZE))
    assert out.shape == (2, 4, SIZE, SIZE)


def test_swin_encoder_gets_image_size():
    assert needs_img_size("tu-swin_tiny_patch4_window7_224")
    assert not needs_img_size("tu-convnext_tiny") and not needs_img_size("resnet34")
    config = ModelConfig("upernet", "tu-swin_tiny_patch4_window7_224", None)
    model = build_model(config, num_classes=3, image_size=128).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 3, 128, 128)).shape == (1, 3, 128, 128)
    with pytest.raises(ValueError, match="fixed input size"):
        build_model(config, num_classes=3)


def test_misspelled_params_are_rejected():
    with pytest.raises(ValueError, match="decoder_chanels"):
        build_model(ModelConfig("unet", "resnet18", None, {"decoder_chanels": [8, 8, 8, 8, 8]}), 2)
    with pytest.raises(ValueError, match="classes"):
        build_model(ModelConfig("unet", "resnet18", None, {"classes": 3}), 2)
    # Known smp options pass through.
    model = build_model(ModelConfig("unet", "resnet18", None, {"decoder_channels": [32, 16, 8, 8, 8]}), 2)
    assert model.segmentation_head[0].in_channels == 8


def test_unknown_arch():
    with pytest.raises(ValueError, match="Unknown arch"):
        build_model(ModelConfig("nope", "resnet18", None), 2)


def test_frozen_encoder_stays_in_eval_mode_and_out_of_the_optimiser():
    model = build_model(ModelConfig("unet", "resnet18", None, {"freeze_encoder": True}), 2)
    model.train()
    assert not model.encoder.training and model.decoder.training
    assert not any(p.requires_grad for p in model.encoder.parameters())
    groups = param_groups(model, lr=1e-3, weight_decay=0.0)
    grouped = {id(p) for g in groups for p in g["params"]}
    assert grouped == {id(p) for p in model.parameters() if p.requires_grad}
    running_mean = model.encoder.bn1.running_mean.clone()
    model(torch.randn(2, 3, SIZE, SIZE))
    assert torch.equal(model.encoder.bn1.running_mean, running_mean)


def test_encoder_lr_multiplier_splits_groups():
    model = build_model(ModelConfig("unet", "resnet18", None), 2)
    groups = param_groups(model, lr=1e-3, weight_decay=1e-4, encoder_lr_mult=0.1)
    assert [g["lr"] for g in groups] == pytest.approx([1e-4, 1e-3])
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    assert {id(p) for p in groups[0]["params"]} == {id(p) for p in model.encoder.parameters()}
    assert len(param_groups(model, lr=1e-3, weight_decay=1e-4)) == 1


def test_model_defined_param_groups_take_precedence():
    class Custom(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Conv2d(3, 2, 1)

        def param_groups(self, lr, weight_decay, encoder_lr_mult):
            return [{"params": list(self.parameters()), "lr": lr * 2, "weight_decay": weight_decay}]

    assert param_groups(Custom(), lr=1.0, weight_decay=0.0)[0]["lr"] == 2.0
    with pytest.raises(ValueError, match="encoder_lr_mult"):
        param_groups(nn.Conv2d(3, 2, 1), lr=1.0, weight_decay=0.0, encoder_lr_mult=0.1)


def test_skeleton_build_does_not_load_weights(tmp_path):
    missing = str(tmp_path / "missing.pth")
    with pytest.raises(FileNotFoundError):
        build_model(ModelConfig("unet", "resnet18", missing), 2)
    # pretrained=False (checkpoint loading) must not touch the weights path or the network.
    model = build_model(ModelConfig("unet", "resnet18", missing), 2, pretrained=False)
    assert isinstance(model, nn.Module)


def test_flair_style_prefixed_checkpoint_and_unit_input(tmp_path):
    """FLAIR stores its torchvision ResNet under ``vision_model.model.`` next to a text encoder."""
    from safetensors.torch import save_file

    from lesionbench.models.common import to_unit_range

    source = build_model(ModelConfig("unet", "resnet18", None), 2)
    state = {"vision_model.model." + k: v.clone() for k, v in source.encoder.state_dict().items()}
    state["text_model.model.embeddings.weight"] = torch.zeros(3, 4)
    save_file(state, str(tmp_path / "model.safetensors"))
    weights = str(tmp_path / "model.safetensors")

    params = {"weights_prefix": "vision_model.model.", "input_norm": "unit"}
    model = build_model(ModelConfig("unet", "resnet18", weights, params), 2).eval()
    assert torch.equal(model.encoder.conv1.weight, source.encoder.conv1.weight)

    # The hook feeds the network [0, 1] intensities; parameter names are unchanged.
    plain = build_model(ModelConfig("unet", "resnet18", None), 2).eval()
    plain.load_state_dict(model.state_dict())
    x = torch.randn(1, 3, SIZE, SIZE)
    with torch.no_grad():
        assert torch.allclose(model(x), plain(to_unit_range(x)), atol=1e-5)

    with pytest.raises(ValueError, match="No entries under weights_prefix"):
        build_model(ModelConfig("unet", "resnet18", weights, {"weights_prefix": "image_encoder."}), 2)
    with pytest.raises(ValueError, match="input_norm"):
        build_model(ModelConfig("unet", "resnet18", None, {"input_norm": "zscore"}), 2)
