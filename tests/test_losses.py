from __future__ import annotations

import pytest
import torch

from lesionbench.losses import BCELoss, DiceLoss, FocalLoss, TverskyLoss, build_loss

B, C, H, W = 2, 3, 8, 8
ALL_LOSSES = [BCELoss(), DiceLoss(), FocalLoss(), TverskyLoss(0.3, 0.7, 0.75)]


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, C, H, W, generator=g, requires_grad=True)
    target = (torch.rand(B, C, H, W, generator=g) > 0.8).float()
    valid = torch.ones(B, C, dtype=torch.bool)
    fov = torch.ones(B, 1, H, W, dtype=torch.bool)
    return logits, target, valid, fov


@pytest.mark.parametrize("loss_fn", ALL_LOSSES, ids=lambda l: type(l).__name__)
def test_invalid_channels_are_ignored(loss_fn):
    logits, target, valid, fov = batch()
    valid[0, 1] = False
    reference = loss_fn(logits, target, valid, fov)
    # Changing the prediction or target of an invalid channel must not change the loss...
    logits2, target2 = logits.detach().clone(), target.clone()
    logits2[0, 1] = 100.0
    target2[0, 1] = 1 - target2[0, 1]
    assert torch.allclose(loss_fn(logits2, target2, valid, fov), reference)
    # ...and gets no gradient.
    reference.backward()
    assert logits.grad[0, 1].abs().sum() == 0
    assert logits.grad[0, 0].abs().sum() > 0


@pytest.mark.parametrize("loss_fn", ALL_LOSSES, ids=lambda l: type(l).__name__)
def test_pixels_outside_fov_are_ignored(loss_fn):
    logits, target, valid, fov = batch()
    fov[:, :, :2] = False
    reference = loss_fn(logits, target, valid, fov)
    logits2 = logits.detach().clone()
    logits2[:, :, :2] = -50.0
    assert torch.allclose(loss_fn(logits2, target, valid, fov), reference)


@pytest.mark.parametrize("loss_fn", ALL_LOSSES, ids=lambda l: type(l).__name__)
def test_nothing_valid_gives_zero_loss_with_graph(loss_fn):
    logits, target, valid, fov = batch()
    loss = loss_fn(logits, target, torch.zeros_like(valid), fov)
    assert loss.item() == 0.0
    loss.backward()  # must not raise


def test_bce_matches_torch_on_unmasked_input():
    logits, target, valid, fov = batch()
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    assert torch.allclose(BCELoss()(logits, target, valid, fov), expected)


def test_dice_is_near_zero_for_perfect_prediction_and_rewards_empty_empty():
    _, target, valid, fov = batch()
    target[1, 2] = 0  # an absent lesion predicted absent counts as perfect
    perfect = (target * 2 - 1) * 50
    assert DiceLoss()(perfect, target, valid, fov).item() < 1e-3


def test_build_loss_variants():
    logits, target, valid, fov = batch()
    combo = build_loss({"name": "bce_dice"})
    manual = BCELoss()(logits, target, valid, fov) + DiceLoss()(logits, target, valid, fov)
    assert torch.allclose(combo(logits, target, valid, fov), manual)
    custom = build_loss({"name": "combined", "terms": {"bce": {"weight": 0.5}, "tversky": {"alpha": 0.3}}})
    assert custom(logits, target, valid, fov).item() > 0
    assert isinstance(build_loss({"name": "focal", "gamma": 1.0}), FocalLoss)
    with pytest.raises(ValueError):
        build_loss({"name": "nope"})
