"""Segmentation losses masked by the field of view and by the ``valid`` vector.

Every loss takes ``logits`` and ``target`` of shape ``[B, C, H, W]``, ``valid`` ``[B, C]``
(False where the image's dataset does not annotate lesion ``c``) and ``fov`` ``[B, 1, H, W]``.
Pixels outside the FOV and non-valid channels contribute nothing: an unannotated lesion is
*unknown*, never background.

Region losses (Dice, Tversky) are computed per image and channel and averaged over valid
``(image, channel)`` pairs. With ``smooth > 0`` an empty target with an empty prediction scores a
perfect 1, so absent lesions still teach the model to stay silent.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn


def pixel_weights(valid: torch.Tensor, fov: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Float ``[B, C, H, W]`` weights: 1 inside the FOV of valid channels, else 0."""
    return (fov.bool() & valid.bool()[:, :, None, None]).to(like.dtype).expand_as(like)


class MaskedLoss(nn.Module):
    def forward(
        self, logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, fov: torch.Tensor
    ) -> torch.Tensor:
        logits = logits.float()
        weights = pixel_weights(valid, fov, logits)
        if weights.sum() == 0:  # nothing annotated in this batch: zero loss that keeps the graph
            return logits.sum() * 0.0
        return self.compute(logits, target.float(), weights, valid.bool())

    def compute(
        self, logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError


class BCELoss(MaskedLoss):
    def __init__(self, pos_weight: float | None = None) -> None:
        super().__init__()
        self.pos_weight = pos_weight

    def compute(self, logits, target, weights, valid):
        pos_weight = None if self.pos_weight is None else logits.new_tensor(self.pos_weight)
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pos_weight)
        return (loss * weights).sum() / weights.sum()


class FocalLoss(MaskedLoss):
    def __init__(self, gamma: float = 2.0, alpha: float | None = 0.25) -> None:
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def compute(self, logits, target, weights, valid):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p_t = torch.exp(-bce)
        loss = (1 - p_t) ** self.gamma * bce
        if self.alpha is not None:
            loss = loss * (self.alpha * target + (1 - self.alpha) * (1 - target))
        return (loss * weights).sum() / weights.sum()


class TverskyLoss(MaskedLoss):
    """Tversky loss ``1 - TP / (TP + alpha FP + beta FN)``; ``alpha = beta = 0.5`` is Dice.

    ``gamma != 1`` gives the Focal-Tversky loss ``(1 - TI) ** gamma``.
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, gamma: float = 1.0, smooth: float = 1.0) -> None:
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth

    def compute(self, logits, target, weights, valid):
        prob = torch.sigmoid(logits) * weights
        target = target * weights
        dims = (2, 3)
        tp = (prob * target).sum(dims)
        fp = (prob * (1 - target)).sum(dims)
        fn = ((1 - prob) * target).sum(dims)
        index = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        # Select valid pairs before the power: d/dx x**gamma is infinite at 0 for gamma < 1, and
        # inf * 0 would leak NaN gradients into masked channels. The floor keeps it finite.
        return ((1 - index[valid]).clamp_min(1e-6) ** self.gamma).mean()


class DiceLoss(TverskyLoss):
    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__(alpha=0.5, beta=0.5, gamma=1.0, smooth=smooth)


class CombinedLoss(nn.Module):
    """Weighted sum of losses, e.g. BCE + Dice."""

    def __init__(self, terms: Mapping[str, tuple[float, MaskedLoss]]) -> None:
        super().__init__()
        self.weights = {name: weight for name, (weight, _) in terms.items()}
        self.terms = nn.ModuleDict({name: loss for name, (_, loss) in terms.items()})

    def forward(self, logits, target, valid, fov):
        return sum(self.weights[name] * loss(logits, target, valid, fov) for name, loss in self.terms.items())


LOSSES: dict[str, type[MaskedLoss]] = {
    "bce": BCELoss,
    "dice": DiceLoss,
    "focal": FocalLoss,
    "tversky": TverskyLoss,
}


def build_loss(config: Mapping) -> nn.Module:
    """Build a loss from config.

    Single loss::

        loss: {name: focal, gamma: 2.0}

    Weighted combination (``name`` may be ``bce_dice`` as a shortcut for BCE + Dice)::

        loss:
          name: combined
          terms:
            bce: {weight: 1.0}
            tversky: {weight: 1.0, alpha: 0.3, beta: 0.7, gamma: 0.75}
    """
    config = dict(config)
    name = config.pop("name")
    if name == "bce_dice":
        return CombinedLoss({"bce": (1.0, BCELoss()), "dice": (1.0, DiceLoss())})
    if name == "combined":
        terms = {}
        for term_name, params in config.pop("terms").items():
            params = dict(params or {})
            weight = float(params.pop("weight", 1.0))
            terms[term_name] = (weight, _build_single(term_name, params))
        return CombinedLoss(terms)
    return _build_single(name, config)


def _build_single(name: str, params: Mapping) -> MaskedLoss:
    if name not in LOSSES:
        raise ValueError(f"Unknown loss {name!r}; choose from {sorted(LOSSES)}, bce_dice or combined")
    return LOSSES[name](**params)
