"""Segmentation models behind one registry; see :mod:`lesionbench.models.registry` for the contract."""

from lesionbench.models import nnunet, retsam, smp_models, swin_unetr, vit_seg  # noqa: F401  (register them)
from lesionbench.models.registry import (
    BuildContext,
    ModelConfig,
    available_architectures,
    build_model,
    param_groups,
    register,
)

__all__ = [
    "BuildContext",
    "ModelConfig",
    "available_architectures",
    "build_model",
    "param_groups",
    "register",
]
