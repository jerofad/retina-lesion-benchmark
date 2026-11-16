"""Experiment configuration: a YAML file mapped onto typed dataclasses.

See ``configs/`` for examples. Any field can be overridden from the command line with dotted keys,
e.g. ``--set train.epochs=1 model.encoder_weights=null``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from lesionbench.data.lesions import CORE_LESIONS, Lesion, parse_lesions
from lesionbench.models import ModelConfig


@dataclass
class DataConfig:
    root: str = "data/raw"
    manifests: str = "data/manifests"
    train: list[str] = field(default_factory=lambda: ["idrid"])
    val: list[str] = field(default_factory=lambda: ["idrid"])
    lesions: list[str] = field(default_factory=lambda: [lesion.value for lesion in CORE_LESIONS])
    image_size: int = 1024
    crop_to_fov: bool = True
    clahe: bool = False
    augment: bool = True
    #: Cap the number of images (fixed, seeded subset) -- for smoke tests on CPU. ``None`` = all.
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    num_workers: int = 2

    @property
    def lesion_tuple(self) -> tuple[Lesion, ...]:
        return parse_lesions(self.lesions)


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-4
    #: Learning rate of the pretrained encoder relative to ``lr`` (e.g. 0.1 for foundation encoders).
    encoder_lr_mult: float = 1.0
    warmup_epochs: int = 0
    amp: bool = True  # only takes effect on CUDA
    device: str = "auto"  # auto | cpu | cuda | cuda:1 ...
    num_threads: int | None = None  # torch CPU threads; None = torch default
    grad_clip: float | None = 1.0
    log_every: int = 10
    #: Write the resumable ``last.pt`` (model + optimizer state) at most this often, and after the
    #: last epoch. Optimizer state of a ViT-L is several GB, so not after every short epoch.
    resume_save_minutes: float = 20.0


@dataclass
class EvalTarget:
    dataset: str
    splits: list[str] = field(default_factory=lambda: ["test"])
    max_samples: int | None = None


@dataclass
class ExperimentConfig:
    run_name: str
    seed: int = 0
    output_dir: str = "outputs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: dict[str, Any] = field(default_factory=lambda: {"name": "bce_dice"})
    train: TrainConfig = field(default_factory=TrainConfig)
    #: Evaluated with the best checkpoint after training.
    evaluate: list[EvalTarget] = field(default_factory=list)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: Path | str, overrides: Iterable[str] = ()) -> ExperimentConfig:
    with Path(path).open() as file:
        raw = yaml.safe_load(file) or {}
    raw.setdefault("run_name", Path(path).stem)
    for override in overrides:
        _apply_override(raw, override)
    return config_from_dict(raw)


def config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    raw = dict(raw)
    return ExperimentConfig(
        run_name=raw.pop("run_name"),
        seed=raw.pop("seed", 0),
        output_dir=raw.pop("output_dir", "outputs"),
        data=_build(DataConfig, raw.pop("data", {})),
        model=_build(ModelConfig, raw.pop("model", {})),
        loss=raw.pop("loss", {"name": "bce_dice"}),
        train=_build(TrainConfig, raw.pop("train", {})),
        evaluate=[_build(EvalTarget, target) for target in raw.pop("evaluate", [])],
        **_reject_unknown(raw, "top level"),
    )


def _build(cls, values: dict[str, Any] | None):
    values = dict(values or {})
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**values)


def _reject_unknown(raw: dict[str, Any], where: str) -> dict[str, Any]:
    if raw:
        raise ValueError(f"Unknown config keys at {where}: {sorted(raw)}")
    return {}


def _apply_override(raw: dict[str, Any], override: str) -> None:
    if "=" not in override:
        raise ValueError(f"Override must look like key.sub=value, got {override!r}")
    key, value = override.split("=", 1)
    node = raw
    *parents, leaf = key.split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = yaml.safe_load(value)


def dump_config(config: ExperimentConfig, path: Path | str) -> None:
    def plain(obj):
        if is_dataclass(obj):
            return {k: plain(v) for k, v in asdict(obj).items()}
        return obj

    with Path(path).open("w") as file:
        yaml.safe_dump(plain(config), file, sort_keys=False)
