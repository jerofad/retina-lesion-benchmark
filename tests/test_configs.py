"""Ablation configs and run lists stay in step with the benchmark protocol."""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import pytest

from lesionbench.config import load_config

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = sorted((REPO / "configs" / "benchmark").glob("*.yaml"))
FROZEN = sorted((REPO / "configs" / "frozen_encoder").glob("*_frozen.yaml"))
BASELR = REPO / "configs" / "retfound_baselr" / "swinunetr_retfound_baselr.yaml"


def _read_runlist(path: Path) -> list[dict]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def _assert_mirrors_benchmark(
    runlist: Path, configs: list[Path], benchmark_stem: Callable[[str], str]
) -> None:
    """Every (config, dataset, seed) once, named as train.sbatch names it, with the benchmark's time limit."""
    runs = _read_runlist(runlist)
    benchmark = {row["run_name"]: row for row in _read_runlist(REPO / "runs" / "benchmark.tsv")}

    names = [row["run_name"] for row in runs]
    assert len(names) == len(set(names)) == 9 * len(configs)
    for row in runs:
        stem = Path(row["config"]).stem
        assert row["run_name"] == f"{stem}__{row['dataset']}__s{row['seed']}"  # what train.sbatch names it
        assert (REPO / row["config"]).is_file()
        original = benchmark[f"{benchmark_stem(stem)}__{row['dataset']}__s{row['seed']}"]
        assert row["time"] == original["time"]
    assert {(Path(r["config"]).stem, r["dataset"], r["seed"]) for r in runs} == {
        (p.stem, dataset, seed) for p in configs for dataset in ("idrid", "ddr", "fgadr") for seed in "012"
    }


def test_every_benchmark_resnet_is_resnet50():
    """One ResNet backbone in the benchmark: the CNNs and both Swin-UNETR ResNet encoders are ResNet-50."""
    resnets = {}
    for path in BENCHMARK:
        model = load_config(path).model
        if model.encoder.startswith("resnet"):
            resnets[path.stem] = (model.encoder, model.encoder_weights)
    assert resnets == {
        "unet": ("resnet50", "imagenet"),
        "unetplusplus": ("resnet50", "imagenet"),
        "deeplabv3plus": ("resnet50", "imagenet"),
        "fpn": ("resnet50", "imagenet"),
        "swinunetr_r50_imagenet": ("resnet50", "imagenet"),
        "swinunetr_flair": ("resnet50", "weights/flair/model.safetensors"),
    }


def test_frozen_encoder_configs_exist():
    assert [p.stem for p in FROZEN] == [
        "swinunetr_flair_frozen", "swinunetr_medsam_frozen", "swinunetr_retfound_frozen",
    ]  # fmt: skip


@pytest.mark.parametrize("path", FROZEN, ids=lambda p: p.stem)
def test_frozen_config_differs_from_its_benchmark_config_only_in_freezing(path):
    """Same loss, data protocol and hyperparameters: only the run name and freeze_encoder change."""
    benchmark = load_config(REPO / "configs" / "benchmark" / f"{path.stem.removesuffix('_frozen')}.yaml")
    frozen = load_config(path)
    assert frozen.model.params["freeze_encoder"] is True
    assert benchmark.model.params.get("freeze_encoder", False) is False
    assert frozen.run_name == f"{path.stem}__idrid__s0"

    old, new = benchmark.to_dict(), frozen.to_dict()
    for config in (old, new):
        del config["run_name"]
        config["model"]["params"].pop("freeze_encoder", None)
    assert new == old


def test_frozen_encoder_runlist_mirrors_the_benchmark_runs():
    runlist = REPO / "runs" / "frozen_encoder.tsv"
    _assert_mirrors_benchmark(runlist, FROZEN, lambda stem: stem.removesuffix("_frozen"))


def test_baselr_config_differs_from_the_benchmark_retfound_config_only_in_encoder_lr():
    """Same loss, data protocol and hyperparameters: only the encoder learning rate and run name change."""
    benchmark = load_config(REPO / "configs" / "benchmark" / "swinunetr_retfound.yaml")
    baselr = load_config(BASELR)
    assert benchmark.model.params["layer_decay"] == 0.75 and benchmark.train.encoder_lr_mult == 0.1
    assert baselr.model.params["layer_decay"] is None and baselr.train.encoder_lr_mult == 1.0
    assert baselr.run_name == f"{BASELR.stem}__idrid__s0"

    old, new = benchmark.to_dict(), baselr.to_dict()
    for config in (old, new):
        del config["run_name"]
        del config["model"]["params"]["layer_decay"]
        del config["train"]["encoder_lr_mult"]
    assert new == old


def test_baselr_runlist_mirrors_the_benchmark_retfound_runs():
    runlist = REPO / "runs" / "retfound_baselr.tsv"
    _assert_mirrors_benchmark(runlist, [BASELR], lambda stem: stem.removesuffix("_baselr"))
