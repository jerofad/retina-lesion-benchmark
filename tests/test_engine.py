"""End-to-end: train a tiny model for one epoch on the fake IDRiD layout, then evaluate it."""

from __future__ import annotations

import csv

import pytest
import torch

from fake_datasets import build_idrid
from lesionbench.config import config_from_dict, load_config
from lesionbench.data import get_source, write_manifest
from lesionbench.engine import evaluate_checkpoint, train
from lesionbench.models import ModelConfig, build_model


@pytest.fixture
def fake_run(tmp_path):
    raw = tmp_path / "raw"
    build_idrid(raw)
    write_manifest(get_source("idrid").index(raw), tmp_path / "manifests" / "idrid.csv")
    return config_from_dict(
        {
            "run_name": "tiny",
            "output_dir": str(tmp_path / "outputs"),
            "data": {
                "root": str(raw),
                "manifests": str(tmp_path / "manifests"),
                "train": ["idrid"],
                "val": ["idrid"],
                "image_size": 64,
                "max_train_samples": 3,
                "num_workers": 0,
            },
            "model": {"arch": "unet", "encoder": "resnet18", "encoder_weights": None},
            "train": {"epochs": 2, "batch_size": 2, "device": "cpu", "encoder_lr_mult": 0.5},
            "evaluate": [{"dataset": "idrid", "splits": ["test"]}],
        }
    )


def test_train_and_evaluate_end_to_end(fake_run):
    run_dir = train(fake_run)
    for name in ("config.yaml", "train.log", "history.csv", "best.pt", "last.pt", "thresholds.json"):
        assert (run_dir / name).is_file(), name
    with (run_dir / "history.csv").open() as f:
        history = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in history] == [1, 2]

    eval_dir = run_dir / "eval" / "idrid_test"
    with (eval_dir / "per_image.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * 4  # 3 fake test images x 4 lesions
    assert {r["eval_split"] for r in rows} == {"test"}
    assert (eval_dir / "summary.csv").is_file() and (eval_dir / "histograms.npz").is_file()

    # Re-evaluating a checkpoint into another folder works without the training process.
    out = evaluate_checkpoint(run_dir / "best.pt", "idrid", ["train"], out_dir=run_dir / "other", device="cpu")
    assert (out[0] / "summary.csv").is_file()


def test_config_overrides(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text("data:\n  train: [ddr]\nmodel:\n  arch: fpn\n")
    config = load_config(path, ["train.epochs=3", "model.encoder_weights=null"])
    assert config.run_name == "exp" and config.train.epochs == 3
    assert config.model.encoder_weights is None and config.model.arch == "fpn"
    path.write_text("train:\n  epohcs: 3\n")
    with pytest.raises(ValueError, match="epohcs"):
        load_config(path)


def test_local_encoder_weights_are_loaded(tmp_path):
    source = build_model(ModelConfig("unet", "resnet18", None), num_classes=2)
    torch.save(source.encoder.state_dict(), tmp_path / "enc.pth")
    model = build_model(ModelConfig("unet", "resnet18", str(tmp_path / "enc.pth")), num_classes=2)
    key = "conv1.weight"
    assert torch.equal(model.encoder.state_dict()[key], source.encoder.state_dict()[key])
