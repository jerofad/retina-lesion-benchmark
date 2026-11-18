"""End-to-end: train a tiny model for one epoch on the fake IDRiD layout, then evaluate it."""

from __future__ import annotations

import csv
import json

import pytest
import torch

from fake_datasets import build_idrid
from lesionbench.config import config_from_dict, load_config
from lesionbench.data import get_source, write_manifest
from lesionbench.engine import evaluate_checkpoint, load_checkpoint, select_validation_thresholds, train
from lesionbench.metrics import METRIC_VERSION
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
    assert all(f"val_maxprob_{lesion}" in history[0] for lesion in ("MA", "HE", "EX", "SE"))

    best = torch.load(run_dir / "best.pt", weights_only=False)
    assert best["metric_version"] == METRIC_VERSION
    saved = json.loads((run_dir / "thresholds.json").read_text())
    assert saved["metric_version"] == METRIC_VERSION and saved["epoch"] == best["epoch"]
    assert {k: v["logit"] for k, v in saved["thresholds"].items()} == best["thresholds"]
    assert json.loads((run_dir / "DONE").read_text())["metric_version"] == METRIC_VERSION

    eval_dir = run_dir / "eval" / "idrid_test"
    with (eval_dir / "per_image.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * 4  # 3 fake test images x 4 lesions
    assert {r["eval_split"] for r in rows} == {"test"}
    assert {r["metric_version"] for r in rows} == {str(METRIC_VERSION)}
    assert {r["threshold_source"] for r in rows} == {"checkpoint"}
    assert (eval_dir / "summary.csv").is_file() and (eval_dir / "histograms.npz").is_file()
    with (eval_dir / "summary.csv").open() as f:
        summary = {r["lesion"]: r for r in csv.DictReader(f)}
    for lesion, threshold in best["thresholds"].items():
        assert float(summary[lesion]["threshold_logit"]) == pytest.approx(threshold)

    # Re-evaluating a checkpoint into another folder works without the training process.
    out = evaluate_checkpoint(run_dir / "best.pt", "idrid", ["train"], out_dir=run_dir / "other", device="cpu")
    assert (out[0] / "summary.csv").is_file()


def test_old_checkpoint_thresholds_are_reselected_on_validation(fake_run, tmp_path):
    run_dir = train(fake_run)
    old = torch.load(run_dir / "best.pt", weights_only=False)
    del old["metric_version"]  # as written before metric version 2
    old["thresholds"] = {lesion: 0.5 for lesion in old["thresholds"]}  # probabilities on the old grid
    torch.save(old, tmp_path / "old.pt")

    model, config, _ = load_checkpoint(run_dir / "best.pt", torch.device("cpu"))
    expected = select_validation_thresholds(model, config, torch.device("cpu"))
    out = evaluate_checkpoint(tmp_path / "old.pt", "idrid", ["test"], out_dir=tmp_path / "eval", device="cpu")
    with (out[0] / "summary.csv").open() as f:
        summary = {r["lesion"]: r for r in csv.DictReader(f)}
    for lesion, threshold in expected.items():
        row = summary[lesion.value]
        assert row["threshold_source"] == "reselected_on_val" and row["checkpoint_metric_version"] == "1"
        assert float(row["threshold_logit"]) == pytest.approx(threshold)

    # Thresholds passed in are used as they are and labelled with their source.
    given = {lesion: -1.0 for lesion in expected}
    out = evaluate_checkpoint(
        tmp_path / "old.pt", "idrid", ["test"], out_dir=tmp_path / "eval2", device="cpu",
        thresholds=given, threshold_source="reselected_on_val",
    )  # fmt: skip
    with (out[0] / "summary.csv").open() as f:
        assert {float(r["threshold_logit"]) for r in csv.DictReader(f)} == {-1.0}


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


# ---------------------------------------------------------------------------------------------
# Resume, finished-run protection, provenance and result metadata
# ---------------------------------------------------------------------------------------------


def _config(fake_run, out, **train):
    raw = fake_run.to_dict()
    raw["output_dir"] = str(out)
    raw["evaluate"] = []
    raw["data"]["max_train_samples"] = 4
    raw["train"].update({"epochs": 2, "resume_save_minutes": 0, **train})
    return config_from_dict(raw)


def _history(run_dir):
    with (run_dir / "history.csv").open() as f:
        timing = ("seconds", "peak_mem_gb")  # wall-clock dependent
        return [{k: v for k, v in r.items() if k not in timing} for r in csv.DictReader(f)]


def test_resumed_run_matches_uninterrupted_run(fake_run, tmp_path, monkeypatch):
    import lesionbench.engine as engine

    straight = train(_config(fake_run, tmp_path / "a"))

    # Second run: crash during epoch 2 validation, after last.pt was written for epoch 1.
    real_inference, calls = engine.run_inference, []

    def crash_on_second_call(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated node failure")
        return real_inference(*args, **kwargs)

    monkeypatch.setattr(engine, "run_inference", crash_on_second_call)
    config = _config(fake_run, tmp_path / "b")
    with pytest.raises(RuntimeError, match="simulated"):
        train(config)
    state = torch.load(config.run_dir / "last.pt", weights_only=False)
    assert state["epoch"] == 1 and "optimizer" in state and not (config.run_dir / "DONE").exists()

    monkeypatch.setattr(engine, "run_inference", real_inference)
    resumed = train(config)
    assert _history(resumed) == _history(straight)
    a = torch.load(straight / "last.pt", weights_only=False)
    b = torch.load(resumed / "last.pt", weights_only=False)
    assert "optimizer" not in a and "optimizer" not in b  # final last.pt is slimmed down
    for key, value in a["model"].items():
        assert torch.allclose(value.float(), b["model"][key].float(), atol=1e-6), key
    sessions = json.loads((resumed / "env.json").read_text())["sessions"]
    assert [s["start_epoch"] for s in sessions] == [1, 2] and "finished" in sessions[-1]
    assert "git" in sessions[0] and sessions[0]["torch"] == torch.__version__


def test_resume_refuses_a_changed_config(fake_run, tmp_path, monkeypatch):
    import lesionbench.engine as engine

    config = _config(fake_run, tmp_path)
    monkeypatch.setattr(engine, "evaluate_checkpoint", lambda *a, **k: [])
    # Leave a resumable last.pt behind by failing in the final bookkeeping.
    monkeypatch.setattr(engine, "_update_env_file", _fail_on_finish(engine._update_env_file))
    with pytest.raises(RuntimeError):
        train(config)
    changed = _config(fake_run, tmp_path, lr=1e-2)
    with pytest.raises(ValueError, match="train.lr"):
        train(changed)
    # Paths and loader settings may change between sessions.
    raw = config.to_dict()
    raw["data"]["num_workers"] = 0
    raw["train"]["log_every"] = 3
    monkeypatch.undo()
    assert (train(config_from_dict(raw)) / "DONE").is_file()


def test_resume_refuses_a_last_pt_of_an_older_metric(fake_run, tmp_path, monkeypatch):
    import lesionbench.engine as engine

    config = _config(fake_run, tmp_path)
    monkeypatch.setattr(engine, "evaluate_checkpoint", lambda *a, **k: [])
    monkeypatch.setattr(engine, "_update_env_file", _fail_on_finish(engine._update_env_file))
    with pytest.raises(RuntimeError):
        train(config)
    state = torch.load(config.run_dir / "last.pt", weights_only=False)
    del state["metric_version"]  # as written before metric version 2
    torch.save(state, config.run_dir / "last.pt")
    monkeypatch.undo()
    with pytest.raises(ValueError, match="metric version 1"):
        train(config)


def _fail_on_finish(update):
    def wrapped(run_dir, session=None, **finished):
        if finished:
            raise RuntimeError("fail before DONE")
        return update(run_dir, session, **finished)

    return wrapped


def test_finished_run_is_skipped_unless_overwritten(fake_run, tmp_path):
    config = _config(fake_run, tmp_path, epochs=1)
    run_dir = train(config)
    best_mtime = (run_dir / "best.pt").stat().st_mtime_ns
    train(config)  # DONE exists: nothing is retrained
    assert (run_dir / "best.pt").stat().st_mtime_ns == best_mtime
    train(config, overwrite=True)
    assert (run_dir / "best.pt").stat().st_mtime_ns != best_mtime
    assert len(_history(run_dir)) == 1


def test_result_rows_identify_the_run(fake_run):
    run_dir = train(fake_run)
    done = json.loads((run_dir / "DONE").read_text())
    assert done["evaluated"] == ["idrid/test"] and done["epochs"] == 2
    with (run_dir / "eval" / "idrid_test" / "summary.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["encoder_weights"] == "none" and row["image_size"] == "64"
    assert json.loads(row["model_params"]) == {} and json.loads(row["loss"]) == {"name": "bce_dice"}
    assert row["train_datasets"] == "idrid" and row["seed"] == "0"
    assert 1 <= int(row["checkpoint_epoch"]) <= 2


# ---------------------------------------------------------------------------------------------
# Augmentation randomness
# ---------------------------------------------------------------------------------------------


def _augmented_batches(dataset, num_workers, seed, epoch):
    from lesionbench.engine import _loader, _start_epoch_randomness

    loader = _loader(dataset, batch_size=1, shuffle=False, num_workers=num_workers, seed=seed)
    _start_epoch_randomness(loader, seed, epoch)
    return [batch["image"][0] for batch in loader]


@pytest.mark.parametrize("num_workers", [0, 2])
def test_augmentation_is_seeded_per_epoch_and_worker(tmp_path, num_workers):
    import albumentations as A

    from lesionbench.data import FundusPreprocessor, LesionSegmentationDataset

    raw = tmp_path / "raw"
    build_idrid(raw)
    record = get_source("idrid").index(raw)[0]
    dataset = LesionSegmentationDataset(
        [record] * 4,  # the same image four times: any difference comes from augmentation alone
        raw,
        preprocessor=FundusPreprocessor(size=64),
        augmentation=A.Compose([A.Affine(rotate=(-180, 180), p=1.0)]),
    )
    first = _augmented_batches(dataset, num_workers, seed=0, epoch=1)
    again = _augmented_batches(dataset, num_workers, seed=0, epoch=1)
    assert all(torch.equal(x, y) for x, y in zip(first, again, strict=True))  # reproducible
    # Items differ from each other (with 2 workers, items 0 and 1 come from different workers).
    assert not torch.equal(first[0], first[1])
    other_epoch = _augmented_batches(dataset, num_workers, seed=0, epoch=2)
    other_seed = _augmented_batches(dataset, num_workers, seed=1, epoch=1)
    assert not torch.equal(first[0], other_epoch[0]) and not torch.equal(first[0], other_seed[0])
