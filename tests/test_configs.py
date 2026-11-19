"""Ablation configs and run lists stay in step with the benchmark protocol."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from lesionbench.config import load_config

REPO = Path(__file__).resolve().parents[1]
FROZEN = sorted((REPO / "configs" / "frozen_encoder").glob("*_frozen.yaml"))


def _read_runlist(path: Path) -> list[dict]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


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
    runs = _read_runlist(REPO / "runs" / "frozen_encoder.tsv")
    benchmark = {row["run_name"]: row for row in _read_runlist(REPO / "runs" / "benchmark.tsv")}

    names = [row["run_name"] for row in runs]
    assert len(names) == len(set(names)) == 27
    for row in runs:
        stem = Path(row["config"]).stem
        assert row["run_name"] == f"{stem}__{row['dataset']}__s{row['seed']}"  # what train.sbatch names it
        assert (REPO / row["config"]).is_file()
        original = benchmark[f"{stem.removesuffix('_frozen')}__{row['dataset']}__s{row['seed']}"]
        assert row["time"] == original["time"]
    assert {(Path(r["config"]).stem, r["dataset"], r["seed"]) for r in runs} == {
        (p.stem, dataset, seed) for p in FROZEN for dataset in ("idrid", "ddr", "fgadr") for seed in "012"
    }
