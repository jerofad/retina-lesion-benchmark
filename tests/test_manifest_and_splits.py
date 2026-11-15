from __future__ import annotations

from pathlib import Path

import pytest

from fake_datasets import build_fgadr, build_idrid
from lesionbench.data import (
    Lesion,
    SampleRecord,
    Split,
    get_source,
    load_records,
    read_manifest,
    write_manifest,
)
from lesionbench.data.splits import assign_splits


def make_records(count: int) -> list[SampleRecord]:
    return [
        SampleRecord(f"toy/{i:03d}", "toy", Split.TRAIN, Path(f"{i}.png"), frozenset({Lesion.EX}))
        for i in range(count)
    ]


def test_manifest_round_trip(tmp_path):
    build_idrid(tmp_path)
    records = get_source("idrid").index(tmp_path)
    write_manifest(records, tmp_path / "manifests" / "idrid.csv")
    assert read_manifest(tmp_path / "manifests" / "idrid.csv") == records


def test_load_records_filters_splits(tmp_path):
    build_fgadr(tmp_path)
    write_manifest(get_source("fgadr").index(tmp_path), tmp_path / "fgadr.csv")
    test_records = load_records(tmp_path, ["fgadr"], splits=["test"])
    assert test_records and all(r.split is Split.TEST for r in test_records)


def test_assign_splits_is_deterministic_and_order_independent():
    records = make_records(50)
    fractions = {Split.VAL: 0.2, Split.TEST: 0.2}
    first = assign_splits(records, fractions, seed=1)
    shuffled = assign_splits(list(reversed(records)), fractions, seed=1)
    assert sorted(first, key=lambda r: r.sample_id) == sorted(shuffled, key=lambda r: r.sample_id)
    assert {r.split for r in first} == set(Split)
    assert len(first) == 50 and len({r.sample_id for r in first}) == 50


def test_assign_splits_changes_with_seed():
    records = make_records(50)
    a = {r.sample_id for r in assign_splits(records, {Split.VAL: 0.2}, seed=1) if r.split is Split.VAL}
    b = {r.sample_id for r in assign_splits(records, {Split.VAL: 0.2}, seed=2) if r.split is Split.VAL}
    assert a != b


def test_assign_splits_rejects_fractions_summing_to_one():
    with pytest.raises(ValueError):
        assign_splits(make_records(5), {Split.VAL: 0.5, Split.TEST: 0.5}, seed=0)


def test_record_rejects_mask_for_non_annotated_lesion():
    with pytest.raises(ValueError, match="non-annotated"):
        SampleRecord(
            "toy/1",
            "toy",
            Split.TEST,
            Path("1.png"),
            frozenset({Lesion.EX}),
            masks={Lesion.MA: Path("1_MA.png")},
        )
