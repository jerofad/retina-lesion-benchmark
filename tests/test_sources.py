from __future__ import annotations

from collections import Counter

import pytest

from fake_datasets import BUILDERS
from lesionbench.data import SOURCES, Lesion, Split, get_source
from lesionbench.data.sources import DatasetNotFoundError


def split_counts(records):
    return Counter(record.split for record in records)


@pytest.fixture
def data_root(tmp_path):
    for build in BUILDERS.values():
        build(tmp_path)
    return tmp_path


def test_every_source_has_a_fake_layout():
    assert set(SOURCES) == set(BUILDERS)


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_index_returns_relative_paths_that_exist(name, data_root):
    records = get_source(name).index(data_root)
    assert records
    for record in records:
        assert not record.image.is_absolute()
        assert (data_root / record.image).is_file()
        assert all((data_root / mask).is_file() for mask in record.masks.values())
        assert record.sample_id.startswith(f"{name}/")
        assert record.dataset == name


def test_idrid_carves_validation_and_keeps_missing_lesions_as_absent(data_root):
    records = get_source("idrid").index(data_root)
    assert split_counts(records) == {Split.TRAIN: 8, Split.VAL: 2, Split.TEST: 3}
    by_id = {r.sample_id: r for r in records}
    assert Lesion.SE in by_id["idrid/IDRiD_01"].masks
    assert Lesion.SE in by_id["idrid/IDRiD_02"].annotated
    assert Lesion.SE not in by_id["idrid/IDRiD_02"].masks


def test_ddr_uses_official_splits(data_root):
    records = get_source("ddr").index(data_root)
    assert split_counts(records) == {Split.TRAIN: 3, Split.VAL: 2, Split.TEST: 2}
    assert all(set(r.masks) == {Lesion.MA, Lesion.HE, Lesion.EX, Lesion.SE} for r in records)


def test_fgadr_reads_grades_and_draws_stratified_split(data_root):
    records = get_source("fgadr").index(data_root)
    assert split_counts(records) == {Split.TRAIN: 12, Split.VAL: 4, Split.TEST: 4}
    assert {r.grade for r in records} == {0, 1, 2, 3}
    for split in (Split.VAL, Split.TEST):  # one image per grade in each held-out split
        assert sorted(r.grade for r in records if r.split is split) == [0, 1, 2, 3]
    assert all(len(r.masks) == 6 for r in records)
    assert {r.mask_threshold for r in records} == {128}  # anti-aliased masks


def test_diaretdb1_uses_split_lists_and_consensus_threshold(data_root):
    records = get_source("diaretdb1").index(data_root)
    assert split_counts(records) == {Split.TRAIN: 2, Split.TEST: 2}
    assert {r.mask_threshold for r in records} == {192}  # ceil(0.75 * 255)
    lenient = get_source("diaretdb1", consensus=0.5).index(data_root)
    assert {r.mask_threshold for r in lenient} == {128}


def test_eophtha_annotates_only_the_subset_lesion(data_root):
    records = {r.sample_id: r for r in get_source("eophtha").index(data_root)}
    assert len(records) == 5
    assert records["eophtha/EX/C001"].annotated == {Lesion.EX}
    assert Lesion.EX in records["eophtha/EX/C001"].masks
    assert records["eophtha/MA/C004"].annotated == {Lesion.MA}
    assert not records["eophtha/MA/C004"].masks  # healthy: MA annotated as absent
    assert all(r.split is Split.TEST for r in records.values())


def test_maples_maps_cotton_wool_spots_to_soft_exudates(data_root):
    records = get_source("maples").index(data_root)
    assert split_counts(records) == {Split.TRAIN: 2, Split.TEST: 1}
    assert all(Lesion.SE in r.masks and Lesion.NV not in r.masks for r in records)


def test_missing_dataset_folder_raises(tmp_path):
    with pytest.raises(DatasetNotFoundError, match="not found"):
        get_source("idrid").index(tmp_path)


def test_unknown_dataset_name_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        get_source("drive")
