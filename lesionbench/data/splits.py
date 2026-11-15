"""Deterministic train/val/test assignment for datasets without official splits."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass

from lesionbench.data.records import SampleRecord, Split


@dataclass(frozen=True)
class SplitPolicy:
    """How to create the splits a dataset does not provide officially.

    ``val_fraction`` is used to carve a validation set out of an official training set;
    ``test_fraction`` is used only for datasets with no official split at all.
    """

    val_fraction: float = 0.2
    test_fraction: float = 0.2
    seed: int = 2027


def assign_splits(
    records: Iterable[SampleRecord],
    fractions: Mapping[Split, float],
    seed: int,
    default: Split = Split.TRAIN,
    strata: Callable[[SampleRecord], Hashable] | None = None,
) -> list[SampleRecord]:
    """Randomly assign ``fractions`` of the records to the given splits, the rest to ``default``.

    The result depends only on the sample ids, the fractions and the seed, never on the
    order the records were found on disk. With ``strata``, fractions are applied within
    each stratum (e.g. DR grade) so every split keeps the same composition.
    """
    if sum(fractions.values()) >= 1:
        raise ValueError(f"Split fractions must sum to less than 1, got {dict(fractions)}")

    groups: dict[Hashable, list[SampleRecord]] = defaultdict(list)
    for record in sorted(records, key=lambda r: r.sample_id):
        groups[strata(record) if strata else None].append(record)

    rng = random.Random(seed)
    assigned: list[SampleRecord] = []
    for key in sorted(groups, key=str):
        members = groups[key]
        rng.shuffle(members)
        start = 0
        for split, fraction in fractions.items():
            count = round(len(members) * fraction)
            assigned += [m.with_split(split) for m in members[start : start + count]]
            start += count
        assigned += [m.with_split(default) for m in members[start:]]
    return assigned


def carve_validation(records: Iterable[SampleRecord], policy: SplitPolicy) -> list[SampleRecord]:
    """Move ``policy.val_fraction`` of the training records to the validation split."""
    records = list(records)
    train = [r for r in records if r.split is Split.TRAIN]
    others = [r for r in records if r.split is not Split.TRAIN]
    return others + assign_splits(train, {Split.VAL: policy.val_fraction}, policy.seed)
