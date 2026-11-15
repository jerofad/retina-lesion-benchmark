"""Canonical lesion ontology shared by every dataset in the benchmark.

Each public dataset uses its own folder names and abbreviations for the same lesion
types (FGADR's ``Hemohedge_Masks``, DIARETDB1's ``redsmalldots``, ...). Dataset sources
map their native names onto :class:`Lesion`, so everything downstream of indexing
speaks one vocabulary.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum


class Lesion(str, Enum):
    """Diabetic-retinopathy lesion classes, keyed by their standard abbreviation."""

    MA = "MA"
    HE = "HE"
    EX = "EX"
    SE = "SE"
    IRMA = "IRMA"
    NV = "NV"

    @property
    def full_name(self) -> str:
        return _FULL_NAMES[self]


_FULL_NAMES = {
    Lesion.MA: "microaneurysms",
    Lesion.HE: "haemorrhages",
    Lesion.EX: "hard exudates",
    Lesion.SE: "soft exudates (cotton-wool spots)",
    Lesion.IRMA: "intraretinal microvascular abnormalities",
    Lesion.NV: "neovascularisation",
}

#: The four lesion types annotated by IDRiD, DDR, FGADR, DIARETDB1 and MAPLES-DR.
CORE_LESIONS: tuple[Lesion, ...] = (Lesion.MA, Lesion.HE, Lesion.EX, Lesion.SE)


def parse_lesions(names: Iterable[str | Lesion]) -> tuple[Lesion, ...]:
    """Convert abbreviations such as ``["EX", "MA"]`` to lesions in canonical order."""
    requested = {Lesion(name) for name in names}
    return tuple(lesion for lesion in Lesion if lesion in requested)
