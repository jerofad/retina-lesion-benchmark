"""Registry of the raw datasets the benchmark can index."""

from __future__ import annotations

from lesionbench.data.sources.base import DatasetNotFoundError, DatasetSource
from lesionbench.data.sources.ddr import DDR
from lesionbench.data.sources.diaretdb1 import DIARETDB1
from lesionbench.data.sources.eophtha import EOphtha
from lesionbench.data.sources.fgadr import FGADR
from lesionbench.data.sources.idrid import IDRiD
from lesionbench.data.sources.maples import MaplesDR

SOURCES: dict[str, type[DatasetSource]] = {
    source.name: source for source in (IDRiD, DDR, FGADR, DIARETDB1, EOphtha, MaplesDR)
}


def get_source(name: str, **kwargs) -> DatasetSource:
    """Instantiate the source registered as ``name`` (e.g. ``"idrid"``)."""
    try:
        source_cls = SOURCES[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown dataset {name!r}; available: {sorted(SOURCES)}") from None
    return source_cls(**kwargs)


__all__ = ["SOURCES", "DatasetNotFoundError", "DatasetSource", "get_source"]
