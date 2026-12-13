"""Optional whole-table signals layered on top of the original cell features."""

from dataclasses import replace
from math import isfinite

from .features import EXTENDED_NAMES, FEATURE_NAMES
from .features import extract as base_extract

TABLE = "table"


def names(extended):
    if extended == TABLE:
        from . import structure, tables

        return EXTENDED_NAMES + tuple(tables.NAMES) + tuple(structure.NAMES)
    return EXTENDED_NAMES if extended else FEATURE_NAMES


def extract(book, *, extended=False, keys=None):
    rows = base_extract(book, extended=bool(extended), keys=keys)
    if extended != TABLE or not rows:
        return rows
    from . import structure, tables

    for module in (tables, structure):
        signals = module.signals(book, rows.keys())
        default = ((0.0,) * len(module.NAMES), ())
        for key, row in rows.items():
            extra, reasons = signals.get(key, default)
            if len(extra) != len(module.NAMES) or any(not isfinite(v) or abs(v) > 1 for v in extra):
                raise ValueError("Invalid table features")
            rows[key] = replace(
                row,
                values=row.values + tuple(extra),
                reasons=tuple(dict.fromkeys((*row.reasons, *reasons)))
                if row.supported
                else row.reasons,
            )
    return rows
