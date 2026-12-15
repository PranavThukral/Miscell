"""Optional whole-table signals layered on top of the original cell features."""

from dataclasses import replace
from math import isfinite

from .features import EXTENDED_NAMES, FEATURE_NAMES
from .features import extract as base_extract

TABLE = "table"
PATTERNS = "patterns"
ROLES = "roles"


def modules(extended):
    if extended in (True, False):
        return ()
    from . import structure, tables

    if extended == TABLE:
        return tables, structure
    if extended == PATTERNS:
        from . import formula_patterns, numeric_patterns

        return tables, structure, formula_patterns, numeric_patterns
    if extended == ROLES:
        from . import exceptions, relations

        return *modules(PATTERNS), exceptions, relations
    raise ValueError(f"Unknown feature schema: {extended}")


def names(extended):
    base = EXTENDED_NAMES if extended else FEATURE_NAMES
    result = base + tuple(name for module in modules(extended) for name in module.NAMES)
    if len(result) != len(set(result)):
        raise ValueError("Duplicate feature names")
    return result


def extract(book, *, extended=False, keys=None):
    rows = base_extract(book, extended=bool(extended), keys=keys)
    if not rows:
        return rows

    for module in modules(extended):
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
