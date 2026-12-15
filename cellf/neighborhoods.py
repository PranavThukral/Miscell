"""Neighbourhood pooling: each cell's features next to the average of the cells around it.

``pack`` turns every FeatureRow's values into three equal blocks:

- own: the cell's original features.
- peers: the mean features of nearby rows on the same sheet line. A cell whose copies
  run along a row (FeatureRow.axis == "row") looks along its row, a column cell down
  its column, and a cell without a dominant axis along both. When the chosen line has
  no usable peer the other line is used.
- refs: the mean features of its direct reference neighbours, the cells its formula
  reads (precedents) and the formulas that read it (dependents), across sheets.

An empty group repeats the own block, so its contrast with the cell is zero. Only rows
present in ``rows`` and marked supported serve as neighbours; a cell is never its own
neighbour. Unsupported rows are still packed. Formulas are parsed, never evaluated,
and no label or workbook identity enters the result.

Every neighbourhood is computed from the full ``rows`` mapping, so packing a subset of
keys equals filtering the full result. Work per cell is bounded:

- peers: at most PEERS on each side, no further than SPAN cells along the line.
- refs: a range yields its first SCAN occupied supported cells (scanning at most SCAN
  lines along its shorter side), thinned evenly to REFS. Ranges that reach SCAN are
  treated as diffuse aggregates and give their members no dependent edge.
- each cell keeps at most REFS precedents and REFS dependents, thinned evenly.

These limits are deliberate biases: nearby cells on the copy axis dominate the peer
block, huge ranges are described by their top-left occupied cells, and a cell read by
many formulas is described by an even sample of them.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace

import numpy as np

from .formulas import address, parse, split_address

PEERS = 4  # peers kept on each side of a cell along a line
SPAN = 16  # furthest peer along a line, in cells
REFS = 16  # precedents and dependents kept per cell
SCAN = 256  # occupied cells read from one range, and lines scanned for them

BLOCKS = ("own", "peer", "ref")


def names(base: tuple[str, ...]) -> tuple[str, ...]:
    """Feature names of the packed vector for a base schema."""
    return tuple(base) + tuple(f"peer_{n}" for n in base) + tuple(f"graph_{n}" for n in base)


def _thin(items: list, limit: int) -> list:
    """An evenly spaced, order-preserving sample of at most ``limit`` items."""
    if len(items) <= limit:
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


class _Index:
    """Positions of supported rows: per sheet line, sorted, for nearest and range lookups."""

    def __init__(self, cells: list[tuple[str, int, int]]):
        rows: dict[tuple[str, int], list[int]] = defaultdict(list)
        cols: dict[tuple[str, int], list[int]] = defaultdict(list)
        for sheet, r, c in cells:
            rows[sheet, r].append(c)
            cols[sheet, c].append(r)
        self.rows = {k: sorted(v) for k, v in rows.items()}  # (sheet, row) -> columns
        self.cols = {k: sorted(v) for k, v in cols.items()}  # (sheet, col) -> rows
        row_ids: dict[str, list[int]] = defaultdict(list)
        col_ids: dict[str, list[int]] = defaultdict(list)
        for sheet, r in self.rows:
            row_ids[sheet].append(r)
        for sheet, c in self.cols:
            col_ids[sheet].append(c)
        self.row_ids = {k: sorted(v) for k, v in row_ids.items()}
        self.col_ids = {k: sorted(v) for k, v in col_ids.items()}
        self._ranges: dict[tuple, tuple[list, bool]] = {}

    def line(self, sheet: str, r: int, c: int, vertical: bool) -> list[tuple[str, int, int]]:
        fixed, pos = (c, r) if vertical else (r, c)
        found = (self.cols if vertical else self.rows).get((sheet, fixed), [])
        at = bisect_left(found, pos)
        before = [p for p in found[max(0, at - PEERS) : at] if pos - p <= SPAN]
        stop = at + 1 if at < len(found) and found[at] == pos else at
        after = [p for p in found[stop : stop + PEERS] if p - pos <= SPAN]
        if vertical:
            return [(sheet, p, c) for p in before + after]
        return [(sheet, r, p) for p in before + after]

    def members(self, sheet: str, r1: int, c1: int, r2: int, c2: int) -> tuple[list, bool]:
        """First SCAN occupied supported cells in the box, and whether the scan hit a limit."""
        key = (sheet, r1, c1, r2, c2)
        hit = self._ranges.get(key)
        if hit is not None:
            return hit
        by_col = c2 - c1 <= r2 - r1  # walk the shorter side's occupied lines
        ids = self.col_ids if by_col else self.row_ids
        lines = ids.get(sheet, [])
        lo, hi = (c1, c2) if by_col else (r1, r2)
        a, b = (r1, r2) if by_col else (c1, c2)
        start = bisect_left(lines, lo)
        stop = bisect_right(lines, hi)
        out: list[tuple[str, int, int]] = []
        capped = stop - start > SCAN
        for fixed in lines[start : min(stop, start + SCAN)]:
            found = (self.cols if by_col else self.rows)[sheet, fixed]
            i, j = bisect_left(found, a), bisect_right(found, b)
            room = SCAN - len(out)
            if j - i > room:
                j, capped = i + room, True
            out.extend((sheet, p, fixed) if by_col else (sheet, fixed, p) for p in found[i:j])
            if len(out) >= SCAN:
                capped = True
                break
        out.sort(key=lambda node: (node[1], node[2]))
        hit = self._ranges[key] = (out, capped)
        return hit


def _references(book, nodes: dict, supported: set, index: _Index) -> tuple[dict, dict]:
    """Capped direct precedents and dependents between supported rows."""
    sheets: dict[str, str] = {}
    for sheet, _ in book:
        sheets.setdefault(sheet.casefold(), sheet)
    precedents: dict[tuple, list] = {}
    dependents: dict[tuple, list] = defaultdict(list)
    for node, key in nodes.items():
        value = book.get(key)
        if not (isinstance(value, str) and value.startswith("=")):
            continue
        sheet, r, c = node
        found: dict[tuple, None] = {}
        for ref in parse(value, r, c).refs:
            target = sheet if ref.sheet is None else sheets.get(ref.sheet.casefold())
            if target is None or not ref.in_bounds():
                continue
            cells, diffuse = index.members(target, ref.r1, ref.c1, ref.r2, ref.c2)
            sample = _thin(cells, REFS)
            for q in sample:
                found.setdefault(q)
            if not diffuse and node in supported:
                for q in cells:
                    if q != node and len(dependents[q]) < SCAN:
                        dependents[q].append(node)
        found.pop(node, None)
        precedents[node] = _thin(list(found), REFS)
    for q, hosts in dependents.items():
        dependents[q] = _thin(list(dict.fromkeys(hosts)), REFS)
    return precedents, dependents


def pack(book, rows, *, keys=None):
    """Packed FeatureRows for ``keys`` (default all rows), in ``rows`` order.

    ``rows`` must be the full augmented.extract mapping for ``book``; keys absent from
    it are skipped.
    """
    if not rows:
        return {}
    widths = {len(row.values) for row in rows.values()}
    if len(widths) != 1:
        raise ValueError("Feature rows differ in width")
    nodes: dict[tuple, tuple] = {}
    for key in rows:
        sheet, addr = key
        nodes[(sheet, *split_address(addr.upper()))] = key
    supported = {node for node, key in nodes.items() if rows[key].supported}
    index = _Index(sorted(supported))
    precedents, dependents = _references(book, nodes, supported, index)

    wanted = None
    if keys is not None:
        wanted = set()
        for sheet, addr in keys:
            try:
                wanted.add((sheet, address(*split_address(str(addr).upper()))))
            except ValueError:
                continue

    vectors = {node: np.asarray(rows[key].values, dtype=float) for node, key in nodes.items()}

    def mean(own: np.ndarray, group) -> np.ndarray:
        return np.mean([vectors[q] for q in group], axis=0) if group else own

    out = {}
    for node, key in nodes.items():
        sheet, r, c = node
        if wanted is not None and (sheet, address(r, c)) not in wanted:
            continue
        row = rows[key]
        own = vectors[node]
        if row.axis in ("row", "column"):
            vertical = row.axis == "column"
            peers = index.line(sheet, r, c, vertical) or index.line(sheet, r, c, not vertical)
        else:
            peers = index.line(sheet, r, c, False) + index.line(sheet, r, c, True)
        near = dict.fromkeys(precedents.get(node, []))
        near.update(dict.fromkeys(dependents.get(node, [])))
        near.pop(node, None)
        packed = np.concatenate([own, mean(own, [q for q in peers if q != node]), mean(own, list(near))])
        out[key] = replace(row, values=tuple(float(v) for v in packed))
    return out
