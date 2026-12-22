"""Compare formula ranges and references against table boundaries and neighboring links."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable

from miscell.formulas import address, parse, split_address

Book = dict[tuple[str, str], "str | int | float | bool"]
Key = tuple[str, str]

NAMES: tuple[str, ...] = (
    "range_vertical_fit",
    "range_horizontal_fit",
    "range_empty_edges",
    "range_label_edges",
    "range_excluded_far",
    "range_excluded_near",
    "range_other_totals_fit",
    "range_peer_span",
    "operand_off_line",
    "linked_label_mismatch",
)
_SLOT = {name: i for i, name in enumerate(NAMES)}

AGGREGATES = frozenset(
    {"SUM", "SUBTOTAL", "AVERAGE", "COUNT", "COUNTA", "MIN", "MAX", "PRODUCT", "AGGREGATE"}
)
LABEL_SPAN = 8
SPAN_GAP = 2
MAX_SPAN = 4096
MAX_PEERS = 32
MAX_OUTSIDE = 64


def _kind(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "o"
    if isinstance(v, (int, float)):
        return "n"
    if isinstance(v, str):
        if v.startswith("="):
            return "f"
        return "t" if v.strip() else ""
    return "o"


def _norm(text):
    t = re.sub(r"[\W_]+", " ", str(text).casefold()).strip()
    return t if any(ch.isalpha() for ch in t) else ""


def _squash(n, scale=1.0):
    return n / (abs(n) + scale)


class _Index:
    def __init__(self, book):
        self.cells = defaultdict(dict)
        self.fold = {}
        for (sheet, addr), v in book.items():
            if _kind(v):
                self.fold.setdefault(sheet.casefold(), sheet)
                self.cells[sheet][split_address(addr.upper())] = v
        self._parsed = {}
        self._lines = {}

    def value(self, s, r, c):
        return self.cells[s].get((r, c)) if s in self.cells else None

    def kind(self, s, r, c):
        return _kind(self.value(s, r, c))

    def parsed(self, s, r, c):
        key = (s, r, c)
        if key not in self._parsed:
            v = self.value(s, r, c)
            self._parsed[key] = parse(v, r, c) if _kind(v) == "f" else None
        return self._parsed[key]

    def resolve(self, host, ref):
        return host if ref.sheet is None else self.fold.get(ref.sheet.casefold())

    def is_subtotal(self, s, r, c):
        p = self.parsed(s, r, c)
        return bool(p and AGGREGATES.intersection(p.functions) and any(x.area >= 2 for x in p.refs))

    def line(self, s, r, c):
        """(vertical, lo, hi, before) of an aggregate over one range along its own line."""
        key = (s, r, c)
        if key in self._lines:
            return self._lines[key]
        hit = None
        p = self.parsed(s, r, c)
        if (
            p is not None
            and p.supported
            and AGGREGATES.intersection(p.functions)
            and len(p.refs) == 1
        ):
            ref = p.refs[0]
            if ref.area >= 2 and self.resolve(s, ref) == s:
                if ref.c1 == ref.c2 == c and not ref.r1 <= r <= ref.r2:
                    hit = (True, ref.r1, ref.r2, ref.r2 < r)
                elif ref.r1 == ref.r2 == r and not ref.c1 <= c <= ref.c2:
                    hit = (False, ref.c1, ref.c2, ref.c2 < c)
        self._lines[key] = hit
        return hit


class _Table:
    """The block a total adds: cross positions [a, b] and what each line holds."""

    def __init__(self, ix, s, r, c, line):
        self.ix, self.s = ix, s
        vertical, lo, hi, before = line
        self.vertical = vertical
        me, cross = (r, c) if vertical else (c, r)
        self.me = me

        def sibling(j):
            other = ix.line(s, *((me, j) if vertical else (j, me)))
            return (
                other is not None
                and other[0] == vertical
                and other[3] == before
                and other[1] <= hi
                and lo <= other[2]
            )

        a = b = cross
        for step in (-1, 1):
            j, miss = cross, 0
            while miss <= SPAN_GAP and abs(j - cross) < MAX_PEERS:
                j += step
                if j < 1:
                    break
                if sibling(j):
                    miss = 0
                    a, b = min(a, j), max(b, j)
                else:
                    miss += 1
        self.a, self.b = a, b
        self._memo = {}

    def at(self, i, j):
        return (i, j) if self.vertical else (j, i)

    def cls(self, i):
        """data, sub (subtotal), text (heading inside the table), label, or empty."""
        hit = self._memo.get(i)
        if hit is not None:
            return hit
        ix, s = self.ix, self.s
        out = "empty"
        sub = text = False
        for j in range(self.a, self.b + 1):
            k = ix.kind(s, *self.at(i, j))
            if k == "n" or (k == "f" and not ix.is_subtotal(s, *self.at(i, j))):
                out = "data"
                break
            sub |= k == "f"
            text |= k == "t"
        else:
            if sub:
                out = "sub"
            elif text:
                out = "text"
            elif self.key(i) is not None:
                out = "label"
        self._memo[i] = out
        return out

    def key(self, i):
        """Position of the nearest content before the table on this line (its row label)."""
        for j in range(self.a - 1, max(0, self.a - LABEL_SPAN - 1), -1):
            if self.ix.kind(self.s, *self.at(i, j)):
                return j
        return None

    def style(self, i):
        """(position, indented) of the row label; None for a heading-like label ending in ':'."""
        j = self.key(i)
        if j is None:
            return None
        v = self.ix.value(self.s, *self.at(i, j))
        if isinstance(v, str) and v.rstrip().endswith(":"):
            return "heading"
        return j, isinstance(v, str) and v[:1].isspace()


def _fit(ix, s, r, c, line):
    """(over_empty, over_label, under_far, under_near, outside_style) for an aggregate's range."""
    vertical, lo, hi, before = line
    t = _Table(ix, s, r, c, line)
    me = t.me
    inside = [t.cls(i) for i in range(lo, hi + 1)]
    data = [i for i, k in enumerate(inside) if k in ("data", "sub")]
    if not data:
        return None
    edge_rows = [lo + i for i in range(data[0])] + [
        lo + i for i in range(data[-1] + 1, len(inside))
    ]
    edges = [t.cls(i) for i in edge_rows]
    over_empty = sum(k in ("empty", "text") for k in edges)
    over_label = sum(k == "label" for k in edges)
    far, step = (lo, -1) if before else (hi, 1)
    under_far, i = 0, far + step
    while i >= 1 and under_far < MAX_OUTSIDE and t.cls(i) == "data":
        under_far += 1
        i += step
    gap = range(hi + 1, me) if before else range(me + 1, lo)
    under_near = sum(t.cls(i) == "data" for i in gap)
    styles = Counter(t.style(lo + i) for i in data if t.style(lo + i) != "heading")
    common = styles.most_common(1)[0][0] if styles else None
    over2 = over_empty + sum(
        k == "label" and (t.style(i) == "heading" or t.style(i) != common)
        for k, i in zip(edges, edge_rows)
    )
    return over_empty, over_label, under_far, under_near, over2


class _Out:
    def __init__(self, nodes):
        self.values = {n: [0.0] * len(NAMES) for n in nodes}
        self.notes = defaultdict(dict)

    def emit(self, node, name, value, note=""):
        row = self.values.get(node)
        if row is None or not math.isfinite(value):
            return
        value = max(-1.0, min(1.0, value))
        slot = _SLOT[name]
        if abs(value) > abs(row[slot]):
            row[slot] = value
            if note and value > 0:
                self.notes[node][name] = note
            else:
                self.notes[node].pop(name, None)


def _totals(ix, out, nodes):
    fits = {}
    counts = Counter()
    good = Counter()
    peers = defaultdict(Counter)
    # Work in a fixed order for selective extraction and full audits alike.
    budget = 1_000_000
    for s, cells in sorted(ix.cells.items()):
        for (r, c), v in sorted(cells.items()):
            if _kind(v) != "f":
                continue
            line = ix.line(s, r, c)
            if line is None:
                continue
            vertical, lo, hi, before = line
            me = r if vertical else c
            peers[s, vertical, me, before][lo, hi] += 1
            span = max(hi, me) - min(lo, me)
            if span > MAX_SPAN or span > budget:
                continue
            budget -= span
            f = _fit(ix, s, r, c, line)
            if f is None:
                continue
            fits[s, r, c] = f
            for key in ((s, vertical), (s, vertical, me)):
                counts[key] += 1
                good[key] += not sum(f[:4])
    # At most the two most common ranges are needed to exclude the current cell.
    common = {k: group.most_common(2) for k, group in peers.items()}
    sizes = {k: sum(group.values()) for k, group in peers.items()}
    for node in nodes:
        f = fits.get(node)
        if f is None:
            continue
        s, r, c = node
        vertical = ix.line(*node)[0]
        over_empty, over_label, under_far, under_near, outside_style = f
        misfit = over_empty + over_label + under_far + under_near
        # Keep the direction and the four independent counts. A range matching
        # the data boundaries provides counterevidence, including in horizontal tables.
        fit = _squash(outside_style) if outside_style else (-0.5 if not misfit else 0.0)
        out.emit(node, "range_vertical_fit" if vertical else "range_horizontal_fit", fit)
        out.emit(node, "range_empty_edges", _squash(over_empty))
        out.emit(node, "range_label_edges", _squash(over_label))
        out.emit(node, "range_excluded_far", _squash(under_far))
        out.emit(node, "range_excluded_near", _squash(under_near))
        if misfit:
            me = r if vertical else c
            others = counts[s, vertical] - counts[s, vertical, me]
            matches = good[s, vertical] - good[s, vertical, me]
            out.emit(node, "range_other_totals_fit", matches / (others + 1))
            extra = over_empty + over_label
            missing = under_far + under_near
            out.notes[node]["range"] = (
                f"{address(r, c)} range has {extra} edge positions without data "
                f"and leaves {missing} nearby data positions outside"
            )
        # peers on the same total line, anywhere along it
        _, lo, hi, before = ix.line(*node)
        key = (s, vertical, r if vertical else c, before)
        span, n = max(
            ((span, count - (span == (lo, hi))) for span, count in common[key]),
            key=lambda pair: pair[1],
        )
        if span != (lo, hi) and n >= 2:
            out.emit(
                node,
                "range_peer_span",
                n / sizes[key],
                f"{n} nearby totals cover a different range along the same axis",
            )


def _offline(ix, out, nodes):
    """Additive formulas whose single-cell operands share a line except one nearby."""
    for node in nodes:
        p = ix.parsed(*node)
        if p is None or not p.supported:
            continue
        if any(i.kind == "op" and i.value not in ("+", "-", "u+", "u-") for i in p.items):
            continue
        if any(f != "SUM" for f in p.functions):
            continue
        s = node[0]
        refs = [x for x in p.refs if x.area == 1 and ix.resolve(s, x) == s]
        if len(refs) < 3 or len(refs) != len(p.refs):
            continue
        for axis in (0, 1):
            pos = Counter((x.c1 if axis == 0 else x.r1) for x in refs)
            line, n = pos.most_common(1)[0]
            if n == len(refs) - 1 and n >= 2:
                odd = next(x for x in refs if (x.c1 if axis == 0 else x.r1) != line)
                if abs((odd.c1 if axis == 0 else odd.r1) - line) <= 3:
                    out.emit(
                        node,
                        "operand_off_line",
                        _squash(n, 2),
                        f"{address(odd.r1, odd.c1)} is out of line with {n} other inputs",
                    )


def _label(ix, s, r, c, vertical=False):
    for d in range(1, LABEL_SPAN + 1):
        rr, cc = (r - d, c) if vertical else (r, c - d)
        if rr < 1 or cc < 1:
            break
        v = ix.value(s, rr, cc)
        if _kind(v) == "t" and (n := _norm(v)):
            return n
        if _kind(v) in ("n", "f") and vertical is False and d > 1:
            continue
    return None


def _links(ix, out, nodes):
    groups = defaultdict(list)
    for s, cells in ix.cells.items():
        for (r, c), v in cells.items():
            if _kind(v) != "f":
                continue
            p = ix.parsed(s, r, c)
            if not p.supported or len(p.refs) != 1 or p.functions or p.refs[0].area != 1:
                continue
            if any(i.kind == "op" and i.value not in ("u+", "u-") for i in p.items):
                continue
            ref = p.refs[0]
            t = ix.resolve(s, ref)
            if t is None:
                continue
            mine, theirs = _label(ix, s, r, c), _label(ix, t, ref.r1, ref.c1)
            if mine and theirs:
                groups[s, c, t].append(((s, r, c), mine == theirs))
    for (s, c, t), items in groups.items():
        agree = sum(ok for _, ok in items)
        for node, ok in items:
            if not ok and node in out.values and agree >= 2:
                out.emit(
                    node,
                    "linked_label_mismatch",
                    agree / (len(items) + 1),
                    f"This link changes row label while {agree} links to {t} keep it",
                )


def signals(book: Book, keys: Iterable[Key]):
    wanted = defaultdict(list)
    for key in keys:
        sheet, addr = key
        try:
            wanted[sheet, *split_address(str(addr).upper())].append(key)
        except ValueError:
            continue
    if not wanted or not book:
        return {}
    ix = _Index(book)
    out = _Out(wanted)
    nodes = [n for n in wanted if ix.kind(*n) == "f"]
    if nodes:
        _totals(ix, out, nodes)
        _offline(ix, out, nodes)
        _links(ix, out, nodes)
    result = {}
    for node, same in wanted.items():
        row = out.values[node]
        if any(row):
            notes = out.notes.get(node, {})
            item = (tuple(row), tuple(notes.values()))
            result.update(dict.fromkeys(same, item))
    return result
