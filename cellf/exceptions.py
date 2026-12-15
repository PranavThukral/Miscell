"""Evidence that an unusual number or formula is an intentional exception.

A typed number among formulas, or a formula unlike its neighbours, is often
deliberate: the value a running calculation starts from, actual figures
before projected ones, an entry a total adds with other typed entries, a rate
other formulas multiply by, or a total whose range reaches an empty row of
its table. The same layouts also show when an exception stands alone: a value
typed into a running calculation, a subtotal added like the formulas beside
it, or a total that takes in a heading or covers a different span from the
totals next to it.

Positive values point to a deliberate exception, negative values to a cell
that breaks the pattern of its own block; the label cue only marks what the
nearest labels say. Formulas are parsed, never evaluated. Each cell looks
at most WINDOW cells along and across its lines, so sparse and very large
sheets stay practical.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable

from .formulas import address, parse, split_address

Book = dict[tuple[str, str], "str | int | float | bool"]
Key = tuple[str, str]

NAMES: tuple[str, ...] = (
    "exception_running_seed",  # +: starts a running calculation, -: follows values that could have
    "exception_history_split",  # +: typed values before a switch to formulas that other lines share
    "exception_read_as_input",  # +: used as a factor or range entry, -: only added as a single term
    "exception_total_entry",  # +: a total on its line adds it among typed entries, -: among formulas
    "exception_derived_label",  # label or heading reads like a calculation (average, change, %)
    "exception_total_peers",  # +: totals on its line cover the same span, -: a different one
    "exception_total_edges",  # +: a blank range edge is a table row, -: a heading or spacer line
)
_SLOT = {name: i for i, name in enumerate(NAMES)}

WINDOW = 16  # cells inspected on each side along and across a line
MAX_GAP = 3  # widest run of blanks inside a block
LABEL_SPAN = 30  # how far left or up to look for a label
CHAIN = 8  # copies of a running formula counted after a seed
RANGE_SCAN = 64  # ranges checked per column when looking for a reader
NEAR = 4  # formulas this close along a line decide whether a formula stands out
WIDE = 64  # ranges wider than this many columns are not indexed for readers

AGGREGATES = frozenset(
    {"SUM", "SUBTOTAL", "AVERAGE", "COUNT", "COUNTA", "MIN", "MAX", "PRODUCT", "AGGREGATE"}
)
_ADD_OPS = frozenset({"+", "-", "u+", "u-"})
_DERIVED = re.compile(
    r"%|\b(average|avg|mean|median|percent(?:age)?|pct|ratios?|share|variance|var|"
    r"difference|diff|change|increase|decrease|growth|cumulative|ytd|margin|balance|"
    r"surplus|deficit|profit|per)\b"
)


def _kind(v: object) -> str:
    """n number, f formula, t text; '' for blanks and anything else."""
    if isinstance(v, bool) or v is None:
        return ""
    if type(v) in (int, float):
        try:
            return "n" if math.isfinite(v) else ""
        except OverflowError:  # an integer too large for a float
            return ""
    if isinstance(v, str):
        if v.startswith("="):
            return "f"
        return "t" if v.strip() else ""
    return ""


def _count(positions: list[int], lo: int, hi: int) -> int:
    return bisect_right(positions, hi) - bisect_left(positions, lo)


def _within(positions: list[int], lo: int, hi: int) -> list[int]:
    return positions[bisect_left(positions, lo) : bisect_right(positions, hi)]


class _View:
    """Cells of one sheet as lines holding positions.

    In the column view a line is a column and a position a row: formulas are
    copied down a line and lines sit side by side. The row view swaps both,
    so one routine covers both layouts.
    """

    def __init__(self, sheet: _Sheet, vertical: bool):
        self.sheet = sheet
        self.vertical = vertical
        self.word = "column" if vertical else "row"
        self.f, self.n, self.t, self.occ = (defaultdict(list) for _ in range(4))
        for (r, c), k in sheet.kind.items():
            line, pos = (c, r) if vertical else (r, c)
            {"f": self.f, "n": self.n, "t": self.t}[k][line].append(pos)
            if k != "t":
                self.occ[line].append(pos)
        for table in (self.f, self.n, self.t, self.occ):
            for positions in table.values():
                positions.sort()
        self._dominated = {}

    def cell(self, line: int, pos: int) -> tuple[int, int]:
        return (pos, line) if self.vertical else (line, pos)

    def kind(self, line: int, pos: int) -> str:
        return self.sheet.kind.get(self.cell(line, pos), "")

    def dominated(self, line: int, pos: int) -> bool:
        """Formulas outnumber typed numbers near pos on this line, not counting pos itself."""
        key = (line, pos)
        hit = self._dominated.get(key)
        if hit is None:
            k = self.kind(line, pos)
            f = _count(self.f.get(line, []), pos - WINDOW, pos + WINDOW) - (k == "f")
            n = _count(self.n.get(line, []), pos - WINDOW, pos + WINDOW) - (k == "n")
            hit = self._dominated[key] = f >= 2 and f >= n
        return hit

    def block(self, line: int, pos: int) -> list[int]:
        """Occupied positions of the block around pos: no text and no wide gaps inside."""
        occ = _within(self.occ.get(line, []), pos - WINDOW, pos + WINDOW)
        texts = self.t.get(line, [])
        i = bisect_left(occ, pos)
        lo = hi = i
        while (
            lo > 0
            and occ[lo] - occ[lo - 1] <= MAX_GAP + 1
            and not _count(texts, occ[lo - 1], occ[lo])
        ):
            lo -= 1
        while (
            hi + 1 < len(occ)
            and occ[hi + 1] - occ[hi] <= MAX_GAP + 1
            and not _count(texts, occ[hi], occ[hi + 1])
        ):
            hi += 1
        return occ[lo : hi + 1]


class _Sheet:
    def __init__(self, book: _Book, name: str, cells: dict[tuple[int, int], object]):
        self.book = book
        self.name = name
        self.values = cells
        self.kind = {p: k for p, v in cells.items() if (k := _kind(v))}
        self.views = (_View(self, True), _View(self, False))
        self._parsed = {}

    def parsed(self, r: int, c: int):
        key = (r, c)
        if key not in self._parsed:
            v = self.values.get(key)
            self._parsed[key] = parse(v, r, c) if self.kind.get(key) == "f" else None
        return self._parsed[key]

    def text(self, r: int, c: int) -> str:
        v = self.values.get((r, c))
        return v.casefold() if self.kind.get((r, c)) == "t" else ""


def _role(p) -> str:
    """How a formula uses what it reads: link (=A1), term (adds things up) or factor."""
    items = [i for i in p.items if not (i.kind == "op" and i.value == "u+")]
    if len(items) == 1 and items[0].ref is not None:
        return "link"
    for i in p.items:
        if i.kind == "op" and i.value not in _ADD_OPS:
            return "factor"
        if i.kind == "func" and i.value != "SUM":
            return "factor"
    return "term"


class _Book:
    def __init__(self, book: Book):
        grouped = defaultdict(dict)
        for (sheet, addr), v in book.items():
            try:
                grouped[sheet][split_address(str(addr).upper())] = v
            except ValueError:
                continue
        self.sheets = {s: _Sheet(self, s, cells) for s, cells in grouped.items()}
        self._fold = {}
        for s in self.sheets:
            self._fold.setdefault(s.casefold(), s)
        self._readers = None

    def resolve(self, host: str, ref) -> str | None:
        return host if ref.sheet is None else self._fold.get(ref.sheet.casefold())

    def readers(self):
        """(single-cell readers by role, ranges by sheet and column) over the whole book."""
        if self._readers is None:
            single = defaultdict(lambda: defaultdict(int))
            ranges = defaultdict(lambda: defaultdict(set))
            for s, sh in self.sheets.items():
                for (r, c), k in sh.kind.items():
                    if k != "f":
                        continue
                    p = sh.parsed(r, c)
                    if not p.supported:
                        continue
                    for ref in p.refs:
                        target = self.resolve(s, ref)
                        if target is None or not ref.in_bounds():
                            continue
                        if ref.area == 1:
                            step = (
                                target == s
                                and (ref.r1, ref.c1) in ((r - 1, c), (r, c - 1))
                                and not (ref.abs_r1 if ref.r1 < r else ref.abs_c1)
                            )
                            # a running formula reading the cell before it is a step, not a use
                            role = "step" if step else _role(p)
                            single[target, ref.r1, ref.c1][role] += 1
                        elif ref.c2 - ref.c1 < WIDE:
                            for col in range(ref.c1, ref.c2 + 1):
                                ranges[target][col].add((ref.r1, ref.r2))
            # Distinct spans only: many formulas often read the same range.
            ranges = {
                s: {col: sorted(spans) for col, spans in by_col.items()}
                for s, by_col in ranges.items()
            }
            self._readers = (single, ranges)
        return self._readers


class _Out:
    def __init__(self):
        self.values = defaultdict(lambda: [0.0] * len(NAMES))
        self.notes = defaultdict(dict)

    def emit(self, key, name, value, note=""):
        value = max(-1.0, min(1.0, float(value)))
        if not math.isfinite(value) or not value:
            return
        row = self.values[key]
        slot = _SLOT[name]
        if abs(value) > abs(row[slot]):
            row[slot] = value
            if note:
                self.notes[key][name] = note


def _reads_previous(sh: _Sheet, view: _View, line: int, pos: int) -> bool:
    """Does the formula at pos + 1 read the cell at pos, relative along the line?"""
    p = sh.parsed(*view.cell(line, pos + 1))
    if p is None or not p.supported:
        return False
    r, c = view.cell(line, pos)
    for ref in p.refs:
        if ref.sheet is None and ref.area == 1 and (ref.r1, ref.c1) == (r, c):
            if not (ref.abs_r1 if view.vertical else ref.abs_c1):
                return True
    return False


def _running_seed(sh: _Sheet, out: _Out, key, r: int, c: int) -> None:
    """A typed number that a run of copied formulas builds on, one step at a time."""
    for view in sh.views:
        line, pos = (c, r) if view.vertical else (r, c)
        if not _reads_previous(sh, view, line, pos):
            continue
        first = sh.parsed(*view.cell(line, pos + 1))
        chain = 1
        while chain < CHAIN:
            p = sh.parsed(*view.cell(line, pos + 1 + chain))
            if p is None or p.template != first.template:
                break
            chain += 1
        if chain < 2:
            continue
        strength = min(1.0, chain / 4)
        start = address(*view.cell(line, pos + 1))
        before = view.kind(line, pos - 1) in ("n", "f")
        previous = sh.parsed(*view.cell(line, pos - 1)) if before else None
        if previous is not None and previous.template == first.template:
            value = -1.0
            note = f"breaks a run of copied formulas that each build on the cell before ({start})"
        elif before:
            value = -strength
            note = (
                f"{start} and {chain - 1} copies build on this typed number, but a value "
                f"sits before it in its {view.word}"
            )
        else:
            value = strength
            note = f"starting value: {start} and {chain - 1} copies build on it one step at a time"
        out.emit(key, "exception_running_seed", value, note)
        return


def _history_split(sh: _Sheet, out: _Out, key, r: int, c: int) -> None:
    """Typed figures before the point where a line switches to formulas, as on other lines."""
    best = None
    for view, other in (sh.views, sh.views[::-1]):
        line, pos = (c, r) if view.vertical else (r, c)
        block = view.block(line, pos)
        kinds = [view.kind(line, q) for q in block]
        formulas = [q for q, k in zip(block, kinds) if k == "f"]
        if not formulas:
            continue
        if formulas[0] > pos:
            # typed before the switch: other lines with the same switch agree
            switch = formulas[0]
            if any(k != "n" for q, k in zip(block, kinds) if q < switch):
                continue
            agree = disagree = 0
            for q in _within(other.occ.get(pos, []), line - WINDOW, line + WINDOW):
                if q == line or view.kind(q, switch) != "f":
                    continue
                if view.kind(q, pos) == "n":
                    agree += 1
                else:
                    disagree += 1
            if agree + disagree == 0:
                continue
            value = (agree - disagree) / (agree + disagree) * min(1.0, (agree + disagree) / 2)
            where = address(*view.cell(line, switch))
            note = (
                f"typed before {where}, where its {view.word} switches to formulas; "
                f"{agree} of {agree + disagree} similar {view.word}s are typed here too"
            )
        else:
            # typed after the line has switched to formulas
            later = [q for q in formulas if q > pos]
            if not later:
                continue
            calculated = sum(
                1
                for q in _within(other.occ.get(pos, []), line - WINDOW, line + WINDOW)
                if q != line and view.kind(q, pos) == "f"
            )
            if not calculated:
                continue
            value = -min(1.0, calculated / 2)
            note = (
                f"typed between formulas in its {view.word}, where {calculated} nearby "
                f"{view.word}s calculate"
            )
        if best is None or abs(value) > abs(best[0]):
            best = (value, note)
    if best is not None:
        out.emit(key, "exception_history_split", *best)


def _read_as_input(index: _Book, sh: _Sheet, out: _Out, key, r: int, c: int) -> None:
    """How other formulas use a typed number: as a factor or range entry, or as a single term."""
    single, ranges = index.readers()
    roles = single.get((sh.name, r, c), {})
    factor, term = roles.get("factor", 0), roles.get("term", 0)
    in_range = _covered(ranges, sh.name, r, c)
    good = factor + in_range
    if good + term == 0:
        return
    value = (good - term) / (good + term)
    if term and not good:
        note = f"{term} formulas add this typed number as a single term, as they would a subtotal"
    elif factor:
        note = f"{factor} formulas use this typed number as a factor, like a rate or price"
    else:
        note = ""
    out.emit(key, "exception_read_as_input", value, note)


def _covered(ranges, sheet: str, r: int, c: int) -> bool:
    """Does a range some formula reads hold (r, c)? The RANGE_SCAN nearest starts are tried."""
    spans = ranges.get(sheet, {}).get(c, [])
    i = bisect_right(spans, (r, math.inf))
    return any(last >= r for _, last in spans[max(0, i - RANGE_SCAN) : i])


def _total_entry(sh: _Sheet, out: _Out, key, r: int, c: int) -> None:
    """A total on the number's own row or column adds it: alongside typed entries, or formulas?"""
    best = None
    for view in sh.views:
        line, pos = (c, r) if view.vertical else (r, c)
        for q in _within(view.f.get(line, []), pos - WINDOW, pos + WINDOW):
            p = sh.parsed(*view.cell(line, q))
            if not p.supported or (_role(p) != "term" and not AGGREGATES.intersection(p.functions)):
                continue
            spans, adds = [], False
            for ref in p.refs:
                across = (ref.c1, ref.c2) if view.vertical else (ref.r1, ref.r2)
                if ref.sheet is not None or across != (line, line):
                    continue
                lo, hi = (ref.r1, ref.r2) if view.vertical else (ref.c1, ref.c2)
                spans.append((lo, hi))
                adds |= lo <= pos <= hi
            if not adds:
                continue
            typed = sum(_count(view.n.get(line, []), lo, hi) for lo, hi in spans) - 1
            formulas = sum(_count(view.f.get(line, []), lo, hi) for lo, hi in spans)
            if typed + formulas and (best is None or typed + formulas > best[0] + best[1]):
                best = (typed, formulas, address(*view.cell(line, q)))
    if best is None:
        return
    typed, formulas, where = best
    if typed > formulas:
        note = f"{where} adds it with {typed} other typed entries, so it reads as data"
    elif formulas > typed:
        note = f"{where} adds it alongside {formulas} formulas, as if it were one of them"
    else:
        note = ""
    out.emit(key, "exception_total_entry", (typed - formulas) / (typed + formulas), note)


def _stands_out(sh: _Sheet, r: int, c: int) -> bool:
    """A typed number where formulas are expected, or a formula unlike the nearest ones.

    A number stands out in a line where formulas outnumber typed numbers, or
    between formulas of one shape. A formula stands out when another shape,
    seen twice or more, is more common than its own among the formulas near it
    along a line.
    """
    kind = sh.kind.get((r, c))
    for view in sh.views:
        line, pos = (c, r) if view.vertical else (r, c)
        if kind == "n" and view.dominated(line, pos):
            return True
        near = [q for q in _within(view.f.get(line, []), pos - NEAR, pos + NEAR) if q != pos]
        templates = [sh.parsed(*view.cell(line, q)).template for q in near]
        if kind == "n":
            before = {t for q, t in zip(near, templates) if q < pos}
            if before.intersection(t for q, t in zip(near, templates) if q > pos):
                return True
            continue
        counts = Counter(templates)
        own = counts.pop(sh.parsed(r, c).template, 0)
        if max(counts.values(), default=0) >= max(2, own + 1):
            return True
    return False


def _labels(sh: _Sheet, r: int, c: int) -> list[str]:
    """Nearest text to the left, first text in the row, and up to two headings above."""
    found = []
    row = sh.views[1]
    texts = _within(row.t.get(r, []), c - LABEL_SPAN, c - 1)
    if texts:
        found.append(sh.text(r, texts[-1]))
    first = row.t.get(r, [])
    if first and first[0] < c and (not texts or first[0] != texts[-1]):
        found.append(sh.text(r, first[0]))
    col = sh.views[0]
    above = _within(col.t.get(c, []), r - LABEL_SPAN, r - 1)
    found.extend(sh.text(q, c) for q in above[-2:])
    return [t for t in found if t]


def _label_cues(sh: _Sheet, out: _Out, key, r: int, c: int) -> None:
    for text in _labels(sh, r, c):
        hit = _DERIVED.search(text)
        if hit:
            out.emit(
                key,
                "exception_derived_label",
                1.0,
                f"labelled '{hit.group(0)}', like a calculation",
            )


def _span(sh: _Sheet, r: int, c: int):
    """(vertical, start offset, end offset) of an aggregate over one range on its own line."""
    p = sh.parsed(r, c)
    if p is None or not p.supported or not AGGREGATES.intersection(p.functions) or len(p.refs) != 1:
        return None
    ref = p.refs[0]
    if ref.sheet is not None or ref.area < 2:
        return None
    if ref.c1 == ref.c2 == c and not ref.r1 <= r <= ref.r2:
        return True, ref.r1 - r, ref.r2 - r
    if ref.r1 == ref.r2 == r and not ref.c1 <= c <= ref.c2:
        return False, ref.c1 - c, ref.c2 - c
    return None


def _total_peers(sh: _Sheet, out: _Out, key, r: int, c: int) -> None:
    """Totals side by side usually cover the same span of their own lines."""
    mine = _span(sh, r, c)
    if mine is None:
        return
    vertical = mine[0]
    across = sh.views[1] if vertical else sh.views[0]
    line, pos = (r, c) if vertical else (c, r)
    agree = differ = 0
    for q in _within(across.f.get(line, []), pos - WINDOW, pos + WINDOW):
        if q == pos:
            continue
        theirs = _span(sh, *across.cell(line, q))
        if theirs is None or theirs[0] != vertical:
            continue
        if theirs == mine:
            agree += 1
        else:
            differ += 1
    if agree + differ == 0:
        return
    value = (agree - differ) / (agree + differ)
    word = "row" if vertical else "column"
    note = (
        f"{differ} of {agree + differ} totals in its {word} cover a different span"
        if differ > agree
        else ""
    )
    out.emit(key, "exception_total_peers", value, note)


def _total_edges(sh: _Sheet, out: _Out, key, r: int, c: int) -> None:
    """A total whose range starts or ends on a blank or label: a table line, or a heading?"""
    span = _span(sh, r, c)
    if span is None:
        return
    vertical, first, last = span
    view, across = (sh.views[0], sh.views[1]) if vertical else (sh.views[1], sh.views[0])
    line, pos = (c, r) if vertical else (r, c)
    edges = [pos + d for d in dict.fromkeys((first, last)) if view.kind(line, pos + d) in ("", "t")]
    if not edges:
        return
    word = "row" if vertical else "column"
    for e in edges:
        others = _within(across.occ.get(e, []), line - WINDOW, line + WINDOW)
        if not any(q != line for q in others):
            where = address(*view.cell(line, e))
            note = f"its range takes in {where}, on a {word} with no figures nearby, like a heading"
            out.emit(key, "exception_total_edges", -1.0, note)
            return
    note = f"its range ends on an empty cell of a {word} that holds figures elsewhere in the table"
    out.emit(key, "exception_total_edges", 1.0, note)


def signals(book: Book, keys: Iterable[Key]):
    """Map requested cells to (values in NAMES order, plain-English evidence).

    Values are finite and within [-1, 1]. Cells with no evidence are left out
    and count as all zeros. Evidence is measured over the whole book, so a
    cell's result does not depend on which other cells are requested.
    """
    wanted = defaultdict(set)
    for sheet, addr in keys:
        try:
            wanted[sheet].add(split_address(str(addr).upper()))
        except (TypeError, ValueError):
            continue
    if not wanted or not book:
        return {}
    index = _Book(book)
    out = _Out()
    for sheet, cells in sorted(wanted.items()):
        sh = index.sheets.get(sheet)
        if sh is None:
            continue
        for r, c in sorted(cells):
            kind = sh.kind.get((r, c), "")
            key = (sheet, address(r, c))
            if kind not in ("n", "f"):
                continue
            if kind == "f":
                _total_peers(sh, out, key, r, c)
                _total_edges(sh, out, key, r, c)
            else:
                _running_seed(sh, out, key, r, c)
            if not _stands_out(sh, r, c):
                continue
            if kind == "n":
                _history_split(sh, out, key, r, c)
                _read_as_input(index, sh, out, key, r, c)
                _total_entry(sh, out, key, r, c)
            _label_cues(sh, out, key, r, c)
    return {
        key: (tuple(values), tuple(out.notes[key][n] for n in NAMES if n in out.notes[key]))
        for key, values in out.values.items()
    }
