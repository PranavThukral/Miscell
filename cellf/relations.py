"""Typed-in numbers that a row's or column's own formulas would reproduce.

A formula repeated along a row or column is copied to each fixed number on that line
and computed from the literal numbers it would read there. Two kinds of evidence
come out of that:

- quiet members: the copy gives this number, but only from zeros or one input
  (a zero result or a passed-through value). numeric_patterns skips such matches
  because on their own they happen by accident; here they count only where the
  formula already repeats, or where the same row label in a parallel block above
  or below holds the formula.
- the line vote: how many of the line's fixed numbers the copy reproduces. When
  most of them do, the whole line holds pasted results, including numbers whose
  own match is untestable or trivial.

Copies read same-sheet literal numbers and blanks through + - * / ^ % and SUM only.
A formula, text or error operand, another sheet or any other function stops the
copy: no chain of formulas is followed. Work is limited to the rows and columns
that hold requested cells.

Values lie in [0, 1]; larger means the number looks like a computed result.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable

from .formulas import Parsed, address, parse, split_address

Book = dict[tuple[str, str], "str | int | float | bool"]
Key = tuple[str, str]

NAMES: tuple[str, ...] = (
    "relation_quiet_member",  # zero or one-input value its line's formula, or a stacked block's, gives
    "relation_line_vote",  # share of fixed numbers on its line that the line's formula reproduces
)
_SLOT = {name: i for i, name in enumerate(NAMES)}

LINE_SHAPES = 2  # most common local formula shapes tried per row or column
VOTERS = 64  # fixed numbers per line and shape checked for the vote, nearest the formulas first
PEERS = 8  # rows with the same label checked per cell
SUM_AREA = 64  # largest range a copied SUM may read
_PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}


def _number(v: object) -> bool:
    if type(v) not in (int, float):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _tolerance(x: float) -> float:
    """Half a unit in the last decimal place a stored number shows."""
    for d in range(10):
        if abs(x - round(x, d)) <= 1e-9 * max(1.0, abs(x)):
            break
    return max(0.5 * 10.0**-d, 1e-9 * abs(x)) + 1e-12


def _norm(text: str) -> str:
    if text.startswith("#"):
        return ""
    t = re.sub(r"[\W_]+", " ", text.casefold()).strip()
    t = re.sub(r"^(\d+ )+", "", t)
    return t if len(t) >= 3 and any(ch.isalpha() for ch in t) else ""


def _squash(n: float, scale: float = 1.0) -> float:
    return n / (abs(n) + scale)


def _close(x: float, y: float, tol: float) -> bool:
    return abs(x - y) <= tol + 1e-9 * abs(y)


class _Fail(Exception):
    pass


class _Sheet:
    def __init__(self, cells: dict[tuple[int, int], object]):
        self.nums: dict[tuple[int, int], float] = {}
        self.formulas: dict[tuple[int, int], str] = {}
        self.labels: dict[tuple[int, int], str] = {}
        self.other: set[tuple[int, int]] = set()  # text, errors and formulas
        for pos, v in cells.items():
            if v is None or isinstance(v, bool):
                continue
            if _number(v):
                self.nums[pos] = float(v)
            elif isinstance(v, str) and v.startswith("="):
                self.formulas[pos] = v
                self.other.add(pos)
            elif isinstance(v, str):
                if v.strip():
                    self.other.add(pos)
                    if norm := _norm(v):
                        self.labels[pos] = norm
            else:
                self.other.add(pos)
        self._parsed: dict[tuple[int, int], Parsed] = {}
        self._tol: dict[tuple[int, int], float] = {}
        self.on: dict[tuple[bool, int], list[int]] = defaultdict(list)  # formulas per line
        self.nums_on: dict[tuple[bool, int], list[int]] = defaultdict(list)
        for r, c in sorted(self.formulas):
            self.on[True, c].append(r)
            self.on[False, r].append(c)
        for r, c in sorted(self.nums):
            self.nums_on[True, c].append(r)
            self.nums_on[False, r].append(c)

    def parsed(self, pos: tuple[int, int]) -> Parsed:
        p = self._parsed.get(pos)
        if p is None:
            p = self._parsed[pos] = parse(self.formulas[pos], *pos)
        return p

    def tol(self, pos: tuple[int, int]) -> float:
        t = self._tol.get(pos)
        if t is None:
            t = self._tol[pos] = _tolerance(self.nums[pos])
        return t


def _evaluate(sheet: _Sheet, p: Parsed, dr: int, dc: int, at: tuple[int, int]):
    """(value, numbers read) of p copied by (dr, dc) and computed from literals, else None.

    Blanks read as zero. A formula, text or error operand, a reference to `at` or to
    another sheet, a function other than SUM or a range over SUM_AREA cells fails.
    """
    items = [i for i in p.items if not (i.kind == "op" and i.value == "u+")]
    pos = 0
    reads: list[float] = []

    def value(r: int, c: int) -> float:
        if (r, c) == at or (r, c) in sheet.other:
            raise _Fail
        x = sheet.nums.get((r, c))
        if x is None:
            return 0.0
        reads.append(x)
        return x

    def reference(ref, in_sum: bool) -> float:
        if ref.sheet is not None:
            raise _Fail
        moved = ref.shifted(dr, dc)
        if not moved.in_bounds() or moved.area > (SUM_AREA if in_sum else 1):
            raise _Fail
        total = 0.0
        for r in range(moved.r1, moved.r2 + 1):
            for c in range(moved.c1, moved.c2 + 1):
                if in_sum and (r, c) not in sheet.formulas and (r, c) != at:
                    if (r, c) in sheet.nums:
                        total += value(r, c)
                    continue  # SUM skips blanks and text
                total += value(r, c)
        return total

    def atom() -> float:
        nonlocal pos
        if pos >= len(items):
            raise _Fail
        i = items[pos]
        pos += 1
        if i.kind == "op" and i.value == "u-":
            return -atom()
        if i.kind == "num":
            return float(i.num)
        if i.kind == "ref":
            return reference(i.ref, False)
        if i.kind == "open":
            v = expr(0)
            if pos >= len(items) or items[pos].kind != "close":
                raise _Fail
            pos += 1
            return v
        if i.kind == "func" and i.value == "SUM":
            total = 0.0
            while True:
                nxt = items[pos + 1] if pos + 1 < len(items) else None
                if items[pos].kind == "ref" and nxt is not None and nxt.kind in ("sep", "close"):
                    total += reference(items[pos].ref, True)
                    pos += 1
                else:
                    total += expr(0)
                if items[pos].kind == "close":
                    pos += 1
                    return total
                if items[pos].kind != "sep":
                    raise _Fail
                pos += 1
        raise _Fail

    def expr(minimum: int) -> float:
        nonlocal pos
        left = atom()
        while pos < len(items):
            i = items[pos]
            if i.kind == "op" and i.value == "%":
                pos += 1
                left /= 100
                continue
            if i.kind != "op" or i.value not in _PREC or _PREC[i.value] < minimum:
                break
            pos += 1
            right = expr(_PREC[i.value] + 1)  # Excel groups every operator left to right
            if i.value == "+":
                left += right
            elif i.value == "-":
                left -= right
            elif i.value == "*":
                left *= right
            elif i.value == "/":
                left /= right
            elif left > 0 or float(right).is_integer():
                left = math.pow(left, right)
            else:
                raise _Fail
        return left

    if not p.supported or not p.refs:
        return None
    try:
        result = expr(0)
    except (_Fail, ArithmeticError, ValueError, IndexError):
        return None
    if pos != len(items) or not math.isfinite(result) or not reads:
        return None
    return result, reads


def _trivial(x: float, reads: list[float]) -> bool:
    """A zero, or one input passed through: true of many formulas by accident."""
    nonzero = [v for v in reads if v]
    return x == 0 or len(nonzero) < 2 or any(abs(v) == abs(x) for v in nonzero)


def _local(p: Parsed, r: int, c: int, vertical: bool) -> bool:
    """Reads only its own row (when copied down a column) or column, apart from fixed cells."""
    own = False
    for ref in p.refs:
        if ref.sheet is not None:
            return False
        parts = (
            ((ref.r1, ref.abs_r1), (ref.r2, ref.abs_r2))
            if vertical
            else ((ref.c1, ref.abs_c1), (ref.c2, ref.abs_c2))
        )
        for pos, fixed in parts:
            if fixed:
                continue
            if pos != (r if vertical else c):
                return False
            own = True
    return own


def _copy_only(p: Parsed) -> bool:
    """One cell, alone or plus or minus a whole number (a counter): nothing is computed."""
    items = [i for i in p.items if not (i.kind == "op" and i.value in ("u+", "u-"))]
    refs = [i for i in items if i.kind == "ref"]
    if len(refs) != 1 or refs[0].ref.area != 1:
        return False
    rest = [i for i in items if i.kind not in ("ref", "open", "close")]
    if not rest:
        return True
    return (
        len(rest) == 2
        and {i.kind for i in rest} == {"op", "num"}
        and next(i for i in rest if i.kind == "op").value in ("+", "-")
        and float(next(i for i in rest if i.kind == "num").num).is_integer()
    )


class _Lines:
    """Common local formulas of each row and column, and how many fixed numbers they reproduce."""

    def __init__(self, sheet: _Sheet):
        self.sheet = sheet
        self._shapes: dict[tuple[bool, int], list[list[int]]] = {}
        self._votes: dict[tuple[bool, int, int], tuple[int, int]] = {}

    def shapes(self, vertical: bool, line: int) -> list[list[int]]:
        """Positions of the most common computing formula shapes that read only their own line."""
        key = (vertical, line)
        hit = self._shapes.get(key)
        if hit is None:
            groups: dict[str, list[int]] = defaultdict(list)
            for q in self.sheet.on.get(key, ()):
                cell = (q, line) if vertical else (line, q)
                p = self.sheet.parsed(cell)
                if p.supported and p.refs and not _copy_only(p) and _local(p, *cell, vertical):
                    groups[p.template].append(q)
            hit = sorted(groups.values(), key=lambda qs: (-len(qs), qs[0]))[:LINE_SHAPES]
            self._shapes[key] = hit
        return hit

    def copy(self, vertical: bool, line: int, positions: list[int], at: tuple[int, int]):
        """The nearest formula of a shape, copied to `at` and computed: (value, reads, origin)."""
        pos = at[0] if vertical else at[1]
        i = bisect_left(positions, pos)
        near = min(positions[max(0, i - 1) : i + 1], key=lambda q: abs(q - pos))
        origin = (near, line) if vertical else (line, near)
        found = _evaluate(
            self.sheet, self.sheet.parsed(origin), at[0] - origin[0], at[1] - origin[1], at
        )
        return None if found is None else (*found, origin)

    def vote(self, vertical: bool, line: int, shape: int) -> tuple[int, int]:
        """(fixed numbers the shape reproduces, fixed numbers it can be computed at)."""
        key = (vertical, line, shape)
        hit = self._votes.get(key)
        if hit is None:
            positions = self.shapes(vertical, line)[shape]

            def gap(u: int) -> int:
                i = bisect_left(positions, u)
                return min(abs(u - positions[j]) for j in (i - 1, i) if 0 <= j < len(positions))

            matched = tried = 0
            for u in sorted(self.sheet.nums_on.get((vertical, line), ()), key=gap)[:VOTERS]:
                at = (u, line) if vertical else (line, u)
                found = self.copy(vertical, line, positions, at)
                if found is not None:
                    tried += 1
                    matched += _close(self.sheet.nums[at], found[0], self.sheet.tol(at))
            hit = self._votes[key] = (matched, tried)
        return hit


def _lines(sheet: _Sheet, cells: list[tuple[int, int]], out: _Out) -> None:
    lines = _Lines(sheet)
    for r, c in cells:
        x = sheet.nums[r, c]
        for vertical in (True, False):
            line = c if vertical else r
            where = "column" if vertical else "row"
            for shape, positions in enumerate(lines.shapes(vertical, line)):
                matched, tried = lines.vote(vertical, line, shape)
                origin = address(*((positions[0], c) if vertical else (r, positions[0])))
                if matched >= 2 and tried >= 3:
                    share = (
                        (matched - 1) / (tried - 1) * min(1.0, math.log1p(matched) / math.log1p(8))
                    )
                    out.put(
                        (r, c),
                        "relation_line_vote",
                        share,
                        f"{matched} of {tried} fixed numbers in its {where} equal what the formula "
                        f"in {origin} would give there",
                    )
                found = lines.copy(vertical, line, positions, (r, c))
                if found is None or not _close(x, found[0], sheet.tol((r, c))):
                    continue
                if _trivial(x, found[1]):
                    n = len(positions)
                    out.put(
                        (r, c),
                        "relation_quiet_member",
                        0.4 + 0.6 * _squash(n - 1, 2),
                        f"fixed number {x:g} is what {address(*found[2])}"
                        f"{f' and {n - 1} like it' if n > 1 else ''} in its {where} would give "
                        f"here, though only from zeros or one input",
                    )
                break  # the most common shape that applies here decides


def _stacked(sheet: _Sheet, cells: list[tuple[int, int]], out: _Out) -> None:
    """Quiet members of a formula under the same row label in a block above or below."""
    by_label: dict[tuple[int, str], list[int]] = defaultdict(list)  # (label column, text) -> rows
    in_row: dict[int, list[int]] = defaultdict(list)
    for (r, c), text in sorted(sheet.labels.items()):
        by_label[c, text].append(r)
        in_row[r].append(c)
    for r, c in cells:
        cols = in_row.get(r, ())
        i = bisect_left(cols, c) - 1
        if i < 0:
            continue
        text = sheet.labels[r, cols[i]]
        x = sheet.nums[r, c]
        rows = by_label[cols[i], text]
        j = bisect_left(rows, r)
        near = sorted(rows[max(0, j - PEERS) : j + PEERS + 1], key=lambda q: (abs(q - r), q))
        for r2 in near[: PEERS + 1]:
            if r2 == r or (r2, c) not in sheet.formulas:
                continue
            p = sheet.parsed((r2, c))
            if _copy_only(p):
                continue
            found = _evaluate(sheet, p, r - r2, 0, (r, c))
            if found is None or not _close(x, found[0], sheet.tol((r, c))):
                continue
            if _trivial(x, found[1]):
                out.put(
                    (r, c),
                    "relation_quiet_member",
                    0.6,
                    f"{address(r2, c)}, also labelled {text!r}, holds {sheet.formulas[r2, c]}; "
                    f"copied here it gives {x:g}, though only from zeros or one input",
                )
            break


class _Out:
    def __init__(self):
        self.values: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0] * len(NAMES))
        self.notes: dict[tuple[int, int], dict[str, tuple[float, str]]] = defaultdict(dict)

    def put(self, pos: tuple[int, int], name: str, value: float, note: str) -> None:
        if not value > 0:
            return
        value = min(1.0, float(value))
        row = self.values[pos]
        if value > row[_SLOT[name]]:
            row[_SLOT[name]] = value
            self.notes[pos][name] = (value, note)


def signals(
    book: Book, keys: Iterable[Key]
) -> dict[Key, tuple[tuple[float, ...], tuple[str, ...]]]:
    """Map requested literal numbers to (values in NAMES order, plain-English evidence).

    Keys that are not literal numbers, or that show no evidence, are left out and
    count as all zeros. Only sheets holding requested keys are read, and only the
    rows and columns through those keys are analysed, so evidence for a key does not
    depend on which other keys are requested.
    """
    wanted: dict[str, dict[tuple[int, int], Key]] = defaultdict(dict)
    for key in keys:
        try:
            sheet, addr = key
            wanted[sheet][split_address(str(addr).upper())] = key
        except (TypeError, ValueError):
            continue
    if not wanted or not book:
        return {}
    grouped: dict[str, dict[tuple[int, int], object]] = defaultdict(dict)
    for (sheet, addr), v in book.items():
        if sheet in wanted:
            try:
                grouped[sheet][split_address(str(addr).upper())] = v
            except (TypeError, ValueError):
                continue
    result = {}
    for name, requested in wanted.items():
        sheet = _Sheet(grouped.get(name, {}))
        cells = sorted(p for p in requested if p in sheet.nums)
        if not cells:
            continue
        out = _Out()
        _lines(sheet, cells, out)
        _stacked(sheet, cells, out)
        for pos in cells:
            if pos in out.values:
                notes = sorted(out.notes[pos].values(), key=lambda e: -e[0])
                result[requested[pos]] = (
                    tuple(out.values[pos]),
                    tuple(dict.fromkeys(n for _, n in notes)),
                )
    return result
