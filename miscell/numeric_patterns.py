"""Numeric evidence from computing formulas and from how literal numbers were made.

Uses a bounded arithmetic subset and skips unsupported calculations.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable

from miscell.formulas import Parsed, Ref, address, parse, split_address

Book = dict[tuple[str, str], "str | int | float | bool"]
Key = tuple[str, str]

NAMES: tuple[str, ...] = (
    "numeric_line_formula",  # equals a formula from its row or column computed here
    "numeric_formula_result",  # equals the computed result of a formula elsewhere
)
_SLOT = {name: i for i, name in enumerate(NAMES)}


class _Fail(Exception):
    """The small evaluator cannot compute this expression."""


def _num(v: object) -> bool:
    return type(v) in (int, float) and math.isfinite(v)


# --- a small evaluator over parsed formula items -------------------------------------------

_BINARY = {"=": 1, "<>": 1, "<": 1, ">": 1, "<=": 1, ">=": 1, "&": 2, "+": 3, "-": 3}
_BINARY.update({"*": 4, "/": 4, "^": 5})
_COMPARE = {
    "=": lambda x, y: x == y,
    "<>": lambda x, y: x != y,
    "<": lambda x, y: x < y,
    ">": lambda x, y: x > y,
    "<=": lambda x, y: x <= y,
    ">=": lambda x, y: x >= y,
}


def _tree(items) -> tuple:
    """Expression tree of parsed items; raises _Fail for anything outside the grammar."""
    pos = 0

    def atom():
        nonlocal pos
        if pos >= len(items):
            raise _Fail
        i = items[pos]
        pos += 1
        if i.kind == "op" and i.value in ("u-", "u+"):
            inner = atom()  # Excel binds negation tighter than ^
            return ("neg", inner) if i.value == "u-" else inner
        if i.kind == "num":
            node = ("num", i.num)
        elif i.kind == "ref":
            node = ("ref", i.ref)
        elif i.kind == "str":
            node = ("str", i.value[1:-1].replace('""', '"'))
        elif i.kind == "bool":
            node = ("num", 1.0 if i.value == "TRUE" else 0.0)
        elif i.kind == "open":
            node = expr(0)
            if pos >= len(items) or items[pos].kind != "close":
                raise _Fail
            pos += 1
        elif i.kind == "func":
            args = []
            if pos < len(items) and items[pos].kind == "close":
                pos += 1
            else:
                while True:
                    if pos < len(items) and items[pos].kind in ("sep", "close"):
                        args.append(("blank",))
                    else:
                        args.append(expr(0))
                    if pos >= len(items):
                        raise _Fail
                    if items[pos].kind == "close":
                        pos += 1
                        break
                    if items[pos].kind != "sep" or items[pos].value != ",":
                        raise _Fail
                    pos += 1
            node = ("call", i.value, tuple(args))
        else:
            raise _Fail
        while pos < len(items) and items[pos].kind == "op" and items[pos].value == "%":
            pos += 1
            node = ("bin", "/", node, ("num", 100.0))
        return node

    def expr(minimum):
        nonlocal pos
        lhs = atom()
        while pos < len(items):
            i = items[pos]
            level = _BINARY.get(i.value) if i.kind == "op" else None
            if level is None or level < minimum:
                break
            pos += 1
            lhs = ("bin", i.value, lhs, expr(level + 1))
        return lhs

    node = expr(0)
    if pos != len(items):
        raise _Fail
    return node


def _scalar(v: object) -> float:
    """Arithmetic operand: blanks are zero; text and ranges cannot be computed."""
    if v is None:
        return 0.0
    if isinstance(v, (bool, int, float)):
        return float(v)
    raise _Fail


def _flat(args) -> list[float]:
    """Numbers an aggregate reads: numbers inside ranges, scalar arguments coerced."""
    out = []
    for a in args:
        if isinstance(a, list):
            out.extend(float(v) for v in a if _num(v))
        else:
            out.append(_scalar(a))
    return out


def _round(x: float, n: float, mode: str) -> float:
    k = 10.0 ** int(n)
    y = abs(x) * k
    if mode == "half":
        y = math.floor(y + 0.5 + 1e-9)
    elif mode == "up":
        y = math.ceil(y - 1e-9)
    else:
        y = math.floor(y + 1e-9)
    return math.copysign(y / k, x)


def _power(a: float, b: float) -> float:
    try:
        y = a**b
    except (OverflowError, ZeroDivisionError):
        raise _Fail from None
    if isinstance(y, complex) or not math.isfinite(y):
        raise _Fail
    return y


_SUBTOTAL = {1: "AVERAGE", 2: "COUNT", 4: "MAX", 5: "MIN", 6: "PRODUCT", 9: "SUM"}


def _call(name: str, args: list) -> float:
    if name in ("SUM", "AVERAGE", "MIN", "MAX", "COUNT", "PRODUCT"):
        xs = _flat(args)
        if name == "SUM":
            return math.fsum(xs)
        if name == "COUNT":
            return float(len(xs))
        if not xs:
            if name == "AVERAGE":
                raise _Fail
            return 0.0
        if name == "PRODUCT":
            return math.prod(xs)
        if name == "AVERAGE":
            return math.fsum(xs) / len(xs)
        return min(xs) if name == "MIN" else max(xs)
    if any(isinstance(a, list) for a in args):
        raise _Fail
    xs = [_scalar(a) for a in args]
    n = len(xs)
    if name == "ABS" and n == 1:
        return abs(xs[0])
    if name in ("ROUND", "ROUNDUP", "ROUNDDOWN") and n == 2 and abs(xs[1]) <= 12:
        return _round(xs[0], xs[1], {"ROUND": "half", "ROUNDUP": "up", "ROUNDDOWN": "down"}[name])
    if name == "INT" and n == 1:
        return float(math.floor(xs[0]))
    if name == "TRUNC" and (n == 1 or (n == 2 and abs(xs[1]) <= 12)):
        return _round(xs[0], xs[1] if n == 2 else 0, "down")
    if name == "SQRT" and n == 1 and xs[0] >= 0:
        return math.sqrt(xs[0])
    if name == "MOD" and n == 2 and xs[1]:
        return xs[0] - xs[1] * math.floor(xs[0] / xs[1])
    if name == "POWER" and n == 2:
        return _power(xs[0], xs[1])
    raise _Fail


class _Eval:
    """Cell values under a small grammar: arithmetic, comparisons, IF and aggregates.

    Formula cells are computed on demand and cached. A budget of cell reads bounds
    the work; once it is spent every further evaluation fails.
    """

    DEPTH = 48  # nested formula cells followed before giving up
    AREA = 4096  # larger ranges read only their occupied cells

    def __init__(self, cells: dict, fold: dict, budget: int = 400_000):
        self.cells = cells
        self.fold = fold
        self.budget = budget
        self.memo: dict[tuple[str, int, int], object] = {}
        self.trees: dict[tuple[str, int, int], object] = {}
        self.depth = 0
        self.cut = False  # the current evaluation hit the depth or budget limit
        self.reads: list | None = None  # values a copied formula reads directly

    def sheet(self, host: str, ref: Ref) -> str:
        if ref.sheet is None:
            return host
        name = self.fold.get(ref.sheet.casefold())
        if name is None:
            raise _Fail
        return name

    def tree(self, node: tuple[str, int, int]) -> tuple | None:
        hit = self.trees.get(node, False)
        if hit is False:
            sheet, r, c = node
            p = parse(self.cells[sheet][r, c], r, c)
            try:
                hit = _tree(p.items) if p.supported else None
            except (_Fail, IndexError, RecursionError):
                hit = None
            self.trees[node] = hit
        return hit

    def cell(self, sheet: str, r: int, c: int) -> object:
        """Number, text, bool or None (blank); raises _Fail for an uncomputable formula."""
        self.budget -= 1
        if self.budget < 0:
            self.cut = True
            raise _Fail
        v = self.cells.get(sheet, {}).get((r, c))
        if not (isinstance(v, str) and v.startswith("=")):
            return v
        node = (sheet, r, c)
        if node in self.memo:
            hit = self.memo[node]
            if hit is _Fail:
                raise _Fail
            return hit
        if self.depth >= self.DEPTH:
            self.cut = True  # a shallower path may still compute it, so cache nothing
            raise _Fail
        self.memo[node] = _Fail  # also guards against cycles
        self.depth += 1
        try:
            t = self.tree(node)
            out = self.run(t, sheet, 0, 0) if t is not None else None
            if t is None or isinstance(out, list):
                raise _Fail
        except (_Fail, ArithmeticError, ValueError, RecursionError):
            if self.cut:
                del self.memo[node]
            raise _Fail from None
        finally:
            self.depth -= 1
        self.memo[node] = out
        return out

    def value(self, node: tuple[str, int, int]) -> object:
        """Computed value of one cell, or _Fail."""
        self.cut = False
        try:
            return self.cell(*node)
        except _Fail:
            return _Fail

    def copied(self, rep: tuple[str, int, int], at: tuple[int, int]) -> object:
        """Value the formula at rep would compute if copied to at (same sheet), or _Fail."""
        t = self.tree(rep)
        if t is None:
            return _Fail
        self.cut = False
        self.reads = []
        try:
            out = self.run(t, rep[0], at[0] - rep[1], at[1] - rep[2])
        except (_Fail, ArithmeticError, ValueError, RecursionError):
            return _Fail
        return _Fail if isinstance(out, list) else out

    def area(self, host: str, ref: Ref, *, subtotal=False) -> list:
        sheet = self.sheet(host, ref)
        if not ref.in_bounds():
            raise _Fail
        cells = self.cells.get(sheet, {})
        if ref.area <= self.AREA:
            positions = (
                (r, c) for r in range(ref.r1, ref.r2 + 1) for c in range(ref.c1, ref.c2 + 1)
            )
        else:
            self.budget -= len(cells)
            if self.budget < 0:
                self.cut = True
                raise _Fail
            positions = ((r, c) for r, c in sorted(cells) if ref.contains(r, c))
        result = []
        for r, c in positions:
            if subtotal:
                v = cells.get((r, c))
                if (
                    isinstance(v, str)
                    and v.startswith("=")
                    and "SUBTOTAL" in parse(v, r, c).functions
                ):
                    continue
            result.append(self.cell(sheet, r, c))
        return result

    def run(self, t: tuple, host: str, dr: int, dc: int) -> object:
        """Evaluate a tree as if its formula were copied by (dr, dc)."""
        kind = t[0]
        if kind in ("num", "str"):
            return t[1]
        if kind == "blank":
            return None
        if kind == "ref":
            ref = t[1].shifted(dr, dc) if dr or dc else t[1]
            if ref.area > 1:
                out = self.area(host, ref)
            elif not ref.in_bounds():
                raise _Fail
            else:
                out = self.cell(self.sheet(host, ref), ref.r1, ref.c1)
            if self.depth == 0 and self.reads is not None:
                self.reads.extend(out if isinstance(out, list) else (out,))
            return out
        if kind == "neg":
            return -_scalar(self.run(t[1], host, dr, dc))
        if kind == "bin":
            op = t[1]
            a, b = self.run(t[2], host, dr, dc), self.run(t[3], host, dr, dc)
            if isinstance(a, list) or isinstance(b, list) or op == "&":
                raise _Fail
            if op in _COMPARE:
                if isinstance(a, str) and isinstance(b, str) and op in ("=", "<>"):
                    return float((a.casefold() == b.casefold()) == (op == "="))
                return float(_COMPARE[op](_scalar(a), _scalar(b)))
            x, y = _scalar(a), _scalar(b)
            if op == "+":
                return x + y
            if op == "-":
                return x - y
            if op == "*":
                return x * y
            if op == "/":
                if y == 0:
                    raise _Fail
                return x / y
            return _power(x, y)
        if kind == "call":
            name, args = t[1], t[2]
            if name == "SUBTOTAL" and len(args) >= 2:
                # The static workbook view cannot distinguish manually hidden rows.
                inner = _SUBTOTAL.get(_scalar(self.run(args[0], host, dr, dc)))
                if inner is None or any(a[0] != "ref" for a in args[1:]):
                    raise _Fail
                ranges = [self.area(host, a[1].shifted(dr, dc), subtotal=True) for a in args[1:]]
                if self.depth == 0 and self.reads is not None:
                    self.reads.extend(v for area in ranges for v in area)
                return _call(inner, ranges)
            if name == "IF" and 2 <= len(args) <= 3:
                test = self.run(args[0], host, dr, dc)
                if isinstance(test, (list, str)):
                    raise _Fail
                if _scalar(test):
                    return self.run(args[1], host, dr, dc)
                return self.run(args[2], host, dr, dc) if len(args) == 3 else 0.0
            return _call(name, [self.run(a, host, dr, dc) for a in args])
        raise _Fail


# --- shared index and output -----------------------------------------------------------------


def _precision(x: float) -> tuple[float, int]:
    """(rounding tolerance, decimals) of a stored number: it may be a rounded copy."""
    for d in range(10):
        if abs(x - round(x, d)) <= 1e-9 * max(1.0, abs(x)):
            break
    return max(0.5 * 10.0**-d, 1e-9 * abs(x)) + 1e-12, d


def _digits(x: float) -> int:
    """Significant digits, ignoring leading and trailing zeros."""
    return len(f"{abs(x):.10g}".split("e")[0].replace(".", "").strip("0"))


def _agrees(x: float, y: float) -> bool:
    """y equals x to the precision x was stored with; rounding counts only for detailed x."""
    tol, _ = _precision(x)
    gap = abs(x - y)
    return gap <= 1e-9 * max(1.0, abs(x)) or (gap <= tol + 1e-9 * abs(y) and abs(x) >= 100 * tol)


def _squash(n: float, scale: float = 1.0) -> float:
    return n / (abs(n) + scale)


class _Index:
    def __init__(self, book: Book):
        self.cells: dict[str, dict[tuple[int, int], object]] = {}
        self.fold: dict[str, str] = {}
        for (sheet, addr), v in book.items():
            if v is None:
                continue
            cells = self.cells.get(sheet)
            if cells is None:
                cells = self.cells[sheet] = {}
                self.fold.setdefault(sheet.casefold(), sheet)
            cells[split_address(addr.upper())] = v
        self.parsed: dict[tuple[str, int, int], Parsed] = {}
        # (sheet, column) -> sorted rows and (sheet, row) -> sorted columns
        self.in_col: dict[tuple[str, int], list[int]] = defaultdict(list)
        self.in_row: dict[tuple[str, int], list[int]] = defaultdict(list)
        self.num_col: dict[tuple[str, int], list[int]] = defaultdict(list)
        self.num_row: dict[tuple[str, int], list[int]] = defaultdict(list)
        for sheet, cells in self.cells.items():
            for (r, c), v in sorted(cells.items()):
                if isinstance(v, str) and v.startswith("="):
                    self.parsed[sheet, r, c] = parse(v, r, c)
                    self.in_col[sheet, c].append(r)
                    self.in_row[sheet, r].append(c)
                elif _num(v) and not isinstance(v, bool):
                    self.num_col[sheet, c].append(r)
                    self.num_row[sheet, r].append(c)
        self.ev = _Eval(self.cells, self.fold)
        # Top to bottom, so running chains rarely nest deeply.
        for node in sorted(self.parsed):
            self.ev.value(node)

    def value(self, sheet: str | None, r: int, c: int) -> object:
        return self.cells.get(sheet, {}).get((r, c)) if sheet is not None else None

    def number(self, sheet: str, r: int, c: int) -> float | None:
        v = self.value(sheet, r, c)
        return float(v) if _num(v) and not isinstance(v, bool) else None

    def target(self, host: str, ref: Ref) -> str | None:
        return host if ref.sheet is None else self.fold.get(ref.sheet.casefold())


class _Out:
    def __init__(self, nodes: Iterable[tuple[str, int, int]]):
        self.values = {n: [0.0] * len(NAMES) for n in nodes}
        self.notes: dict[tuple, dict[str, str]] = defaultdict(dict)

    def emit(self, node: tuple, name: str, value: float, note: str = "") -> None:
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


# --- a fixed number equals a formula from its row or column computed here ---------------------

LINE_SHAPES = 3  # most common formula shapes tried per line
LINE_NUMBERS = 256  # fixed numbers per line and shape, nearest to its formulas first
LINE_PEERS = 2  # exact matches elsewhere on the line before a rounded match counts
ROUNDED_WEIGHT = 0.5  # a rounded match is weaker evidence than an exact one


def _copy_only(p: Parsed) -> bool:
    """A single reference, alone or plus a whole number (a counter): it computes nothing."""
    items = [i for i in p.items if not (i.kind == "op" and i.value == "u+")]
    refs = [i for i in items if i.kind == "ref"]
    if len(refs) != 1 or refs[0].ref.area != 1:
        return False
    rest = [i for i in items if i.kind != "ref"]
    if not rest:
        return True
    if len(rest) != 2:
        return False
    ops = [i for i in rest if i.kind == "op"]
    nums = [i for i in rest if i.kind == "num"]
    return (
        len(ops) == 1
        and len(nums) == 1
        and ops[0].value in ("+", "-")
        and float(nums[0].num).is_integer()
        and (items[0].kind == "ref" or ops[0].value == "+")
    )


class _Lines:
    """The common formulas of each row and column computed at that line's fixed numbers."""

    def __init__(self, ix: _Index):
        self.ix = ix
        self.memo: dict[tuple[str, bool, int], dict] = {}

    def at(self, sheet: str, vertical: bool, k: int) -> dict:
        """(r, c) -> [(copies, rep, exact)] for numbers matching a shape; "#" -> exact counts."""
        key = (sheet, vertical, k)
        hit = self.memo.get(key)
        if hit is None:
            hit = self.memo[key] = self._compute(sheet, vertical, k)
        return hit

    def _compute(self, sheet: str, vertical: bool, k: int) -> dict:
        ix = self.ix
        line = ix.in_col.get((sheet, k), ()) if vertical else ix.in_row.get((sheet, k), ())
        numbers = ix.num_col.get((sheet, k), ()) if vertical else ix.num_row.get((sheet, k), ())
        found: dict = defaultdict(list)
        exact: dict = {}
        if not line or not numbers:
            return found
        shapes: dict[str, list] = defaultdict(list)
        for q in line:
            f = (sheet, q, k) if vertical else (sheet, k, q)
            shapes[ix.parsed[f].template].append(q)
        for qs in sorted(shapes.values(), key=len, reverse=True)[:LINE_SHAPES]:
            rep = (sheet, qs[0], k) if vertical else (sheet, k, qs[0])
            p = ix.parsed[rep]
            if not p.supported or not p.refs or _copy_only(p):
                continue

            def gap(u: int, qs: list = qs) -> int:
                i = bisect_left(qs, u)
                return min(abs(u - qs[j]) for j in (i - 1, i) if 0 <= j < len(qs))

            hits = 0
            for u in sorted(numbers, key=gap)[:LINE_NUMBERS]:
                r, c = (u, k) if vertical else (k, u)
                x = ix.number(sheet, r, c)
                y = self._copy(rep, p, r, c)
                if y is None or x == 0:
                    continue
                tol, _ = _precision(x)
                if _agrees(x, y):
                    hits += 1
                    found[r, c].append((len(qs), rep, True))
                elif abs(x - y) <= tol + 1e-9 * abs(y):
                    found[r, c].append((len(qs), rep, False))
            exact[rep] = hits
        found["#"] = exact
        return found

    def _copy(self, rep: tuple[str, int, int], p: Parsed, r: int, c: int) -> float | None:
        """What the formula at rep computes when copied to (r, c), if that means anything."""
        ix = self.ix
        sheet = rep[0]
        moved = [ref.shifted(r - rep[1], c - rep[2]) for ref in p.refs]
        if any(not ref.in_bounds() or (ref.sheet is None and ref.contains(r, c)) for ref in moved):
            return None
        if any(
            ref.area == 1 and ix.value(ix.target(sheet, ref), ref.r1, ref.c1) is None
            for ref in moved
        ):
            return None  # a misaligned copy reading blanks
        y = ix.ev.copied(rep, (r, c))
        if y is _Fail or not _num(y):
            return None
        reads = [float(v) for v in ix.ev.reads if _num(v) and not isinstance(v, bool)]
        if sum(v != 0 for v in reads) < 2 and not p.numbers:
            return None
        if any(v == y for v in reads if v):
            return None  # passes one input through
        return float(y)


def _line_formula(ix: _Index, out: _Out, node: tuple[str, int, int], x: float, lines: _Lines):
    sheet, r, c = node
    if x == 0:
        return  # zeros match too many formulas by accident
    for vertical in (True, False):
        line = lines.at(sheet, vertical, c if vertical else r)
        where = "column" if vertical else "row"
        for n, rep, exact in line.get((r, c), ()):
            text = ix.parsed[rep].text
            if exact:
                out.emit(
                    node,
                    "numeric_line_formula",
                    min(1.0, _digits(x) / 3) * (0.5 + 0.5 * _squash(n, 2)),
                    f"fixed number {x:g} equals {text} from {address(rep[1], rep[2])} copied "
                    f"here ({n} such formula{'s' if n > 1 else ''} in its {where})",
                )
                continue
            others = line["#"].get(rep, 0)
            if others >= LINE_PEERS:
                out.emit(
                    node,
                    "numeric_line_formula",
                    ROUNDED_WEIGHT * _squash(others, LINE_PEERS),
                    f"fixed number {x:g} is {text} from {address(rep[1], rep[2])} copied here "
                    f"and rounded; {others} other fixed numbers in its {where} match it exactly",
                )


# --- a fixed number equals what a formula elsewhere computes --------------------------------

RESULT_DIGITS = 3  # significant digits a number needs before a match means anything


class _Results:
    """Computed formula values, searchable at any number of decimals."""

    MAX_MATCHES = 64

    def __init__(self, ix: _Index):
        self.ix = ix
        self.pass_through = {}
        self.values: list[tuple[float, tuple[str, int, int]]] = []
        for node, p in ix.parsed.items():
            y = ix.ev.memo.get(node)
            if y is _Fail or not _num(y) or isinstance(y, bool) or y == 0:
                continue
            if p.supported and not _copy_only(p):
                self.values.append((float(y), node))
        self.by: dict[int, dict[float, list]] = {}

    def find(self, x: float, target: tuple[str, int, int]) -> list[tuple[str, int, int]]:
        _, d = _precision(x)
        table = self.by.get(d)
        if table is None:
            table = self.by[d] = defaultdict(list)
            for y, node in self.values:
                table[round(y, d)].append(node)
            for matches in table.values():
                if len(matches) > self.MAX_MATCHES:
                    matches.sort()
        matches = table.get(round(x, d), ())
        if len(matches) > self.MAX_MATCHES:
            # A common result can occur thousands of times. Search a bounded window
            # around the target's sheet and row instead of rescanning every copy.
            pos = bisect_left(matches, target)
            lo = min(max(0, pos - self.MAX_MATCHES // 2), len(matches) - self.MAX_MATCHES)
            matches = matches[lo : lo + self.MAX_MATCHES]
        return [n for n in matches if _agrees(x, self.ix.ev.memo[n])]

    def passes(self, node: tuple[str, int, int]) -> bool:
        """The formula only passes one of its inputs through (a lone SUM term, MAX, IF)."""
        if node not in self.pass_through:
            self.pass_through[node] = self._passes(node)
        return self.pass_through[node]

    def _passes(self, node: tuple[str, int, int]) -> bool:
        y = self.ix.ev.copied(node, node[1:])
        if y is _Fail:
            return True
        reads = [float(v) for v in self.ix.ev.reads if _num(v) and not isinstance(v, bool)]
        return sum(v != 0 for v in reads) < 2 or any(v == y for v in reads if v)


def _formula_result(ix: _Index, out: _Out, node, x: float, results: _Results) -> None:
    if x == 0 or _digits(x) < RESULT_DIGITS:
        return
    sheet, r, c = node
    found = []
    for f in results.find(x, node):
        if any(ix.target(f[0], ref) == sheet and ref.contains(r, c) for ref in ix.parsed[f].refs):
            continue  # the formula reads this number
        if not results.passes(f):
            found.append(f)
    if not found:
        return
    f = min(found, key=lambda n: (n[0] != sheet, abs(n[1] - r) + abs(n[2] - c)))
    where = address(f[1], f[2]) if f[0] == sheet else f"{f[0]}!{address(f[1], f[2])}"
    out.emit(
        node,
        "numeric_formula_result",
        min(1.0, (_digits(x) - 1) / 4),
        f"fixed number {x:g} equals the result of {ix.parsed[f].text} in {where}",
    )


def signals(
    book: Book, keys: Iterable[Key]
) -> dict[Key, tuple[tuple[float, ...], tuple[str, ...]]]:
    """Numeric evidence for each requested cell, in NAMES order with plain-English notes.

    Every requested key is returned; cells without evidence get zeros. Keys may name
    blank cells or sheets absent from the book.
    """
    wanted: dict[tuple[str, int, int], list[Key]] = defaultdict(list)
    for key in keys:
        sheet, addr = key
        wanted[sheet, *split_address(addr.upper())].append(key)
    if not wanted:
        return {}
    out = _Out(wanted)
    if book:
        ix = _Index(book)
        results = _Results(ix)
        lines = _Lines(ix)
        for node in sorted(wanted):
            x = ix.number(*node)
            if x is not None:
                _line_formula(ix, out, node, x, lines)
                _formula_result(ix, out, node, x, results)
    result = {}
    for node, same in wanted.items():
        notes = out.notes.get(node, {})
        row = (tuple(out.values[node]), tuple(notes[name] for name in NAMES if name in notes))
        result.update(dict.fromkeys(same, row))
    return result
