"""In-memory spreadsheet corpus and single-fault mutation engine.

A Book maps (sheet name, uppercase A1 address) to a cell value. Empty cells are
absent and formulas are strings that start with "=". Nothing here touches disk.

    demo_books(seed)   -> {family slug: clean multi-sheet Book}
    mutate(book, seed) -> [Mutation], each a copy of the book with one fault
    fingerprint(book)  -> layout- and constant-invariant hash for group splits
"""

from __future__ import annotations

import hashlib
import math
import operator
import random
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Union

from openpyxl.formula.tokenizer import Token, Tokenizer, TokenizerError

Value = Union[str, int, float, bool]
Key = tuple[str, str]
Book = dict[Key, Value]

KINDS = ("operator", "range", "reference", "anchor", "constant", "cross_sheet", "missing")

__all__ = ["Book", "KINDS", "Mutation", "demo_books", "evaluate", "fingerprint", "mutate"]


# --------------------------------------------------------------------------- addresses

_ADDR = re.compile(r"^(\$?)([A-Za-z]{1,3})(\$?)(\d+)$")
_OPERAND = re.compile(
    r"^(?:(?P<sheet>'(?:[^']|'')+'|[^'!:]+)!)?"
    r"(?P<a>\$?[A-Za-z]{1,3}\$?\d+)(?::(?P<b>\$?[A-Za-z]{1,3}\$?\d+))?$"
)
_PLAIN_SHEET = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def _col_letters(n: int) -> str:
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _col_index(letters: str) -> int:
    n = 0
    for ch in letters.upper():
        n = n * 26 + ord(ch) - 64
    return n


def _a1(col: int, row: int) -> str:
    return f"{_col_letters(col)}{row}"


@dataclass(frozen=True)
class _Ref:
    col_abs: bool
    col: int
    row_abs: bool
    row: int

    def text(self) -> str:
        return f"{'$' * self.col_abs}{_col_letters(self.col)}{'$' * self.row_abs}{self.row}"


def _parse_ref(text: str) -> _Ref:
    m = _ADDR.match(text)
    return _Ref(bool(m.group(1)), _col_index(m.group(2)), bool(m.group(3)), int(m.group(4)))


def _addr_pos(addr: str) -> tuple[int, int]:
    r = _parse_ref(addr)
    return r.col, r.row


def _parse_operand(text: str) -> tuple[str | None, _Ref, _Ref | None] | None:
    """Split "'My Sheet'!$A$1:B2" into (raw sheet prefix, start, end)."""
    m = _OPERAND.match(text)
    if not m:
        return None
    b = m.group("b")
    return m.group("sheet"), _parse_ref(m.group("a")), _parse_ref(b) if b else None


def _unquote(sheet: str) -> str:
    return sheet[1:-1].replace("''", "'") if sheet.startswith("'") else sheet


def _quote(sheet: str) -> str:
    """Sheet name as written in a formula, quoted when Excel requires it."""
    if _PLAIN_SHEET.match(sheet) and not re.match(r"^[A-Za-z]{1,3}\d+$", sheet):
        return sheet
    return "'" + sheet.replace("'", "''") + "'"


def _operand_text(sheet: str | None, a: _Ref, b: _Ref | None) -> str:
    prefix = f"{sheet}!" if sheet else ""
    return prefix + a.text() + (":" + b.text() if b else "")


def _is_formula(v: object) -> bool:
    return isinstance(v, str) and len(v) > 1 and v.startswith("=")


def _sort_key(key: Key, order: dict[str, int]) -> tuple:
    col, row = _addr_pos(key[1])
    return order.get(key[0], 0), row, col


def _sheet_order(book: Book) -> dict[str, int]:
    order: dict[str, int] = {}
    for sheet, _ in book:
        order.setdefault(sheet, len(order))
    return order


def _tokens(formula: str) -> list[Token] | None:
    try:
        return Tokenizer(formula).items
    except (TokenizerError, IndexError, ValueError):
        return None


def _render(tokens: list[Token], i: int, value: str) -> str:
    return "=" + "".join(value if j == i else t.value for j, t in enumerate(tokens))


def _is_ref(t: Token) -> bool:
    return t.type == Token.OPERAND and t.subtype == Token.RANGE


# --------------------------------------------------------------------------- evaluator
# A small evaluator for the formula grammar used by the demo corpus. It labels
# "missing" faults with a realistic pasted value and marks silent faults.


class _EvalError(Exception):
    pass


class _Grid:
    def __init__(self, rows: list[list]):
        self.rows = rows

    def flat(self) -> list:
        return [v for row in self.rows for v in row]


def _nums(args: Iterable) -> list[float]:
    out = []
    for a in args:
        items = a.flat() if isinstance(a, _Grid) else [a]
        for v in items:
            if isinstance(v, (int, float)) and not (isinstance(a, _Grid) and isinstance(v, bool)):
                out.append(float(v))
    return out


def _excel_round(x: float, n: float = 0) -> float:
    if abs(n) > 300:
        raise _EvalError("unsupported rounding precision")
    f = 10.0 ** int(n)
    return math.copysign(math.floor(abs(x) * f + 0.5) / f, x)


def _matches(v: object, crit: object) -> bool:
    if isinstance(crit, str):
        m = re.match(r"^(>=|<=|<>|>|<|=)(.*)$", crit)
        if m:
            op, rhs = m.groups()
            try:
                rv, lv = float(rhs), v
                if not isinstance(lv, (int, float)):
                    return op == "<>"
            except ValueError:
                rv, lv = rhs.lower(), str(v).lower()
            return {
                "=": lv == rv,
                "<>": lv != rv,
                ">": lv > rv,
                "<": lv < rv,
                ">=": lv >= rv,
                "<=": lv <= rv,
            }[op]
        return isinstance(v, str) and v.lower() == crit.lower()
    return isinstance(v, (int, float)) and v == crit


def _lookup_exact(key: object, values: list) -> int:
    for i, v in enumerate(values):
        if v == key or (isinstance(v, str) and isinstance(key, str) and v.lower() == key.lower()):
            return i
    raise _EvalError("#N/A")


def _vlookup(key, grid: _Grid, col, approx=True):
    if approx:
        raise _EvalError("approximate VLOOKUP unsupported")
    return grid.rows[_lookup_exact(key, [r[0] for r in grid.rows])][int(col) - 1]


def _index(grid: _Grid, r, c=None):
    if c is None and len(grid.rows) == 1:
        return grid.rows[0][int(r) - 1]
    return grid.rows[int(r) - 1][int(c or 1) - 1]


def _match(key, grid: _Grid, kind=1):
    if kind != 0:
        raise _EvalError("approximate MATCH unsupported")
    return _lookup_exact(key, grid.flat()) + 1


def _average(*a):
    n = _nums(a)
    if not n:
        raise _EvalError("#DIV/0!")
    return sum(n) / len(n)


_FUNCS: dict[str, Callable] = {
    "SUM": lambda *a: sum(_nums(a)),
    "AVERAGE": _average,
    "MIN": lambda *a: min(_nums(a), default=0.0),
    "MAX": lambda *a: max(_nums(a), default=0.0),
    "COUNT": lambda *a: len(_nums(a)),
    "ROUND": _excel_round,
    "ABS": abs,
    "IF": lambda c, a=True, b=False: a if c else b,
    "AND": lambda *a: all(a),
    "OR": lambda *a: any(a),
    "NOT": lambda a: not a,
    "COUNTIF": lambda g, c: sum(_matches(v, c) for v in g.flat()),
    "SUMIF": lambda g, c, s=None: sum(
        _nums([sv for v, sv in zip(g.flat(), (s or g).flat()) if _matches(v, c)])
    ),
    "VLOOKUP": _vlookup,
    "INDEX": _index,
    "MATCH": _match,
}
_OPS = {
    "=": (1, operator.eq),
    "<>": (1, operator.ne),
    "<": (1, operator.lt),
    ">": (1, operator.gt),
    "<=": (1, operator.le),
    ">=": (1, operator.ge),
    "+": (2, operator.add),
    "-": (2, operator.sub),
    "*": (3, operator.mul),
    "/": (3, operator.truediv),
    "^": (4, math.pow),
}


class _Evaluator:
    def __init__(self, book: Book):
        self.book = book
        self.memo: dict[Key, Value] = {}
        self.active: set[Key] = set()

    def value(self, key: Key):
        v = self.book.get(key)
        if not _is_formula(v):
            return v
        if key in self.memo:
            return self.memo[key]
        if key in self.active:
            raise _EvalError("circular reference")
        self.active.add(key)
        try:
            result = self._formula(v, key[0])
        finally:
            self.active.discard(key)
        self.memo[key] = result
        return result

    def _scalar(self, sheet: str, addr: str):
        v = self.value((sheet, addr))
        return 0 if v is None else v

    def _grid(self, sheet: str, a: str, b: str) -> _Grid:
        (c1, r1), (c2, r2) = _addr_pos(a), _addr_pos(b)
        if (abs(c2 - c1) + 1) * (abs(r2 - r1) + 1) > 10000:
            raise _EvalError("range too large for the mutation helper")
        return _Grid(
            [
                [self.value((sheet, _a1(c, r))) for c in range(min(c1, c2), max(c1, c2) + 1)]
                for r in range(min(r1, r2), max(r1, r2) + 1)
            ]
        )

    def _formula(self, formula: str, sheet: str):
        tokens = _tokens(formula)
        if tokens is None:
            raise _EvalError("unparsable")
        # Parse the supported operators directly. Never compile workbook text as Python.
        tokens = [t for t in tokens if t.type != Token.WSPACE]
        pos = 0

        def atom():
            nonlocal pos
            t = tokens[pos]
            pos += 1
            if _is_ref(t):
                p = _parse_operand(t.value)
                if p is None:
                    raise _EvalError("unsupported reference")
                sh = _unquote(p[0]) if p[0] else sheet
                a = p[1].text().replace("$", "")
                if p[2]:
                    return self._grid(sh, a, p[2].text().replace("$", ""))
                return self._scalar(sh, a)
            if t.type == Token.OPERAND:
                if t.subtype == Token.NUMBER:
                    return float(t.value)
                if t.subtype == Token.TEXT:
                    return t.value[1:-1].replace('""', '"')
                if t.subtype == Token.LOGICAL:
                    return t.value.upper() == "TRUE"
            if t.type == Token.OP_PRE and t.value in ("+", "-"):
                return (1.0 if t.value == "+" else -1.0) * float(atom())
            if t.type in (Token.PAREN, Token.FUNC) and t.subtype == Token.OPEN:
                args = [expression()]
                while tokens[pos].type == Token.SEP and tokens[pos].subtype == Token.ARG:
                    pos += 1
                    args.append(expression())
                if tokens[pos].type != t.type or tokens[pos].subtype != Token.CLOSE:
                    raise _EvalError("unbalanced expression")
                pos += 1
                if t.type == Token.FUNC:
                    return _FUNCS[t.value[:-1].upper()](*args)
                if len(args) == 1:
                    return args[0]
            raise _EvalError("unsupported expression")

        def expression(minimum=1):
            nonlocal pos
            lhs = atom()
            while pos < len(tokens):
                t = tokens[pos]
                if t.type == Token.OP_POST and t.value == "%":
                    pos += 1
                    lhs = float(lhs) / 100
                    continue
                if t.type != Token.OP_IN or t.value not in _OPS:
                    break
                precedence, op = _OPS[t.value]
                if precedence < minimum:
                    break
                pos += 1
                rhs = expression(precedence + 1)
                if precedence > 1:
                    lhs, rhs = float(lhs), float(rhs)
                lhs = op(lhs, rhs)
            return lhs

        result = expression()
        if pos != len(tokens) or isinstance(result, _Grid):
            raise _EvalError("unsupported result")
        if isinstance(result, float) and not math.isfinite(result):
            raise _EvalError("nonfinite result")
        return result


def _clean_number(v):
    if isinstance(v, float) and not isinstance(v, bool):
        v = round(v, 10)
        return int(v) if v.is_integer() and abs(v) < 1e15 else v
    return v


_FAILED = object()


def _try_value(ev: _Evaluator, key: Key):
    try:
        return _clean_number(ev.value(key))
    except (
        _EvalError,
        ArithmeticError,
        TypeError,
        ValueError,
        LookupError,
        RecursionError,
        AttributeError,
    ):
        return _FAILED


def evaluate(book: Book, key: Key):
    """Value of one cell under the small built-in grammar, or None if unsupported."""
    v = _try_value(_Evaluator(book), key)
    return None if v is _FAILED else v


# --------------------------------------------------------------------------- fingerprint


def _clip(d: int) -> str:
    return str(d) if abs(d) <= 1 else ("+n" if d > 0 else "-n")


def _template(formula: str, col: int, row: int, exact: bool = False) -> str:
    """Formula shape relative to its cell: constants, sheet names and far offsets erased.

    With `exact`, absolute coordinates, constants and offsets are kept, so equal
    results mean the two cells could come from one fill."""
    tokens = _tokens(formula)
    if tokens is None:
        return "?" + formula.upper()
    out = []
    for t in tokens:
        if _is_ref(t):
            p = _parse_operand(t.value)
            if p is None:
                out.append("REF")
                continue
            local = p[0] is None
            ends = []
            for r in (p[1], p[2]):
                if r is None:
                    continue
                if exact:
                    c = f"${r.col}" if r.col_abs else f"C[{r.col - col}]"
                    w = f"${r.row}" if r.row_abs else f"R[{r.row - row}]"
                else:
                    c = "$C" if r.col_abs else (f"C[{_clip(r.col - col)}]" if local else "C")
                    w = "$R" if r.row_abs else (f"R[{_clip(r.row - row)}]" if local else "R")
                ends.append(c + w)
            out.append(
                (p[0] + "!" if exact and not local else "S!" if not local else "") + ":".join(ends)
            )
        elif exact and t.type == Token.OPERAND:
            out.append(t.value)
        elif t.type == Token.OPERAND and t.subtype == Token.NUMBER:
            out.append("N")
        elif t.type == Token.OPERAND and t.subtype == Token.TEXT:
            out.append("T")
        elif t.type != Token.WSPACE:
            out.append(t.value.upper())
    return "".join(out)


def fingerprint(book: Book) -> str:
    """Hash of the set of distinct relative formula templates in a book.

    Invariant to where blocks sit, how many rows repeat, constant values, data
    values and sheet names, so near-duplicate workbooks share one group.
    Books without formulas fall back to their set of text labels.
    """
    shapes = set()
    for (sheet, addr), v in book.items():
        if _is_formula(v):
            col, row = _addr_pos(addr)
            shapes.add(_template(v, col, row))
    if not shapes:
        shapes = {"label:" + v.strip().lower() for v in book.values() if isinstance(v, str)}
    return hashlib.sha256("\n".join(sorted(shapes)).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- mutation


@dataclass(frozen=True, eq=False)
class Mutation:
    book: Book  # independent copy with exactly one changed cell
    kind: str  # one of KINDS
    key: Key  # (sheet, address) of the changed cell
    before: Value
    after: Value
    detail: str  # short human description of the fault
    silent: bool | None  # cell value unchanged by the fault; None if not evaluable


_SWAP_OPS = {"+": "-", "-": "+", "*": "/", "/": "*", ">": "<", "<": ">", ">=": "<=", "<=": ">="}
_STRUCTURAL_FUNCS = {
    "VLOOKUP",
    "HLOOKUP",
    "INDEX",
    "MATCH",
    "XLOOKUP",
    "ROUND",
    "ROUNDUP",
    "ROUNDDOWN",
    "OFFSET",
    "CHOOSE",
    "LEFT",
    "RIGHT",
    "MID",
    "TEXT",
}


def _fmt_number(x: float) -> str:
    return format(x, ".12g").upper()


class _Context:
    def __init__(self, book: Book):
        self.book = book
        self.sheets = list(_sheet_order(book))
        self._templates: dict[Key, str | None] = {}

    def template(self, key: Key) -> str | None:
        if key not in self._templates:
            v = self.book.get(key)
            if _is_formula(v):
                col, row = _addr_pos(key[1])
                self._templates[key] = _template(v, col, row, exact=True)
            else:
                self._templates[key] = None
        return self._templates[key]

    def fill_offset(self, key: Key) -> tuple[int, int]:
        """How far this cell sits inside a filled run of identical relative formulas."""
        sheet, addr = key
        col, row = _addr_pos(addr)
        shape = self.template(key)
        r0 = row
        while r0 > 1 and self.template((sheet, _a1(col, r0 - 1))) == shape:
            r0 -= 1
        c0 = col
        while c0 > 1 and self.template((sheet, _a1(c0 - 1, row))) == shape:
            c0 -= 1
        return row - r0, col - c0

    def is_numeric_source(self, key: Key) -> bool:
        v = self.book.get(key)
        return v is not None and (not isinstance(v, str) or _is_formula(v))


def _candidates(ctx: _Context, key: Key, kinds: set[str], ev: _Evaluator):
    """Yield (kind, new value, detail) single-fault rewrites for one formula cell."""
    formula = ctx.book[key]

    if "missing" in kinds:
        v = _try_value(ev, key)
        if v is not _FAILED and v is not None and v != "":
            yield "missing", v, "formula replaced by its current value"

    tokens = _tokens(formula)
    if not tokens:
        return
    funcs: list[str] = []
    for i, t in enumerate(tokens):
        if t.type == Token.FUNC:
            if t.subtype == Token.OPEN:
                funcs.append(t.value[:-1].upper())
            elif funcs:
                funcs.pop()
            continue

        if t.type == Token.OP_IN and t.value in _SWAP_OPS and "operator" in kinds:
            new = _SWAP_OPS[t.value]
            yield "operator", _render(tokens, i, new), f"operator {t.value} -> {new}"

        elif t.type == Token.OPERAND and t.subtype == Token.NUMBER and "constant" in kinds:
            if funcs and funcs[-1] in _STRUCTURAL_FUNCS:
                continue
            x = float(t.value)
            options = [1.0] if x == 0 else [x * 10, x / 10]
            for y in options:
                new = _fmt_number(y)
                if new != t.value:
                    yield "constant", _render(tokens, i, new), f"constant {t.value} -> {new}"

        elif _is_ref(t):
            p = _parse_operand(t.value)
            if p is None:
                continue
            raw_sheet, a, b = p
            target = _unquote(raw_sheet) if raw_sheet else key[0]
            yield from _ref_candidates(ctx, key, tokens, i, raw_sheet, target, a, b, kinds)


def _ref_candidates(ctx, key, tokens, i, raw_sheet, target, a, b, kinds):
    sheet, _ = key
    old = tokens[i].value

    def emit(kind, new_sheet, na, nb, detail):
        if na.row < 1 or na.col < 1 or (nb and (nb.row < 1 or nb.col < 1)):
            return None
        text = _operand_text(new_sheet, na, nb)
        if text == old:
            return None
        return kind, _render(tokens, i, text), f"{detail}: {old} -> {text}"

    out = []
    anchored = a.col_abs or a.row_abs or (b is not None and (b.col_abs or b.row_abs))

    if "reference" in kinds and b is None and not anchored and target == sheet:
        for dc, dr in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            na = _Ref(False, a.col + dc, False, a.row + dr)
            dest = (target, _a1(na.col, na.row)) if na.row >= 1 and na.col >= 1 else None
            if dest and dest != key and ctx.is_numeric_source(dest):
                out.append(emit("reference", raw_sheet, na, None, "reference shifted"))

    if "range" in kinds and b is not None:
        lo_r, hi_r = sorted((a.row, b.row))
        lo_c, hi_c = sorted((a.col, b.col))
        if hi_r - lo_r >= 2:
            out.append(
                emit(
                    "range",
                    raw_sheet,
                    a,
                    _Ref(b.col_abs, b.col, b.row_abs, b.row - 1),
                    "range omits last row",
                )
            )
            out.append(
                emit(
                    "range",
                    raw_sheet,
                    _Ref(a.col_abs, a.col, a.row_abs, a.row + 1),
                    b,
                    "range omits first row",
                )
            )
        if hi_c - lo_c >= 2:
            out.append(
                emit(
                    "range",
                    raw_sheet,
                    a,
                    _Ref(b.col_abs, b.col - 1, b.row_abs, b.row),
                    "range omits last column",
                )
            )

    if "anchor" in kinds and anchored:
        dr, dc = ctx.fill_offset(key)

        def drift(r: _Ref) -> _Ref:
            return _Ref(False, r.col + dc * r.col_abs, False, r.row + dr * r.row_abs)

        ends = [a] + ([b] if b else [])
        dr *= any(r.row_abs for r in ends)
        dc *= any(r.col_abs for r in ends)
        label = "anchor dropped" if (dr, dc) == (0, 0) else f"anchor dropped, fill drift {dr},{dc}"
        out.append(emit("anchor", raw_sheet, drift(a), drift(b) if b else None, label))

    if "cross_sheet" in kinds and raw_sheet is not None and target != sheet:
        out.append(emit("cross_sheet", None, a, b, "sheet prefix dropped"))
        for other in ctx.sheets:
            if other not in (target, sheet) and (other, _a1(a.col, a.row)) in ctx.book:
                out.append(emit("cross_sheet", _quote(other), a, b, "wrong sheet"))

    for c in out:
        if c is not None:
            yield c


def mutate(
    book: Book, seed: int = 17, per_kind: int = 2, kinds: Iterable[str] = KINDS
) -> list[Mutation]:
    """Return up to `per_kind` single-fault copies of `book` for each fault kind.

    Kinds with no applicable formula are skipped, so any Book in the shared
    format is accepted. The input is never modified. Choices depend only on
    the book contents and `seed`.
    """
    requested = set(kinds)
    kinds = tuple(k for k in KINDS if k in requested)
    ctx = _Context(book)
    ev = _Evaluator(book)
    order = _sheet_order(book)
    formulas = sorted(
        (k for k, v in book.items() if _is_formula(v)), key=lambda k: _sort_key(k, order)
    )

    pool: dict[str, dict[Key, list[tuple[Value, str]]]] = {k: {} for k in kinds}
    for key in formulas:
        for kind, new, detail in _candidates(ctx, key, set(kinds), ev):
            if new == book[key] or (isinstance(new, str) and _tokens(new) is None):
                continue
            pool[kind].setdefault(key, []).append((new, detail))

    out = []
    for kind in kinds:
        rng = random.Random(f"cellf:{seed}:{kind}:{len(formulas)}")
        keys = list(pool[kind])
        rng.shuffle(keys)
        for key in keys[:per_kind]:
            new, detail = rng.choice(pool[kind][key])
            changed = dict(book)
            changed[key] = new
            before, after = _try_value(ev, key), _try_value(_Evaluator(changed), key)
            silent = None if _FAILED in (before, after) else before == after
            out.append(Mutation(changed, kind, key, book[key], new, detail, silent))
    return out


# --------------------------------------------------------------------------- demo corpus


class _W:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.book: Book = {}

    def put(self, sheet: str, col: int, row: int, value) -> None:
        if value is not None and value != "":
            self.book[(sheet, _a1(col, row))] = value

    def row(self, sheet: str, row: int, col: int, values: list) -> None:
        for i, v in enumerate(values):
            self.put(sheet, col + i, row, v)

    def top(self, sheet: str, title: str) -> int:
        """Header row: either row 1, or row 3 under a title."""
        if self.rng.random() < 0.5:
            return 1
        self.put(sheet, 1, 1, title)
        return 3

    def money(self, lo: float, hi: float) -> float:
        return round(self.rng.uniform(lo, hi), 2)


_PEOPLE = [
    "Avery",
    "Blake",
    "Casey",
    "Devon",
    "Emery",
    "Finley",
    "Gray",
    "Harper",
    "Indy",
    "Jordan",
    "Kai",
    "Logan",
    "Morgan",
    "Noel",
    "Oakley",
    "Parker",
    "Quinn",
    "Reese",
    "Sage",
    "Taylor",
    "Uma",
    "Vic",
    "Wren",
    "Yael",
    "Zion",
    "Rowan",
    "Ellis",
    "Arden",
]


def _sales_ledger(w: _W) -> Book:
    s, sm = w.rng.choice(["Orders", "Sales", "Ledger"]), "Summary"
    top, n = w.top(s, "Sales ledger"), w.rng.randint(14, 24)
    w.row(s, top, 1, ["Date", "Region", "Qty", "Unit price", "Amount", "Tax"])
    regions = ["North", "South", "East", "West"]
    r0, r1 = top + 1, top + n
    for r in range(r0, r1 + 1):
        w.row(
            s,
            r,
            1,
            [
                45000 + w.rng.randint(0, 364),
                w.rng.choice(regions),
                w.rng.randint(1, 40),
                w.money(5, 120),
                f"=C{r}*D{r}",
                f"=E{r}*{sm}!$B$1",
            ],
        )
    t = r1 + 1
    w.row(s, t, 4, ["Total", f"=SUM(E{r0}:E{r1})", f"=SUM(F{r0}:F{r1})"])
    w.row(sm, 1, 1, ["Tax rate", w.rng.choice([0.05, 0.08, 0.1, 0.2])])
    w.row(sm, 3, 1, ["Total amount", f"=SUM({s}!E{r0}:E{r1})"])
    w.row(sm, 4, 1, ["Total tax", f"={s}!F{t}"])
    w.row(sm, 6, 1, ["Region", "Amount"])
    for i, reg in enumerate(regions):
        r = 7 + i
        w.row(sm, r, 1, [reg, f"=SUMIF({s}!$B${r0}:$B${r1},A{r},{s}!$E${r0}:$E${r1})"])
    w.row(sm, 11, 1, ["Check", "=SUM(B7:B10)-B3"])
    return w.book


def _payroll(w: _W) -> Book:
    s, tx = w.rng.choice(["Payroll", "Pay Run"]), "Tax Rates"
    q = _quote(tx)
    top, n = w.top(s, "Fortnightly payroll"), w.rng.randint(10, 20)
    w.row(s, top, 1, ["Employee", "Hours", "Rate", "Base", "Overtime", "Gross", "Tax", "Net"])
    r0, r1 = top + 1, top + n
    for i, r in enumerate(range(r0, r1 + 1)):
        w.row(
            s,
            r,
            1,
            [
                _PEOPLE[i],
                w.rng.choice([32, 38, 40, 40, 44, 46, 50]),
                w.money(18, 55),
                f"=MIN(B{r},40)*C{r}",
                f"=MAX(0,B{r}-40)*C{r}*1.5",
                f"=D{r}+E{r}",
                f"=F{r}*{q}!$B$1",
                f"=F{r}-G{r}",
            ],
        )
    t = r1 + 1
    w.put(s, 1, t, "Totals")
    for c in range(2, 9):
        if c != 3:
            L = _col_letters(c)
            w.put(s, c, t, f"=SUM({L}{r0}:{L}{r1})")
    w.row(tx, 1, 1, ["Flat rate", w.rng.choice([0.15, 0.2, 0.25])])
    w.row(tx, 2, 1, ["Overtime threshold", 40])
    return w.book


def _budget_variance(w: _W) -> Book:
    s, th = "Budget FY24", w.rng.choice(["Thresholds", "Settings"])
    top, n = w.top(s, "Department budget"), w.rng.randint(10, 18)
    w.row(s, top, 1, ["Category", "Budget", "Actual", "Variance", "Var %", "Flag"])
    cats = [
        "Salaries",
        "Rent",
        "Travel",
        "Software",
        "Hardware",
        "Training",
        "Legal",
        "Audit",
        "Marketing",
        "Events",
        "Utilities",
        "Insurance",
        "Cleaning",
        "Postage",
        "Telecoms",
        "Catering",
        "Recruiting",
        "Consulting",
    ]
    r0, r1 = top + 1, top + n
    for i, r in enumerate(range(r0, r1 + 1)):
        b = w.rng.randint(5, 80) * 500
        w.row(
            s,
            r,
            1,
            [
                cats[i],
                b,
                round(b * w.rng.uniform(0.8, 1.25)),
                f"=C{r}-B{r}",
                f"=IF(B{r}=0,0,D{r}/B{r})",
                f'=IF(ABS(E{r})>{th}!$B$1,"Review","OK")',
            ],
        )
    t = r1 + 1
    w.row(
        s,
        t,
        1,
        [
            "Total",
            f"=SUM(B{r0}:B{r1})",
            f"=SUM(C{r0}:C{r1})",
            f"=C{t}-B{t}",
            f"=IF(B{t}=0,0,D{t}/B{t})",
        ],
    )
    w.row(th, 1, 1, ["Review above", 0.1])
    return w.book


def _loan_amortization(w: _W) -> Book:
    inp, s = "Inputs", w.rng.choice(["Schedule", "Amortisation"])
    n = w.rng.randint(12, 24)
    w.row(inp, 1, 1, ["Principal", w.rng.randint(10, 60) * 1000])
    w.row(inp, 2, 1, ["Annual rate", w.rng.choice([0.045, 0.06, 0.075, 0.09])])
    w.row(inp, 3, 1, ["Months", n])
    w.row(inp, 4, 1, ["Payment", "=B1*(B2/12)/(1-(1+B2/12)^-B3)"])
    top = w.top(s, "Loan schedule")
    w.row(s, top, 1, ["Period", "Opening", "Interest", "Payment", "Principal", "Closing"])
    r0 = top + 1
    for k in range(n):
        r = r0 + k
        w.row(
            s,
            r,
            1,
            [
                k + 1,
                f"={inp}!$B$1" if k == 0 else f"=F{r - 1}",
                f"=B{r}*{inp}!$B$2/12",
                f"={inp}!$B$4",
                f"=D{r}-C{r}",
                f"=B{r}-E{r}",
            ],
        )
    t = r0 + n
    w.row(
        s,
        t,
        2,
        ["Total", f"=SUM(C{r0}:C{t - 1})", f"=SUM(D{r0}:D{t - 1})", f"=SUM(E{r0}:E{t - 1})"],
    )
    return w.book


def _inventory(w: _W) -> Book:
    s, cfg = w.rng.choice(["Stock", "Inventory"]), "Lists"
    top, n = w.top(s, "Warehouse stock"), w.rng.randint(14, 26)
    w.row(
        s,
        top,
        1,
        ["SKU", "Item", "On hand", "Reorder at", "Unit cost", "Value", "Reorder", "Shortfall"],
    )
    r0, r1 = top + 1, top + n
    for k, r in enumerate(range(r0, r1 + 1)):
        w.row(
            s,
            r,
            1,
            [
                f"SKU-{1000 + 7 * k}",
                f"Part {chr(65 + k % 26)}{k}",
                w.rng.randint(0, 90),
                w.rng.choice([10, 15, 20, 25]),
                w.money(0.5, 40),
                f"=C{r}*E{r}",
                f'=IF(C{r}<D{r},"Yes","No")',
                f"=MAX(0,D{r}-C{r})",
            ],
        )
    t = r1 + 1
    w.row(
        s,
        t,
        5,
        ["Totals", f"=SUM(F{r0}:F{r1})", f'=COUNTIF(G{r0}:G{r1},"Yes")', f"=SUM(H{r0}:H{r1})"],
    )
    w.row(cfg, 1, 1, ["Warehouse", w.rng.choice(["Leeds", "Derby", "Hull"])])
    w.row(cfg, 2, 1, ["Stock value", f"={s}!F{t}"])
    return w.book


def _grade_book(w: _W) -> Book:
    s, wt = w.rng.choice(["Scores", "Marks"]), "Weights"
    top, n = w.top(s, "Module results"), w.rng.randint(15, 28)
    w.row(s, top, 1, ["Student", "Quiz", "Essay", "Lab", "Exam", "Average", "Weighted", "Grade"])
    r0, r1 = top + 1, top + n
    for k, r in enumerate(range(r0, r1 + 1)):
        w.row(
            s,
            r,
            1,
            [_PEOPLE[k]]
            + [w.rng.randint(45, 100) for _ in range(4)]
            + [
                f"=AVERAGE(B{r}:E{r})",
                f"=B{r}*{wt}!$B$1+C{r}*{wt}!$B$2+D{r}*{wt}!$B$3+E{r}*{wt}!$B$4",
                f'=IF(G{r}>=85,"A",IF(G{r}>=70,"B",IF(G{r}>=55,"C","F")))',
            ],
        )
    t = r1 + 1
    w.put(s, 1, t, "Class average")
    for c in range(2, 8):
        L = _col_letters(c)
        w.put(s, c, t, f"=AVERAGE({L}{r0}:{L}{r1})")
    for i, (name, v) in enumerate([("Quiz", 0.1), ("Essay", 0.3), ("Lab", 0.2), ("Exam", 0.4)]):
        w.row(wt, i + 1, 1, [name, v])
    w.row(wt, 5, 1, ["Sum", "=SUM(B1:B4)"])
    return w.book


def _monthly_pnl(w: _W) -> Book:
    s, plan = "P&L", "Plan"
    q = _quote(s)
    m = w.rng.randint(6, 12)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    tc = 2 + m
    T = _col_letters(tc)
    labels = ["Revenue", "COGS", "Gross profit", "Opex", "EBITDA", "Margin"]
    w.row(s, 1, 1, ["Line"] + months[:m] + ["Total"])
    for i, lab in enumerate(labels):
        w.put(s, 1, i + 2, lab)
    for c in range(2, tc):
        L = _col_letters(c)
        rev = w.rng.randint(80, 160) * 100
        w.put(s, c, 2, rev)
        w.put(s, c, 3, round(rev * w.rng.uniform(0.4, 0.6)))
        w.put(s, c, 4, f"={L}2-{L}3")
        w.put(s, c, 5, w.rng.randint(15, 40) * 100)
        w.put(s, c, 6, f"={L}4-{L}5")
        w.put(s, c, 7, f"=IF({L}2=0,0,{L}6/{L}2)")
    last = _col_letters(tc - 1)
    for r in range(2, 7):
        w.put(s, tc, r, f"=SUM(B{r}:{last}{r})")
    w.put(s, tc, 7, f"=IF({T}2=0,0,{T}6/{T}2)")
    w.row(plan, 1, 1, ["Line", "Plan", "Actual", "Gap"])
    for i, lab in enumerate(labels[:5]):
        r = i + 2
        w.row(
            plan, r, 1, [lab, w.rng.randint(60, 180) * 100 * m // 6, f"={q}!{T}{r}", f"=C{r}-B{r}"]
        )
    return w.book


def _cash_flow(w: _W) -> Book:
    s, op = "Cash Book", "Opening"
    q = _quote(s)
    top, n = w.top(s, "Petty cash"), w.rng.randint(15, 30)
    w.row(s, top, 1, ["Date", "Description", "In", "Out", "Balance"])
    r0, r1 = top + 1, top + n
    for k, r in enumerate(range(r0, r1 + 1)):
        inflow = w.rng.random() < 0.35
        w.row(
            s,
            r,
            1,
            [
                45200 + k,
                w.rng.choice(
                    ["Float", "Stationery", "Taxi", "Milk", "Refund", "Courier", "Repairs"]
                ),
                w.money(20, 200) if inflow else 0,
                0 if inflow else w.money(2, 60),
                f"={op}!$B$1+C{r}-D{r}" if k == 0 else f"=E{r - 1}+C{r}-D{r}",
            ],
        )
    t = r1 + 1
    w.row(s, t, 2, ["Totals", f"=SUM(C{r0}:C{r1})", f"=SUM(D{r0}:D{r1})", f"={op}!$B$1+C{t}-D{t}"])
    w.row(op, 1, 1, ["Opening balance", w.money(100, 500)])
    w.row(op, 2, 1, ["Closing per book", f"={q}!E{r1}"])
    w.row(op, 3, 1, ["Difference", f"=B2-{q}!E{t}"])
    return w.book


def _invoice(w: _W) -> Book:
    s, pl = "Invoice", "Price List"
    q = _quote(pl)
    k = w.rng.randint(10, 16)
    for i in range(k):
        w.row(pl, i + 2, 1, [f"P{100 + i}", f"Product {i}", w.money(3, 250)])
    w.row(pl, 1, 1, ["Code", "Description", "Price"])
    tbl = f"{q}!$A$2:$C${k + 1}"
    w.row(s, 1, 1, ["INVOICE"])
    w.row(s, 2, 1, ["Customer", w.rng.choice(["Acme Ltd", "Brightside", "Corvid & Co"])])
    w.row(s, 3, 1, ["Number", w.rng.randint(1000, 9999)])
    top = 5 + w.rng.randint(0, 2)
    w.row(s, top, 1, ["Code", "Description", "Qty", "Price", "Line total"])
    lines = w.rng.randint(8, 14)
    r0, r1 = top + 1, top + lines
    for r in range(r0, r1 + 1):
        w.row(
            s,
            r,
            1,
            [
                f"P{100 + w.rng.randrange(k)}",
                f"=VLOOKUP(A{r},{tbl},2,FALSE)",
                w.rng.randint(1, 12),
                f"=VLOOKUP(A{r},{tbl},3,FALSE)",
                f"=C{r}*D{r}",
            ],
        )
    a = r1 + 2
    w.row(s, a, 4, ["Subtotal", f"=SUM(E{r0}:E{r1})"])
    w.row(s, a + 1, 4, ["Discount", f"=IF(E{a}>1000,E{a}*0.05,0)"])
    w.row(s, a + 2, 4, ["Tax", f"=(E{a}-E{a + 1})*0.1"])
    w.row(s, a + 3, 4, ["Total due", f"=E{a}-E{a + 1}+E{a + 2}"])
    return w.book


def _timesheet(w: _W) -> Book:
    s, rt = w.rng.choice(["Week", "Timesheet"]), "Rates"
    top, n = w.top(s, "Weekly hours"), w.rng.randint(10, 20)
    w.row(s, top, 1, ["Name", "Mon", "Tue", "Wed", "Thu", "Fri", "Total", "Overtime", "Pay"])
    r0, r1 = top + 1, top + n
    for k, r in enumerate(range(r0, r1 + 1)):
        w.row(
            s,
            r,
            1,
            [_PEOPLE[-1 - k]]
            + [w.rng.choice([0, 6, 7.5, 8, 8, 9, 10]) for _ in range(5)]
            + [
                f"=SUM(B{r}:F{r})",
                f"=MAX(0,G{r}-{rt}!$B$2)",
                f"=G{r}*{rt}!$B$1+H{r}*{rt}!$B$1*0.5",
            ],
        )
    t = r1 + 1
    w.put(s, 1, t, "Total")
    for c in range(2, 10):
        L = _col_letters(c)
        w.put(s, c, t, f"=SUM({L}{r0}:{L}{r1})")
    w.row(rt, 1, 1, ["Hourly rate", w.money(15, 30)])
    w.row(rt, 2, 1, ["Standard week", 37.5])
    return w.book


def _fx_conversion(w: _W) -> Book:
    s, rt = w.rng.choice(["Transactions", "Expenses"]), "FX Rates"
    q = _quote(rt)
    codes = ["EUR", "GBP", "JPY", "CAD", "AUD"]
    w.row(rt, 1, 1, ["Currency", "To USD"])
    for i, (c, v) in enumerate(zip(codes, [1.08, 1.27, 0.0067, 0.73, 0.66])):
        w.row(rt, i + 2, 1, [c, v])
    w.row(rt, 8, 1, ["Fee rate", 0.015])
    top, n = w.top(s, "Card spend"), w.rng.randint(14, 24)
    w.row(s, top, 1, ["Date", "Currency", "Amount", "Rate", "USD", "Fee"])
    r0, r1 = top + 1, top + n
    for k, r in enumerate(range(r0, r1 + 1)):
        cur = w.rng.choice(codes)
        w.row(
            s,
            r,
            1,
            [
                45300 + k,
                cur,
                w.rng.randint(2000, 90000) if cur == "JPY" else w.money(5, 600),
                f"=INDEX({q}!$B$2:$B$6,MATCH(B{r},{q}!$A$2:$A$6,0))",
                f"=C{r}*D{r}",
                f"=ROUND(E{r}*{q}!$B$8,2)",
            ],
        )
    w.row(s, r1 + 1, 4, ["Total", f"=SUM(E{r0}:E{r1})", f"=SUM(F{r0}:F{r1})"])
    return w.book


def _sales_commission(w: _W) -> Book:
    s, tiers = w.rng.choice(["Reps", "Commission"]), "Tiers"
    top, n = w.top(s, "Annual commission"), w.rng.randint(10, 18)
    w.row(s, top, 1, ["Rep", "Q1", "Q2", "Q3", "Q4", "Annual", "Commission", "Bonus", "Payout"])
    r0, r1 = top + 1, top + n
    for k, r in enumerate(range(r0, r1 + 1)):
        w.row(
            s,
            r,
            1,
            [_PEOPLE[k + 3]]
            + [w.rng.randint(20, 90) * 1000 for _ in range(4)]
            + [
                f"=SUM(B{r}:E{r})",
                f"=IF(F{r}>{tiers}!$B$1,F{r}*{tiers}!$B$2,F{r}*{tiers}!$B$3)",
                f"=IF(F{r}>={tiers}!$B$4,500,0)",
                f"=G{r}+H{r}",
            ],
        )
    t = r1 + 1
    w.put(s, 1, t, "Team")
    for c in range(2, 10):
        L = _col_letters(c)
        w.put(s, c, t, f"=SUM({L}{r0}:{L}{r1})")
    for i, (lab, v) in enumerate(
        [("Tier threshold", 200000), ("High rate", 0.06), ("Base rate", 0.04), ("Bonus at", 300000)]
    ):
        w.row(tiers, i + 1, 1, [lab, v])
    return w.book


def _depreciation(w: _W) -> Book:
    s, sm = "Assets", w.rng.choice(["Summary", "Register"])
    years = 5
    n = w.rng.randint(8, 14)
    w.row(
        s,
        1,
        1,
        ["Asset", "Cost", "Salvage", "Life", "Annual"] + [f"Y{y + 1}" for y in range(years)],
    )
    for k in range(n):
        r = k + 2
        cost = w.rng.randint(2, 50) * 1000
        w.row(
            s,
            r,
            1,
            [
                f"Asset {k + 1}",
                cost,
                round(cost * w.rng.choice([0, 0.1, 0.2])),
                w.rng.choice([5, 8, 10]),
                f"=(B{r}-C{r})/D{r}",
                f"=B{r}-$E{r}",
            ],
        )
        for y in range(1, years):
            w.put(s, 6 + y, r, f"={_col_letters(5 + y)}{r}-$E{r}")
    t = n + 2
    w.put(s, 1, t, "Total")
    for c in [2, 3, 5] + list(range(6, 6 + years)):
        L = _col_letters(c)
        w.put(s, c, t, f"=SUM({L}2:{L}{n + 1})")
    w.row(sm, 1, 1, ["Annual charge", f"={s}!E{t}"])
    w.row(sm, 2, 1, ["Net book value Y1", f"={s}!F{t}"])
    w.row(sm, 3, 1, ["Accumulated by Y5", f"={s}!B{t}-{s}!J{t}"])
    return w.book


def _kpi_tracker(w: _W) -> Book:
    s, tg = w.rng.choice(["Metrics", "Weekly KPIs"]), "Targets"
    q = _quote(s)
    n = w.rng.randint(14, 26)
    w.row(
        s,
        1,
        1,
        ["Week", "Signups", "Active", "Churned", "Growth", "Cumulative", "Retention", "3wk avg"],
    )
    signups = w.rng.randint(80, 200)
    for k in range(n):
        r = k + 2
        signups = max(10, signups + w.rng.randint(-25, 35))
        w.row(
            s,
            r,
            1,
            [
                k + 1,
                signups,
                w.rng.randint(400, 900),
                w.rng.randint(5, 40),
                "n/a" if k == 0 else f"=IF(B{r - 1}=0,0,(B{r}-B{r - 1})/B{r - 1})",
                f"=SUM($B$2:B{r})",
                f"=1-D{r}/C{r}",
                "n/a" if k < 2 else f"=AVERAGE(B{r - 2}:B{r})",
            ],
        )
    last = n + 1
    w.row(tg, 1, 1, ["Metric", "Target", "Latest", "Met"])
    w.row(
        tg,
        2,
        1,
        [
            "Cumulative signups",
            w.rng.randint(15, 25) * 100,
            f"={q}!F{last}",
            '=IF(C2>=B2,"Yes","No")',
        ],
    )
    w.row(tg, 3, 1, ["Retention", 0.95, f"={q}!G{last}", '=IF(C3>=B3,"Yes","No")'])
    return w.book


def _project_tracker(w: _W) -> Book:
    s, cal = w.rng.choice(["Tasks", "Plan"]), "Calendar"
    top, n = w.top(s, "Project plan"), w.rng.randint(12, 22)
    w.row(s, top, 1, ["Task", "Owner", "Start", "Days", "End", "Done %", "Days left", "Status"])
    r0, r1 = top + 1, top + n
    for k, r in enumerate(range(r0, r1 + 1)):
        w.row(
            s,
            r,
            1,
            [
                f"Task {k + 1}",
                w.rng.choice(_PEOPLE[:6]),
                f"={cal}!$B$1" if k == 0 else f"=E{r - 1}+1",
                w.rng.randint(1, 10),
                f"=C{r}+D{r}-1",
                w.rng.choice([0, 0.25, 0.5, 0.75, 1]),
                f"=ROUND(D{r}*(1-F{r}),0)",
                f'=IF(F{r}=1,"Done",IF(E{r}<{cal}!$B$2,"Late","On track"))',
            ],
        )
    t = r1 + 1
    w.row(
        s, t, 3, ["Total", f"=SUM(D{r0}:D{r1})", "", f"=AVERAGE(F{r0}:F{r1})", f"=SUM(G{r0}:G{r1})"]
    )
    w.row(cal, 1, 1, ["Kick-off", 45400 + w.rng.randint(0, 60)])
    w.row(cal, 2, 1, ["Today", f"=B1+{w.rng.randint(20, 60)}"])
    return w.book


_FAMILIES: dict[str, Callable[[_W], Book]] = {
    "sales_ledger": _sales_ledger,
    "payroll": _payroll,
    "budget_variance": _budget_variance,
    "loan_amortization": _loan_amortization,
    "inventory": _inventory,
    "grade_book": _grade_book,
    "monthly_pnl": _monthly_pnl,
    "cash_flow": _cash_flow,
    "invoice": _invoice,
    "timesheet": _timesheet,
    "fx_conversion": _fx_conversion,
    "sales_commission": _sales_commission,
    "depreciation": _depreciation,
    "kpi_tracker": _kpi_tracker,
    "project_tracker": _project_tracker,
}


def demo_books(seed: int = 17) -> dict[str, Book]:
    """One clean workbook per family. Data, sizes, title rows and sheet names
    vary with `seed`; each family's formula structure (and fingerprint) does not."""
    return {
        name: build(_W(random.Random(f"cellf:{seed}:{name}"))) for name, build in _FAMILIES.items()
    }
