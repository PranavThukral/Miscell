"""Static formula parsing: tokens, A1 references and relative (R1C1-style) templates.

Formulas are only parsed, never evaluated. Tokenizing uses openpyxl's Tokenizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from openpyxl.formula import Tokenizer
from openpyxl.formula.tokenizer import Token
from openpyxl.formula.translate import Translator

MAX_ROW = 1_048_576
MAX_COL = 16_384

_CELL = re.compile(r"^(\$?)([A-Za-z]{1,3})(\$?)(\d{1,7})$")
_COL = re.compile(r"^(\$?)([A-Za-z]{1,3})$")
_ROW = re.compile(r"^(\$?)(\d{1,7})$")

# Functions whose references cannot be resolved statically.
DYNAMIC_FUNCTIONS = frozenset({"INDIRECT", "OFFSET"})


def col_index(letters: str) -> int:
    n = 0
    for ch in letters.upper():
        n = n * 26 + ord(ch) - 64
    return n


def col_letters(index: int) -> str:
    out = ""
    while index > 0:
        index, rem = divmod(index - 1, 26)
        out = chr(65 + rem) + out
    return out


def split_address(addr: str) -> tuple[int, int]:
    """'B12' -> (row 12, col 2). Raises ValueError for anything else."""
    m = _CELL.match(addr)
    if not m:
        raise ValueError(f"not a cell address: {addr!r}")
    return int(m.group(4)), col_index(m.group(2))


def address(row: int, col: int) -> str:
    return f"{col_letters(col)}{row}"


def quote_sheet(name: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", name) and not _CELL.match(name):
        return name
    return "'" + name.replace("'", "''") + "'"


@dataclass(frozen=True)
class Ref:
    """A rectangular reference. ``sheet`` is None for the host sheet."""

    sheet: str | None
    r1: int
    c1: int
    r2: int
    c2: int
    abs_r1: bool = False
    abs_c1: bool = False
    abs_r2: bool = False
    abs_c2: bool = False

    @property
    def area(self) -> int:
        return (self.r2 - self.r1 + 1) * (self.c2 - self.c1 + 1)

    @property
    def flags(self) -> tuple[bool, bool, bool, bool]:
        return (self.abs_r1, self.abs_c1, self.abs_r2, self.abs_c2)

    def contains(self, row: int, col: int) -> bool:
        return self.r1 <= row <= self.r2 and self.c1 <= col <= self.c2

    def shifted(self, drow: int, dcol: int) -> Ref:
        """Move relative corners and normalize ranges that cross a fixed endpoint."""
        ar, ac, br, bc = self.flags
        r1 = self.r1 if ar else self.r1 + drow
        c1 = self.c1 if ac else self.c1 + dcol
        r2 = self.r2 if br else self.r2 + drow
        c2 = self.c2 if bc else self.c2 + dcol
        if r1 > r2:
            r1, r2, ar, br = r2, r1, br, ar
        if c1 > c2:
            c1, c2, ac, bc = c2, c1, bc, ac
        return Ref(self.sheet, r1, c1, r2, c2, ar, ac, br, bc)

    def in_bounds(self) -> bool:
        return 1 <= self.r1 and 1 <= self.c1 and self.r2 <= MAX_ROW and self.c2 <= MAX_COL

    def relative(self, row: int, col: int) -> str:
        """R1C1 key relative to the host cell; sheet names compare case-insensitively."""

        def part(v: int, absolute: bool, host: int, tag: str) -> str:
            return f"{tag}{v}" if absolute else f"{tag}[{v - host}]"

        corners = (
            part(self.r1, self.abs_r1, row, "R") + part(self.c1, self.abs_c1, col, "C"),
            part(self.r2, self.abs_r2, row, "R") + part(self.c2, self.abs_c2, col, "C"),
        )
        body = corners[0] if corners[0] == corners[1] and self.area == 1 else ":".join(corners)
        return (self.sheet.casefold() + "!" if self.sheet is not None else "") + body

    def to_a1(self) -> str:
        def corner(r: int, c: int, ar: bool, ac: bool) -> str:
            return f"{'$' if ac else ''}{col_letters(c)}{'$' if ar else ''}{r}"

        if not self.in_bounds():
            body = "#REF!"
        elif self.r1 == 1 and self.r2 == MAX_ROW:
            body = f"{'$' if self.abs_c1 else ''}{col_letters(self.c1)}:{'$' if self.abs_c2 else ''}{col_letters(self.c2)}"
        elif self.c1 == 1 and self.c2 == MAX_COL:
            body = f"{'$' if self.abs_r1 else ''}{self.r1}:{'$' if self.abs_r2 else ''}{self.r2}"
        else:
            body = corner(self.r1, self.c1, self.abs_r1, self.abs_c1)
            if self.area > 1:
                body += ":" + corner(self.r2, self.c2, self.abs_r2, self.abs_c2)
        return (quote_sheet(self.sheet) + "!" if self.sheet is not None else "") + body


@dataclass(frozen=True)
class Item:
    """One significant token. ``key`` drives structural (shape) comparison."""

    kind: str  # ref num str bool err func close op sep array
    value: str
    ref: Ref | None = None
    num: float | None = None

    @property
    def key(self) -> str:
        return self.kind if self.kind in ("ref", "num") else f"{self.kind}:{self.value}"


@dataclass(frozen=True)
class Parsed:
    text: str
    items: tuple[Item, ...]
    supported: bool
    problem: str  # why unsupported, "" when supported
    template: str  # copy-invariant relative form

    @property
    def refs(self) -> tuple[Ref, ...]:
        return tuple(i.ref for i in self.items if i.ref is not None)

    @property
    def functions(self) -> tuple[str, ...]:
        return tuple(i.value for i in self.items if i.kind == "func")

    @property
    def numbers(self) -> tuple[float, ...]:
        return tuple(i.num for i in self.items if i.num is not None)

    @property
    def errors(self) -> tuple[str, ...]:
        return tuple(i.value for i in self.items if i.kind == "err")


def parse_ref(text: str) -> tuple[Ref | None, str]:
    """Parse an operand like ``'My Sheet'!$A$1:B2``. Returns (ref, problem)."""
    sheet = None
    body = text
    if "!" in text:
        head, _, body = text.rpartition("!")
        if head.startswith("'") and head.endswith("'") and len(head) >= 2:
            sheet = head[1:-1].replace("''", "'")
        else:
            sheet = head
        if "[" in sheet or "]" in sheet:
            return None, f"external workbook reference {text}"
        if not head.startswith("'") and ":" in sheet:
            return None, f"3-D reference {text}"
        if not sheet:
            return None, f"malformed reference {text}"
    if "[" in body:
        return None, f"structured reference {text}"
    parts = body.split(":")
    if len(parts) > 2:
        return None, f"malformed reference {text}"
    cells = [_CELL.match(p) for p in parts]
    if all(cells):
        (a, b) = (cells[0], cells[-1])
        r1, c1 = int(a.group(4)), col_index(a.group(2))
        r2, c2 = int(b.group(4)), col_index(b.group(2))
        f = [a.group(3) == "$", a.group(1) == "$", b.group(3) == "$", b.group(1) == "$"]
    elif len(parts) == 2 and all(_COL.match(p) for p in parts):
        a, b = (_COL.match(p) for p in parts)
        r1, r2, c1, c2 = 1, MAX_ROW, col_index(a.group(2)), col_index(b.group(2))
        f = [True, a.group(1) == "$", True, b.group(1) == "$"]
    elif len(parts) == 2 and all(_ROW.match(p) for p in parts):
        a, b = (_ROW.match(p) for p in parts)
        r1, r2, c1, c2 = int(a.group(2)), int(b.group(2)), 1, MAX_COL
        f = [a.group(1) == "$", True, b.group(1) == "$", True]
    else:
        return None, f"named or unsupported reference {text}"
    if r1 > r2:
        r1, r2, f[0], f[2] = r2, r1, f[2], f[0]
    if c1 > c2:
        c1, c2, f[1], f[3] = c2, c1, f[3], f[1]
    ref = Ref(sheet, r1, c1, r2, c2, *f)
    if not ref.in_bounds() or r1 < 1 or c1 < 1:
        return None, f"out-of-range reference {text}"
    return ref, ""


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


@lru_cache(maxsize=65_536)
def _tokenize(text: str) -> tuple[tuple[Item, ...], str]:
    """Position-independent token items plus the first problem found ("" if none)."""
    try:
        tokens = Tokenizer(text).items
    except Exception as exc:  # noqa: BLE001 - malformed input must never abort extraction
        return (), f"cannot tokenize ({exc})"
    items: list[Item] = []
    problem = ""
    depth = 0
    for idx, tok in enumerate(tokens):
        if tok.type == Token.WSPACE:
            prev = tokens[idx - 1] if idx else None
            nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
            if (
                prev is not None
                and nxt is not None
                and (prev.type == Token.OPERAND or prev.subtype == Token.CLOSE)
                and (nxt.type == Token.OPERAND or nxt.subtype == Token.OPEN)
            ):
                problem = problem or "range intersection"
            continue
        if tok.type == Token.OPERAND:
            if tok.subtype == Token.RANGE:
                ref, why = parse_ref(tok.value)
                if ref is None:
                    problem = problem or why
                    items.append(Item("name", tok.value.upper()))
                else:
                    items.append(Item("ref", tok.value, ref=ref))
            elif tok.subtype == Token.NUMBER:
                num = _number(tok.value)
                items.append(Item("num", repr(num), num=num))
            elif tok.subtype == Token.TEXT:
                items.append(Item("str", tok.value))
            elif tok.subtype == Token.LOGICAL:
                items.append(Item("bool", tok.value.upper()))
            else:
                items.append(Item("err", tok.value.upper()))
        elif tok.type == Token.FUNC:
            if tok.subtype == Token.OPEN:
                depth += 1
                name = tok.value[:-1].upper()
                for prefix in ("_XLFN._XLWS.", "_XLFN.", "_XLWS."):
                    name = name.removeprefix(prefix)
                if ":" in name or "!" in name:
                    problem = problem or f"reference built by a function: {tok.value}"
                if name in DYNAMIC_FUNCTIONS:
                    problem = problem or f"dynamic reference function {name}"
                items.append(Item("func", name))
            else:
                depth -= 1
                items.append(Item("close", ")"))
        elif tok.type == Token.PAREN:
            depth += 1 if tok.subtype == Token.OPEN else -1
            items.append(Item("open" if tok.subtype == Token.OPEN else "close", tok.value))
        elif tok.type == Token.OP_PRE:
            items.append(Item("op", "u" + tok.value))
        elif tok.type in (Token.OP_IN, Token.OP_POST):
            items.append(Item("op", tok.value))
        elif tok.type == Token.SEP:
            items.append(Item("sep", tok.value))
        else:
            items.append(Item("array", tok.value))
        if depth < 0:
            problem = problem or "unbalanced parentheses"
    if depth != 0:
        problem = problem or "unbalanced parentheses"
    if not items:
        problem = problem or "empty formula"
    return tuple(items), problem


def parse(text: str, row: int, col: int) -> Parsed:
    """Parse a formula string (starting with '=') located at (row, col)."""
    items, problem = _tokenize(text)
    if items:
        template = "".join(
            i.ref.relative(row, col) if i.ref is not None else i.value for i in items
        )
    else:
        template = "!" + re.sub(r"\s+", "", text).upper()
    return Parsed(text, items, not problem, problem, template)


def translate(formula: str, origin: str, dest: str) -> str:
    """Render ``formula`` as if copied from ``origin`` to ``dest`` (text only)."""
    try:
        return Translator(formula, origin=origin).translate_formula(dest)
    except Exception:  # noqa: BLE001 - fall back to the neighbour's own text
        return formula
