"""Weakly labelled corruption pairs for training on unlabelled real workbooks.

``examples(book, seed)`` corrupts up to SITES supported formulas, each in its own
copy, and returns ``(kind, values, target)`` rows with EXTENDED_NAMES values:

- the corrupted cell, target 1, ``kind`` naming the change: hardcode,
  reference, range, operator, anchor or constant;
- the same cell in the original book, kind "control", target 0;
- up to HARD cells near it in the corrupted copy, kind "control", target 0: a
  copy of the formula beside it (or another adjacent formula) and a literal
  number the formula reads.

Labels are weak. A control assumes that the original formula, its neighbour and
its literal input are correct. Inputs sitting between two copies of one formula
are never used, since they may be pasted values. No other cell is labelled, and
a book without a usable formula returns no rows. A corruption whose features
equal its control's is replaced by another kind and finally by a hardcode,
which always changes them.

Formulas are tokenized, never evaluated. A hardcoded value is the sum of a SUM
range holding only literal numbers, or one +, -, *, / between two literal
operands, sometimes perturbed like a stale paste. Any other formula gets a
typed number on the scale of its literal inputs.

Books with more than SMALL cells are not extracted whole. Each site is extracted
from a patch: a box around it and each labelled cell, their rows and columns
out to STRIP cells, the cells read by the formula, its corruptions, the
labelled cells and their neighbours' formulas shifted onto them, a halo around
the ends of ranges a labelled formula reads, up to COPIES far copies of the
nearby templates and one cell per sheet so references resolve. Far formulas
inside ranges over SUM_AREA cells are stand-in zeros. Features that need
distant cells are approximate there. Dependents stop at the patch edge, at
stand-ins and at other sheets, template counts can miss copies of rarer
templates, bottom_edge misses column gaps longer than STRIP and ranges larger
than EXPAND_LIMIT cells contribute at most BIG_CAP precedents.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache, partial

from openpyxl.formula import Tokenizer
from openpyxl.formula.tokenizer import Token

from miscell.features import EXPAND_LIMIT, WINDOW, extract
from miscell.formulas import MAX_COL, MAX_ROW, Parsed, Ref, col_index, col_letters, parse, parse_ref

Key = tuple[str, str]
Example = tuple[str, tuple[float, ...], int]

SMALL = 400  # books up to this many cells are extracted whole (exact, and no slower than a patch)
SAMPLE = 24  # formulas inspected when choosing sites, up to 4x when few are usable
SITES = 2
HARD = 2
BOX = WINDOW + 2  # around the site: covers the windows of neighbours two cells away
STRIP = 64  # reach along each labelled cell's row and column
HALO = WINDOW + 1  # around both ends of a range read by a labelled formula
INPUT_AREA = 64  # literal inputs are looked for in ranges up to this size
SUM_AREA = 256  # largest range whose literal sum a feature compares, kept verbatim
BIG_CAP = 257  # occupied cells copied from a larger range, enough to saturate precedents
BIG_SCAN = 4 * EXPAND_LIMIT  # positions probed in such a range while looking for them
PATCH_CAP = 20_000  # range contents stop once a patch holds this many cells
COPIES = 65  # cells per relevant template, enough to saturate template counts
TEMPLATES = 6  # relevant templates searched for far copies, most frequent nearby first
COPY_SCAN = 512  # formulas parsed per template while looking for copies
WEIGHTS = {
    "hardcode": 4.0,
    "reference": 3.0,
    "range": 3.0,
    "operator": 1.5,
    "anchor": 1.0,
    "constant": 1.0,
}

_SWAP = {"+": "-", "-": "+", "*": "/", "/": "*"}
# Numeric arguments that select a column, digit count or position, not an amount.
_STRUCTURAL = frozenset(
    {
        "VLOOKUP",
        "HLOOKUP",
        "INDEX",
        "MATCH",
        "XLOOKUP",
        "OFFSET",
        "CHOOSE",
        "ROUND",
        "ROUNDUP",
        "ROUNDDOWN",
        "LEFT",
        "RIGHT",
        "MID",
        "TEXT",
        "DATE",
        "WEEKDAY",
    }
)
_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_CELLISH = re.compile(r"\$?[A-Za-z]{1,3}\$?\d+")


@lru_cache(maxsize=4096)
def _letters(col: int) -> str:
    return col_letters(col)


@lru_cache(maxsize=4096)
def _column(letters: str) -> int:
    return col_index(letters)


def _addr(r: int, c: int) -> str:
    return f"{_letters(c)}{r}"


def _split(addr: str) -> tuple[int, int] | None:
    """'B12' -> (12, 2) without a regex; None for anything else."""
    digits = addr.lstrip(_UPPER)
    if not digits or len(digits) == len(addr) or not (digits.isascii() and digits.isdigit()):
        return None
    return int(digits), _column(addr[: len(addr) - len(digits)])


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_formula(v: object) -> bool:
    return isinstance(v, str) and len(v) > 1 and v[0] == "="


def _clean(v: float) -> int | float | None:
    if not math.isfinite(v):
        return None
    v = float(f"{v:.12g}")
    return int(v) if v.is_integer() and abs(v) < 2**53 else v


def _typed(v: float) -> int | float | None:
    return _clean(round(v) if abs(v) >= 100 else round(v, 2))


def _step(r: int, c: int, vertical: bool, d: int) -> tuple[int, int]:
    return (r + d, c) if vertical else (r, c + d)


@dataclass
class _Site:
    key: Key
    row: int
    col: int
    parsed: Parsed
    vertical: bool | None  # axis of the copies beside it, None when it has none
    hard: list[Key]
    weight: float


class _Book:
    """Lookups into a Book by position, with formulas parsed on demand."""

    def __init__(self, book: dict):
        self.book = book
        self.formulas: list[Key] = []  # sorted, so choices do not depend on insertion order
        self.anchors: dict[str, Key] = {}  # first cell of each sheet, a non-formula where possible
        anchors = self.anchors
        for key, v in book.items():
            if isinstance(v, str) and v[:1] == "=" and len(v) > 1:
                self.formulas.append(key)
            elif (first := anchors.get(key[0])) is None or key < first:
                anchors[key[0]] = key
        self.formulas.sort()
        for key in self.formulas:
            anchors.setdefault(key[0], key)
        self.sheets: dict[str, str] = {}
        for sheet in self.anchors:
            self.sheets.setdefault(sheet.casefold(), sheet)
        self._parsed: dict[tuple[str, int, int], Parsed | None] = {}
        self._shapes: dict[str, dict[str, list[Key]]] = {}

    def value(self, sheet: str, r: int, c: int) -> object:
        return self.book.get((sheet, _addr(r, c))) if r >= 1 and c >= 1 else None

    def parsed(self, sheet: str, r: int, c: int) -> Parsed | None:
        pos = (sheet, r, c)
        if pos not in self._parsed:
            v = self.value(sheet, r, c)
            self._parsed[pos] = parse(v, r, c) if _is_formula(v) else None
        return self._parsed[pos]

    def template(self, sheet: str, r: int, c: int) -> str | None:
        p = self.parsed(sheet, r, c)
        return p.template if p is not None else None

    def resolve(self, host: str, ref: Ref) -> str | None:
        return host if ref.sheet is None else self.sheets.get(ref.sheet.casefold())

    # ------------------------------------------------------------------ sites

    def sites(self, rng: random.Random) -> list[_Site]:
        pool = self.formulas
        found: list[_Site] = []
        for i, key in enumerate(rng.sample(pool, min(4 * SAMPLE, len(pool)))):
            if i >= SAMPLE and len(found) >= SITES:
                break
            if (site := self._site(key, rng)) is not None:
                found.append(site)
        chosen: list[_Site] = []
        while found and len(chosen) < SITES:
            seen = {s.parsed.template for s in chosen}
            weights = [s.weight * (0.25 if s.parsed.template in seen else 1.0) for s in found]
            chosen.append(found.pop(rng.choices(range(len(found)), weights)[0]))
        return chosen

    def _site(self, key: Key, rng: random.Random) -> _Site | None:
        sheet, addr = key
        pos = _split(addr)
        if pos is None:
            return None
        r, c = pos
        p = self.parsed(sheet, r, c)
        # Skip formulas that are already broken, so the control label is plausible.
        if p is None or not p.supported or p.errors:
            return None
        for ref in p.refs:
            target = self.resolve(sheet, ref)
            if target is None or (target == sheet and ref.contains(r, c)):
                return None
        tpl = p.template
        near = {
            v: [d for d in (-1, 1) if self.template(sheet, *_step(r, c, v, d)) == tpl]
            for v in (True, False)
        }
        vertical = max((True, False), key=lambda v: len(near[v]))
        copies = len(near[vertical])
        if not copies:
            vertical = None
        sides = near[vertical] if copies else []
        rng.shuffle(sides)
        neighbours = [_step(r, c, vertical, d) for d in sides]
        around = [_step(r, c, v, d) for v in (True, False) for d in (-1, 1)]
        neighbours += [
            q for q in around if q not in neighbours and _is_formula(self.value(sheet, *q))
        ]
        numbers = [
            q for q in around if _is_number(self.value(sheet, *q)) and not self._hole(sheet, *q)
        ]
        ranked = neighbours[:1] + self._inputs(sheet, r, c, p)[:1] + neighbours[1:] + numbers
        hard = list(dict.fromkeys((sheet, _addr(*q)) for q in ranked))[:HARD]
        weight = (1.0, 2.0, 3.0)[copies] * (1.0 if p.refs else 0.5)
        return _Site(key, r, c, p, vertical, hard, weight)

    def _inputs(self, sheet: str, r: int, c: int, p: Parsed) -> list[tuple[int, int]]:
        """Literal numbers on the sheet that the formula reads, nearest first."""
        found = set()
        for ref in p.refs:
            if self.resolve(sheet, ref) == sheet and ref.area <= INPUT_AREA:
                for i in range(ref.r1, ref.r2 + 1):
                    for j in range(ref.c1, ref.c2 + 1):
                        if _is_number(self.value(sheet, i, j)) and not self._hole(sheet, i, j):
                            found.add((i, j))
        return sorted(found, key=lambda q: (abs(q[0] - r) + abs(q[1] - c), q))

    def _hole(self, sheet: str, r: int, c: int) -> bool:
        """Between two copies of one formula, so possibly a pasted value rather than an input."""
        for v in (True, False):
            before = self.template(sheet, *_step(r, c, v, -1))
            if before is not None and before == self.template(sheet, *_step(r, c, v, 1)):
                return True
        return False

    # -------------------------------------------------------------- mutations

    def mutants(self, site: _Site, rng: random.Random, avoid: set[str]) -> list[tuple[str, object]]:
        """Corruptions to try in order: one or two kinds, then a hardcode."""
        options = self._options(site)
        options["hardcode"] = [(1.0, self._hardcode(site, rng))]
        kinds = [k for k in WEIGHTS if options.get(k)]
        out: list[tuple[str, object]] = []
        while kinds and len(out) < 2:
            pool = [k for k in kinds if k not in avoid] or kinds
            if out:
                pool = [k for k in pool if k != "hardcode"] or ["hardcode"]
            kind = rng.choices(pool, [WEIGHTS[k] for k in pool])[0]
            kinds.remove(kind)
            value = self._valid(site, options[kind], rng)
            if value is not None:
                out.append((kind, value))
            if kind == "hardcode":
                return out
        return out + [("hardcode", options["hardcode"][0][1])]

    def _valid(self, site: _Site, options: list[tuple[float, object]], rng: random.Random):
        """A weighted random option that still parses as a supported, different formula."""
        # Weighted order without replacement: larger log(u) / weight comes first.
        order = sorted(options, key=lambda o: math.log(1.0 - rng.random()) / o[0], reverse=True)
        for _, value in order[:4]:
            if not callable(value):
                return value
            text = value()
            q = parse(text, site.row, site.col)
            if q.supported and q.template != site.parsed.template:
                return text
        return None

    def _options(self, site: _Site) -> dict[str, list[tuple[float, object]]]:
        """Single-token rewrites by kind. Each renders its formula text when called."""
        tokens = Tokenizer(site.parsed.text).items

        def render(i: int, text: str) -> str:
            return "=" + "".join(text if j == i else t.value for j, t in enumerate(tokens))

        out: dict[str, list[tuple[float, object]]] = defaultdict(list)
        funcs: list[str] = []
        for i, t in enumerate(tokens):
            if t.type == Token.FUNC:
                if t.subtype == Token.OPEN:
                    funcs.append(t.value[:-1].upper())
                elif funcs:
                    funcs.pop()
            elif t.type == Token.OP_IN and t.value in _SWAP:
                out["operator"].append((1.0, partial(render, i, _SWAP[t.value])))
            elif t.type == Token.OPERAND and t.subtype == Token.NUMBER:
                if funcs and funcs[-1] in _STRUCTURAL:
                    continue
                try:
                    x = float(t.value)
                except ValueError:
                    continue
                for y in (1.0,) if x == 0 else (x * 10, x / 10):
                    out["constant"].append((1.0, partial(render, i, format(y, ".12g").upper())))
            elif t.type == Token.OPERAND and t.subtype == Token.RANGE:
                ref, _ = parse_ref(t.value)
                if ref is not None:
                    for kind, weight, new in self._ref_options(site, ref):
                        out[kind].append((weight, partial(render, i, new.to_a1())))
        return out

    def _ref_options(self, site: _Site, ref: Ref) -> list[tuple[str, float, Ref]]:
        r, c = site.row, site.col
        target = self.resolve(site.key[0], ref)
        if (
            target is None
            or (ref.r1 == 1 and ref.r2 == MAX_ROW)
            or (ref.c1 == 1 and ref.c2 == MAX_COL)
        ):
            return []

        def edit(dr1=0, dc1=0, dr2=0, dc2=0) -> Ref:
            return Ref(
                ref.sheet, ref.r1 + dr1, ref.c1 + dc1, ref.r2 + dr2, ref.c2 + dc2, *ref.flags
            )

        moves: list[tuple[str, float, Ref]] = []
        if ref.area == 1:
            # Off by one row or column, more often onto a filled cell.
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                new = edit(dr, dc, dr, dc)
                filled = self.value(target, new.r1, new.c1) is not None
                moves.append(("reference", 3.0 if filled else 1.0, new))
        else:
            # Drop the last or first line, take one more, or slide the whole range.
            for tall in (True, False):
                if (ref.r2 > ref.r1) if tall else (ref.c2 > ref.c1):
                    for weight, lo, hi in (
                        (3.0, 0, -1),
                        (2.0, 1, 0),
                        (2.0, 0, 1),
                        (1.0, 1, 1),
                        (1.0, -1, -1),
                    ):
                        new = edit(lo, 0, hi, 0) if tall else edit(0, lo, 0, hi)
                        if new.area >= 2:
                            moves.append(("range", weight, new))
        if site.vertical is not None:
            # Drop the $ that the fill relied on, as if the formula had been copied without it.
            v = site.vertical
            if (ref.abs_r1 or ref.abs_r2) if v else (ref.abs_c1 or ref.abs_c2):
                k = self._offset(site)
                if k:
                    if v:
                        new = Ref(
                            ref.sheet,
                            ref.r1 + k * ref.abs_r1,
                            ref.c1,
                            ref.r2 + k * ref.abs_r2,
                            ref.c2,
                            False,
                            ref.abs_c1,
                            False,
                            ref.abs_c2,
                        )
                    else:
                        new = Ref(
                            ref.sheet,
                            ref.r1,
                            ref.c1 + k * ref.abs_c1,
                            ref.r2,
                            ref.c2 + k * ref.abs_c2,
                            ref.abs_r1,
                            False,
                            ref.abs_r2,
                            False,
                        )
                    moves.append(("anchor", 1.0, new))
        same = target == site.key[0]
        return [
            m
            for m in moves
            if m[2].r1 <= m[2].r2
            and m[2].c1 <= m[2].c2
            and m[2].in_bounds()
            and not (same and m[2].contains(r, c))
        ]

    def _offset(self, site: _Site) -> int:
        """Copies of the site's template before it along its axis, up to STRIP."""
        sheet, tpl, k = site.key[0], site.parsed.template, 0
        while (
            k < STRIP
            and self.template(sheet, *_step(site.row, site.col, site.vertical, -k - 1)) == tpl
        ):
            k += 1
        return k

    def _hardcode(self, site: _Site, rng: random.Random) -> int | float:
        exact = self._literal(site)
        if exact is not None:
            if rng.random() < 0.75:
                v = _clean(exact)
            else:
                v = _typed(exact * (1 + rng.choice((-1, 1)) * rng.uniform(0.01, 0.25)))
            if v is not None:
                return v
        scale = self._scale(site)
        v = _typed(scale * rng.uniform(0.5, 1.5)) if scale else None
        return v if v is not None else rng.randint(1, 1000)

    def _literal(self, site: _Site) -> float | None:
        """Value of a SUM over literal numbers or of one operator between two literals."""
        sheet, items = site.key[0], site.parsed.items
        if items and items[0].kind == "op" and items[0].value == "u+":
            items = items[1:]
        if len(items) != 3:
            return None
        if items[0].kind == "func" and items[0].value == "SUM" and items[1].ref is not None:
            ref, target = items[1].ref, self.resolve(sheet, items[1].ref)
            if target is None or ref.area > EXPAND_LIMIT:
                return None
            values = [
                v
                for i in range(ref.r1, ref.r2 + 1)
                for j in range(ref.c1, ref.c2 + 1)
                if (v := self.value(target, i, j)) is not None
            ]
            return float(sum(values)) if values and all(map(_is_number, values)) else None
        if items[1].kind == "op" and items[1].value in _SWAP:
            a, b = (self._operand(sheet, item) for item in (items[0], items[2]))
            if a is None or b is None or (items[1].value == "/" and b == 0):
                return None
            return {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0.0}[items[1].value]
        return None

    def _operand(self, sheet: str, item) -> float | None:
        if item.num is not None:
            return item.num
        if item.ref is not None and item.ref.area == 1:
            target = self.resolve(sheet, item.ref)
            v = self.value(target, item.ref.r1, item.ref.c1) if target else None
            return float(v) if _is_number(v) else None
        return None

    def _scale(self, site: _Site) -> float | None:
        """A nonzero literal number the formula reads, else one in its row or column."""
        sheet = site.key[0]
        for ref in site.parsed.refs:
            target = self.resolve(sheet, ref)
            for i in range(ref.r1, min(ref.r2, ref.r1 + 7) + 1):
                for j in range(ref.c1, min(ref.c2, ref.c1 + 7) + 1):
                    v = self.value(target, i, j)
                    if _is_number(v) and v:
                        return float(v)
        for d in range(1, 9):
            for v, s in ((True, -1), (False, -1), (True, 1), (False, 1)):
                x = self.value(sheet, *_step(site.row, site.col, v, s * d))
                if _is_number(x) and x:
                    return float(x)
        return None

    # ------------------------------------------------------------------ patch

    def patch(self, site: _Site, texts: list[str]) -> dict:
        """Original cells that the labelled cells' features read, for both versions of the site."""
        sheet = site.key[0]
        book, out = self.book, {}

        def put(r: int, c: int, s: str = sheet) -> None:
            if r >= 1 and c >= 1:
                key = (s, _addr(r, c))
                v = book.get(key)
                if v is not None:
                    out[key] = v

        def box(r: int, c: int, half: int, s: str = sheet) -> None:
            for i in range(r - half, r + half + 1):
                for j in range(c - half, c + half + 1):
                    put(i, j, s)

        labelled = [(site.row, site.col, texts)]
        for key in site.hard:
            r, c = _split(key[1])
            labelled.append((r, c, [book[key]] if _is_formula(book[key]) else []))
        box(site.row, site.col, BOX)
        # Ranges read by a labelled formula itself (True) or only by a neighbour's copy (False).
        reads: dict[tuple[str, int, int, int, int], bool] = {}
        templates: dict[str, tuple[str, int, int]] = {}  # template -> one text and its cell
        nearby: Counter[str] = Counter()  # how often each template sits beside a labelled cell

        def read(ref: Ref, own: bool) -> None:
            target = self.resolve(sheet, ref)
            if target is not None and ref.in_bounds():
                k = (target, ref.r1, ref.c1, ref.r2, ref.c2)
                reads[k] = reads.get(k, False) or own

        for r, c, own in labelled:
            box(r, c, WINDOW)
            for d in range(-STRIP, STRIP + 1):
                put(r + d, c)
                put(r, c + d)
            for i, text in enumerate(own):
                p = parse(text, r, c)
                if i == 0:  # corruptions rarely have copies elsewhere, so skip their search
                    templates.setdefault(p.template, (text, r, c))
                for ref in p.refs:
                    read(ref, True)
            # Whichever neighbour supplies the expected formula reads these, shifted here.
            for v in (True, False):
                for d in (*range(-WINDOW, 0), *range(1, WINDOW + 1)):
                    q = _step(r, c, v, d)
                    p = self.parsed(sheet, *q)
                    if p is not None:
                        templates.setdefault(p.template, (p.text, *q))
                        nearby[p.template] += 1
                        for ref in p.refs:
                            read(ref.shifted(r - q[0], c - q[1]), False)
        for (s, r1, c1, r2, c2), own in reads.items():
            if len(out) > PATCH_CAP:
                break
            # Larger ranges matter to a neighbour's copy only through their profile, which
            # features skip above EXPAND_LIMIT, so only labelled formulas need their cells.
            if own or (r2 - r1 + 1) * (c2 - c1 + 1) <= EXPAND_LIMIT:
                self._contents(out, s, r1, c1, r2, c2)
            if own and s == sheet and r2 < MAX_ROW and c2 < MAX_COL:
                box(r1, c1, HALO)
                box(r2, c2, HALO)
        # Template counts cover the whole sheet, so add far copies the patch lacks.
        have = Counter(
            self.template(sheet, *pos)
            for (s, a), v in out.items()
            if s == sheet and _is_formula(v) and (pos := _split(a)) is not None
        )
        ranked = [t for t in templates if t not in nearby] + [t for t, _ in nearby.most_common()]
        for tpl in ranked[:TEMPLATES]:
            if have[tpl] < COPIES:
                self._copies(out, sheet, *templates[tpl], COPIES - have[tpl])
        for key in self.anchors.values():
            out.setdefault(key, book[key])
        return out

    def _contents(self, out: dict, sheet: str, r1: int, c1: int, r2: int, c2: int) -> None:
        """Occupied cells of a range: all of them up to EXPAND_LIMIT cells, else the first BIG_CAP.

        In ranges above SUM_AREA cells, formulas not already in the patch become
        the number 0. They still count as occupied, non-text precedents, but add
        no parsing, holes or dependency edges to the patch.
        """
        area = (r2 - r1 + 1) * (c2 - c1 + 1)
        cap, budget = (area, area) if area <= EXPAND_LIMIT else (BIG_CAP, BIG_SCAN)
        standin = area > SUM_AREA
        book = self.book
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                v = book.get(key := (sheet, _addr(r, c)))
                if v is not None:
                    if not standin:
                        out[key] = v
                    elif key not in out:
                        out[key] = 0 if _is_formula(v) else v
                    cap -= 1
                budget -= 1
                if cap <= 0 or budget <= 0:
                    return

    def _copies(self, out: dict, sheet: str, text: str, r: int, c: int, need: int) -> None:
        """Add up to ``need`` cells of the sheet whose formula has the template of text at (r, c).

        Candidates share the text with cell references blanked out, so copies
        filled along rows, columns or in separate blocks are found without
        parsing the whole sheet.
        """
        shapes = self._shapes.get(sheet)
        if shapes is None:
            shapes = self._shapes[sheet] = defaultdict(list)
            for key in self.formulas:
                if key[0] == sheet:
                    shapes[_CELLISH.sub("@", self.book[key])].append(key)
        tpl = parse(text, r, c).template
        for key in shapes.get(_CELLISH.sub("@", text), ())[:COPY_SCAN]:
            # Cells absent from the patch or held there by a stand-in zero.
            if not _is_formula(out.get(key)) and (pos := _split(key[1])) is not None:
                if self.template(sheet, *pos) == tpl:
                    out[key] = self.book[key]
                    need -= 1
                    if need <= 0:
                        return


def examples(book: dict, seed: int) -> list[Example]:
    """Corrupted cells (target 1) with their originals and nearby cells as controls (target 0).

    Deterministic for a given book and seed. Never modifies ``book``.
    """
    index = _Book(book)
    if not index.formulas:
        return []
    rng = random.Random(seed)
    sites = index.sites(rng)
    whole = len(book) <= SMALL
    if whole and sites:
        originals = extract(book, keys={s.key for s in sites}, extended=True)
    out: list[Example] = []
    used: set[str] = set()
    for site in sites:
        tries = index.mutants(site, rng, used)
        if whole:
            base = dict(book)
            control = originals.get(site.key)
        else:
            base = index.patch(
                site, [site.parsed.text, *(v for _, v in tries if isinstance(v, str))]
            )
            control = extract(base, keys={site.key}, extended=True).get(site.key)
        if control is None or not control.supported:
            continue
        for kind, value in tries:
            base[site.key] = value
            rows = extract(base, keys={site.key, *site.hard}, extended=True)
            row = rows.get(site.key)
            if row is None or not row.supported or row.values == control.values:
                continue
            out.append((kind, row.values, 1))
            out.append(("control", control.values, 0))
            for key in site.hard:
                if key in rows and rows[key].supported:
                    out.append(("control", rows[key].values, 0))
            used.add(kind)
            break
    return out
