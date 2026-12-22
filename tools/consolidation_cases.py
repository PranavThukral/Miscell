"""Synthetic controls for a same-workbook consolidation checker.

    generate(seed, count) -> [Case], `count` distinct cases, deterministic in `seed`

Every book holds member sheets built from one template and a consolidation
sheet whose data cells add the same cell from each member. Family `horizontal`
puts lines down the rows and periods across the columns; `vertical` transposes
that. Member and group blocks sit at independent offsets, so a group cell reads
a different address on the members. Sheet names vary and some need quoting,
terms are written as `a+b+c` or `SUM(a,b,c)` and each member keeps its own
anchor style (B2, $B$2, B$2, $B2).

Kinds: `clean` has no targets. `omitted` drops one member, `duplicate` adds a
member twice (appended or in place of another) and `wrong_address` reads one
member at a neighbouring cell inside its block. A fault touches one cell
(`axis` "single") or a whole data row or column of the group block, written as
one fill would write it ("row", "column"). Every target changes value.

Any book, faulted or clean, may carry benign structure listed in `benign`:
  excluded_sheet  a sheet with the member layout that nothing reads
  subset          a second consolidation adding a fixed subset of members
  exception_row   a line only some members book; the group row reads just those
  adjustment      a typed group-only eliminations line inside the group total
  shifted_member  one member laid out one row lower, read at the shifted cells
Faults never land on exception rows, adjustments or the subset sheet, and a
repeated fault leaves at least two intact rows and columns as evidence.
Nothing here reads files, real workbooks or detector code.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from miscell.corpus import Book, Key, evaluate
from miscell.formulas import address, col_letters, quote_sheet

FAMILIES = ("horizontal", "vertical")
KINDS = ("clean", "omitted", "duplicate", "wrong_address")
AXES = ("single", "row", "column")
BENIGN = ("excluded_sheet", "subset", "exception_row", "adjustment", "shifted_member")

__all__ = ["AXES", "BENIGN", "Case", "FAMILIES", "KINDS", "generate"]


@dataclass(frozen=True, eq=False)
class Case:
    family: str
    kind: str
    axis: str | None  # None for clean cases
    clean: Book
    book: Book  # copy of clean with exactly `targets` changed
    targets: frozenset[Key]
    group: str  # sheet holding the faulted (or main) consolidation
    members: tuple[str, ...]
    benign: frozenset[str]
    exceptions: frozenset[Key]  # benign group cells that read fewer members or are typed
    detail: str


_MEMBER_SETS = [
    ["North", "South", "East", "West", "Central"],
    ["North East", "North West", "Midlands", "South West", "London"],
    ["Store 1", "Store 2", "Store 3", "Store 4", "Store 5"],
    ["UK", "France", "Germany", "Spain", "Ireland"],
    ["O'Neill Ltd", "Barrow & Co", "Kestrel", "Hale-Pryor", "Ashby"],
    ["Sub_A", "Sub_B", "Sub_C", "Sub_D"],
    ["2024 Plant", "2025 Plant", "Depot", "Workshop"],
]
_GROUPS = ["Group", "Consolidated", "Total company", "Summary", "Group P&L", "All sites"]
_LINES = ["Revenue", "Cost of sales", "Payroll", "Rent", "Utilities", "Marketing", "IT", "Travel"]
_LINES += ["Insurance", "Repairs", "Fees", "Freight"]
_PERIODS = [
    ["Q1", "Q2", "Q3", "Q4"],
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
    ["FY22", "FY23", "FY24"],
    ["H1", "H2", "Full year"],
    ["Wk 1", "Wk 2", "Wk 3", "Wk 4", "Wk 5"],
]
_SPARE = ["Budget", "Template", "Prior year", "Notes data", "Forecast"]
_ANCHORS = ("", "$$", "r", "c")  # none, both, row only, column only
_MOVES = {(1, 0): "below", (-1, 0): "above", (0, 1): "right of", (0, -1): "left of"}


def _ref(sheet: str, row: int, col: int, anchor: str) -> str:
    c, r = col_letters(col), str(row)
    if anchor in ("$$", "c"):
        c = "$" + c
    if anchor in ("$$", "r"):
        r = "$" + r
    return f"{quote_sheet(sheet)}!{c}{r}"


def _combine(terms: list[str], style: str) -> str:
    return "=" + "+".join(terms) if style == "plus" else "=SUM(" + ",".join(terms) + ")"


class _Builder:
    def __init__(self, rng: random.Random, family: str):
        self.rng, self.family = rng, family
        self.book: Book = {}
        self.benign: set[str] = set()
        self.exceptions: set[Key] = set()
        self.lines = rng.sample(_LINES, rng.randint(3, 6))
        self.periods = rng.choice(_PERIODS)[: rng.randint(3, 5)]
        # Block rows and columns: lines run down in horizontal books, across in vertical ones.
        if family == "horizontal":
            self.rows, self.cols = self.lines, self.periods
        else:
            self.rows, self.cols = self.periods, self.lines
        self.members = rng.sample(rng.choice(_MEMBER_SETS), rng.randint(3, 4))
        self.style = rng.choice(["plus", "sum"])
        self.anchor = {m: rng.choice(_ANCHORS) for m in self.members}
        self.origin: dict[str, tuple[int, int]] = {}  # (first data row, first data col)
        self.extra: dict[str, int] = {}  # typed rows between a block and its totals
        self.lacking: set[str] = set()
        self.exception_row: int | None = None
        self.gname = ""

    def put(self, sheet: str, row: int, col: int, value) -> None:
        if value is not None:
            self.book[(sheet, address(row, col))] = value

    def frame(self, sheet: str, top: int, left: int, title: str | None) -> tuple[int, int]:
        """Headers with a title above when there is room. Returns the first data cell."""
        if title and top > 1:
            self.put(sheet, 1, left, title)
        for j, label in enumerate(self.cols):
            self.put(sheet, top, left + 1 + j, label)
        for i, label in enumerate(self.rows):
            self.put(sheet, top + 1 + i, left, label)
        self.origin[sheet] = (top + 1, left + 1)
        return top + 1, left + 1

    def totals(self, sheet: str) -> None:
        """Row totals right of the block and column totals under it, all local SUMs."""
        r0, c0 = self.origin[sheet]
        n, m = len(self.rows), len(self.cols)
        last_c, last_r = c0 + m - 1, r0 + n - 1
        self.put(sheet, r0 - 1, last_c + 1, "Total")
        for i in range(n + self.extra.get(sheet, 0)):
            r = r0 + i
            self.put(sheet, r, last_c + 1, f"=SUM({address(r, c0)}:{address(r, last_c)})")
        t = last_r + 1 + self.extra.get(sheet, 0)
        self.put(sheet, t, c0 - 1, "Total")
        for c in range(c0, last_c + 2):
            self.put(sheet, t, c, f"=SUM({address(r0, c)}:{address(t - 1, c)})")

    def member(self, sheet: str, top: int, left: int, blank_row: int | None) -> None:
        r0, c0 = self.frame(sheet, top, left, self.rng.choice([None, f"{sheet} results"]))
        for i in range(len(self.rows)):
            for j in range(len(self.cols)):
                if i != blank_row:
                    self.put(sheet, r0 + i, c0 + j, self.rng.randint(4, 400) * 25)
        self.totals(sheet)

    def group_cell(self, members: list[str], i: int, j: int) -> str:
        terms = []
        for m in members:
            r0, c0 = self.origin[m]
            terms.append(_ref(m, r0 + i, c0 + j, self.anchor[m]))
        return _combine(terms, self.style)


def _build(rng: random.Random, family: str) -> _Builder:
    b = _Builder(rng, family)
    n, m = len(b.rows), len(b.cols)
    want = {x for x in BENIGN if rng.random() < 0.35}
    exception_row = rng.randrange(n) if "exception_row" in want else None
    lacking = set()
    if exception_row is not None:  # a line, or a period, some members never book
        lacking = set(rng.sample(b.members, rng.randint(1, len(b.members) - 2)))
    shifted = rng.choice(b.members) if "shifted_member" in want else None
    top, left = rng.choice([1, 3]), rng.choice([1, 2])
    for mem in b.members:
        down = 1 if mem == shifted else 0
        b.member(mem, top + down, left, exception_row if mem in lacking else None)
        if down:
            b.put(mem, top + down + n + 3, left, "Restated: block moved down one row")
    if "excluded_sheet" in want:
        spare = rng.choice(_SPARE)
        b.member(spare, top, left, None)
    # The group block sits at its own offset from the members.
    gname = rng.choice(_GROUPS)
    gtop, gleft = rng.choice([(1, 1), (3, 1), (4, 2), (2, 3), (5, 1)])
    r0, c0 = b.frame(gname, gtop, gleft, rng.choice([None, "Consolidation"]))
    for i in range(n):
        for j in range(m):
            who = [x for x in b.members if not (i == exception_row and x in lacking)]
            b.put(gname, r0 + i, c0 + j, b.group_cell(who, i, j))
            if i == exception_row:
                b.exceptions.add((gname, address(r0 + i, c0 + j)))
    if "adjustment" in want and family == "horizontal":
        b.extra[gname] = 1
        a = r0 + n
        b.put(gname, a, c0 - 1, "Eliminations")
        for j in range(m):
            b.put(gname, a, c0 + j, -rng.randint(1, 30) * 25)
            b.exceptions.add((gname, address(a, c0 + j)))
    else:
        want.discard("adjustment")
    b.totals(gname)
    if "subset" in want:
        sname = rng.choice(
            [s for s in ("UK only", "Core", "Subset", "Domestic") if s not in b.members]
        )
        keep = sorted(rng.sample(b.members, 2), key=b.members.index)
        s0 = b.frame(sname, rng.choice([1, 3]), 1, f"{' + '.join(keep)}")
        for i in range(n):
            for j in range(m):
                b.put(sname, s0[0] + i, s0[1] + j, b.group_cell(keep, i, j))
        b.totals(sname)
    if exception_row is not None:
        want.add("exception_row")
    b.benign = want
    b.lacking, b.exception_row, b.gname = lacking, exception_row, gname
    return b


def _cells(b: _Builder, axis: str, rng: random.Random) -> list[tuple[int, int]]:
    n, m = len(b.rows), len(b.cols)
    rows = [i for i in range(n) if i != b.exception_row]
    if axis == "single":
        return [(rng.choice(rows), rng.randrange(m))]
    if axis == "row":
        i = rng.choice(rows)
        return [(i, j) for j in range(m)]
    j = rng.randrange(m)
    return [(i, j) for i in rows]


def _fault(b: _Builder, kind: str, axis: str, rng: random.Random):
    n, m = len(b.rows), len(b.cols)
    # Leave at least two intact rows and columns of evidence.
    if axis == "row" and n - (b.exception_row is not None) < 3:
        return None
    if axis == "column" and m < 3:
        return None
    cells = _cells(b, axis, rng)
    j_mem = rng.randrange(len(b.members))
    mem = b.members[j_mem]
    other = rng.choice([x for x in b.members if x != mem])
    variant = rng.choice(["append", "replace"])
    # One drift for the whole fill so repeated faults read as one pasted formula.
    # A filled row can only drift up or down without leaving the block, a column only sideways.
    moves = {"single": list(_MOVES), "row": list(_MOVES)[:2], "column": list(_MOVES)[2:]}[axis]
    dr, dc = rng.choice(moves)
    new: dict[Key, str] = {}
    for i, j in cells:
        who = list(b.members)
        r0, c0 = b.origin[b.gname]
        key = (b.gname, address(r0 + i, c0 + j))
        terms = [_ref(x, b.origin[x][0] + i, b.origin[x][1] + j, b.anchor[x]) for x in who]
        if kind == "omitted":
            terms.pop(j_mem)
            detail = f"{mem} left out"
        elif kind == "duplicate":
            twin = _ref(other, b.origin[other][0] + i, b.origin[other][1] + j, b.anchor[other])
            if variant == "append":
                terms.append(twin)
                detail = f"{other} added twice"
            else:
                terms[j_mem] = twin
                detail = f"{other} added twice in place of {mem}"
        else:
            ii, jj = i + dr, j + dc
            if not (0 <= ii < n and 0 <= jj < m) or (ii == b.exception_row and mem in b.lacking):
                return None
            mr, mc = b.origin[mem]
            terms[j_mem] = _ref(mem, mr + ii, mc + jj, b.anchor[mem])
            detail = f"{mem} read one cell {_MOVES[(dr, dc)]} the matching cell"
        new[key] = _combine(terms, b.style)
    return new, detail


def _case(seed: int, attempt: int, family: str, kind: str, axis: str) -> Case | None:
    rng = random.Random(f"cellf:consolidation:{seed}:{attempt}")
    b = _build(rng, family)
    gname = b.gname
    clean = b.book
    targets: frozenset[Key] = frozenset()
    book = dict(clean)
    detail = "no fault"
    if kind != "clean":
        made = _fault(b, kind, axis, rng)
        if made is None:
            return None
        new, detail = made
        for key, formula in new.items():
            before = evaluate(clean, key)
            book[key] = formula
            if before is None or evaluate(book, key) in (None, before):
                return None
        targets = frozenset(new)
    return Case(
        family,
        kind,
        None if kind == "clean" else axis,
        clean,
        book,
        targets,
        gname,
        tuple(b.members),
        frozenset(b.benign),
        frozenset(b.exceptions),
        detail,
    )


def generate(seed: int = 23, count: int = 120) -> list[Case]:
    """`count` distinct cases cycling families, kinds and axes."""
    out: list[Case] = []
    seen: set[frozenset] = set()
    attempt = slot = 0
    while len(out) < count:
        if attempt > 20 * count + 200:
            raise RuntimeError("could not build enough distinct cases")
        family = FAMILIES[slot % 2]
        kind = KINDS[(slot // 2) % len(KINDS)]
        axis = AXES[(slot // (2 * len(KINDS))) % len(AXES)]
        case = _case(seed, attempt, family, kind, axis)
        attempt += 1
        if case is None or (sig := frozenset(case.book.items())) in seen:
            continue
        seen.add(sig)
        out.append(case)
        slot += 1
    return out
