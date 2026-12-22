"""Formula and reference structure evidence beyond a cell's immediate neighbours.

``signals`` asks what the wider workbook implies about a cell: formulas elsewhere
in its row or column, other rows and columns with the same label, sheets with the
same layout, and the formulas that consume it or that it consumes. Formulas are
parsed, never evaluated. Literal numbers are only compared for equality with
input cells.

Each value lies in [-1, 1]; positive means the structure points at a mistake.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable

from miscell.formulas import Parsed, Ref, address, parse, quote_sheet, split_address

Book = dict[tuple[str, str], "str | int | float | bool"]
Key = tuple[str, str]

NAMES: tuple[str, ...] = (
    "structure_line_template",  # fixed number where a formula elsewhere in its line applies
    "structure_stacked_label",  # same label in the same column is a formula elsewhere
    "structure_label_header",  # same row label under the same header is a formula elsewhere
    "structure_parallel_missing",  # sheets with the same layout hold a formula here
    "structure_parallel_mismatch",  # +: same-layout sheets agree on another formula, -: on this
    "structure_operand_peers",  # a total adds this fixed number alongside formulas
    "structure_skipped_peer",  # adds cells of one kind but leaves out a like cell nothing reads
    "structure_double_count",  # counts some cells twice
    "structure_sheet_sequence",  # breaks a run of neighbours reading parallel sheets
    "structure_literal_shadow",  # literal duplicates an input other formulas reference
    "structure_near_miss",  # one reference away from a common formula elsewhere
)
_SLOT = {name: i for i, name in enumerate(NAMES)}

AGGREGATES = frozenset(
    {"SUM", "SUBTOTAL", "AVERAGE", "COUNT", "COUNTA", "MIN", "MAX", "PRODUCT", "AGGREGATE"}
)
_ADD_OPS = frozenset({"+", "-", "u+", "u-"})
LINE_CANDIDATES = 2  # most common formulas tried per row or column
CHECK_AREA = 256  # largest copied range whose inputs are inspected
OPERAND_AREA = 32  # ranges up to this size count their cells as individual operands
SAMPLE = 256  # label/formula entries per sheet used to match layouts
ALIGNED_SHARE = 0.6  # share of sampled entries two sheets must share
ALIGNED_MAX = 16  # most similar sheets consulted per sheet
SEQUENCE_WINDOW = 6  # neighbours inspected on each side for sheet sequences
NEAR_WINDOW = 4  # near-miss matches must be farther than this along the row/column
NEAR_MIN = 3  # copies a common formula needs for a near miss
NEAR_GROUP = 16  # common formulas compared per formula shape
SCAN_LIMIT = 512  # formulas inspected between the cells a total adds
PEERS = 32  # formulas kept per row label for checking what they read
STRIPES = 64  # ranges this thin are indexed as intervals per row or column


def _kind(v: object) -> str:
    """f formula, n number, t text, o other (bool), '' blank."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "o"
    if isinstance(v, (int, float)):
        return "n"
    if isinstance(v, str):
        return "f" if v.startswith("=") else "t"
    return "o"


def _norm(text: str) -> str:
    """Comparable label text; '' for text that cannot serve as a label."""
    if text.startswith("#"):
        return ""
    t = re.sub(r"[\W_]+", " ", text.casefold()).strip()
    t = re.sub(r"^(\d+ )+", "", t)  # footnote markers such as "(2) Net income"
    return t if len(t) >= 3 and any(ch.isalpha() for ch in t) else ""


def _squash(n: float, scale: float = 1.0) -> float:
    return n / (abs(n) + scale)


def _fmt(v: object) -> str:
    return f"{v:g}" if isinstance(v, float) else repr(v)


def _where(host: str, sheet: str, r: int, c: int) -> str:
    return address(r, c) if sheet == host else f"{quote_sheet(sheet)}!{address(r, c)}"


def _skeleton(p: Parsed) -> tuple:
    """Formula shape with references masked; numbers and functions kept."""
    return tuple(i.key if i.kind == "ref" else (i.kind, i.value) for i in p.items)


def _free(p: Parsed, r: int, c: int, absolute: bool) -> str:
    """Template with sheet names masked (relative or absolute addresses)."""
    out = []
    for i in p.items:
        if i.ref is None:
            out.append(i.value)
        else:
            text = i.ref.to_a1() if absolute else i.ref.relative(r, c)
            # The address after the last "!" never contains one; a sheet name might.
            out.append("?!" + text.rsplit("!", 1)[1] if i.ref.sheet is not None else text)
    return "".join(out)


def _additive(p: Parsed) -> bool:
    """Only references, numbers, +/- and SUM: a formula that adds things up."""
    if not p.supported or not p.refs:
        return False
    for i in p.items:
        if i.kind == "op" and i.value not in _ADD_OPS:
            return False
        if i.kind == "func" and i.value != "SUM":
            return False
        if i.kind in ("str", "bool", "err", "array", "name"):
            return False
    return True


def _plus_only(p: Parsed) -> bool:
    return all(i.value in ("+", "u+") for i in p.items if i.kind == "op")


class _Index:
    """Positions, kinds, labels and parsed formulas of a Book."""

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
        self.order = {s: i for i, s in enumerate(self.cells)}
        self.parsed: dict[tuple[str, int, int], Parsed] = {}
        self.labels: dict[tuple[str, int, int], str] = {}
        self.text_in_row: dict[tuple[str, int], list[int]] = defaultdict(list)
        self.text_in_col: dict[tuple[str, int], list[int]] = defaultdict(list)
        # (sheet, vertical, line index) -> sorted positions of formulas along the line
        self.formulas_on: dict[tuple[str, bool, int], list[int]] = defaultdict(list)
        for sheet, cells in self.cells.items():
            for (r, c), v in sorted(cells.items()):
                k = _kind(v)
                if k == "f":
                    self.parsed[sheet, r, c] = parse(v, r, c)
                    self.formulas_on[sheet, True, c].append(r)
                    self.formulas_on[sheet, False, r].append(c)
                elif k == "t" and (norm := _norm(v)):
                    self.labels[sheet, r, c] = norm
                    self.text_in_row[sheet, r].append(c)
                    self.text_in_col[sheet, c].append(r)
        self._readers: _Readers | None = None
        self._free: dict[tuple[str, int, int], str] = {}
        self._subtotals: dict[tuple[str, bool, int], list[tuple[int, int, int]]] = {}

    def value(self, sheet: str, r: int, c: int) -> object:
        cells = self.cells.get(sheet)
        return cells.get((r, c)) if cells is not None else None

    def kind(self, sheet: str, r: int, c: int) -> str:
        return _kind(self.value(sheet, r, c))

    def resolve(self, host: str, ref: Ref) -> str | None:
        if ref.sheet is None:
            return host
        return self.fold.get(ref.sheet.casefold())

    def occupied(self, sheet: str, ref: Ref):
        """(row, col) of occupied cells in ref; callers bound the area."""
        cells = self.cells.get(sheet, {})
        for r in range(ref.r1, ref.r2 + 1):
            for c in range(ref.c1, ref.c2 + 1):
                if (r, c) in cells:
                    yield r, c

    def subtotals(self, sheet: str, vertical: bool, line: int) -> list[tuple[int, int, int]]:
        """(position, start, end) of aggregates on a line that add cells along that line."""
        key = (sheet, vertical, line)
        hit = self._subtotals.get(key)
        if hit is None:
            hit = []
            for q in self.formulas_on.get(key, ()):
                r, c = (q, line) if vertical else (line, q)
                p = self.parsed[sheet, r, c]
                if AGGREGATES.intersection(p.functions):
                    span = self.line_range(sheet, r, c, p)
                    if span and span[0] == vertical:
                        hit.append((q, span[1], span[2]))
            self._subtotals[key] = hit
        return hit

    def free(self, node: tuple[str, int, int]) -> str:
        hit = self._free.get(node)
        if hit is None:
            hit = self._free[node] = _free(self.parsed[node], node[1], node[2], False)
        return hit

    def readers(self) -> _Readers:
        if self._readers is None:
            self._readers = _Readers(self)
        return self._readers

    def reads(self, formula: tuple[str, int, int], cell: tuple[str, int, int]) -> bool:
        sheet, r, c = cell
        return any(
            ref.contains(r, c) and self.resolve(formula[0], ref) == sheet
            for ref in self.parsed[formula].refs
        )

    def row_label(self, sheet: str, r: int, c: int) -> tuple[int, str] | None:
        cols = self.text_in_row.get((sheet, r))
        if not cols:
            return None
        i = bisect_left(cols, c) - 1
        return (cols[i], self.labels[sheet, r, cols[i]]) if i >= 0 else None

    def header(self, sheet: str, r: int, c: int) -> tuple[int, str] | None:
        rows = self.text_in_col.get((sheet, c))
        if not rows:
            return None
        i = bisect_left(rows, r) - 1
        return (rows[i], self.labels[sheet, rows[i], c]) if i >= 0 else None

    def line_range(self, sheet: str, r: int, c: int, p: Parsed) -> tuple[bool, int, int] | None:
        """(vertical, start, end) of the first same-sheet range along the formula's row/column."""
        for ref in p.refs:
            if ref.area < 2 or self.resolve(sheet, ref) != sheet:
                continue
            if ref.c1 == ref.c2 == c:
                return True, ref.r1, ref.r2
            if ref.r1 == ref.r2 == r:
                return False, ref.c1, ref.c2
            return None
        return None

    def role(self, sheet: str, r: int, c: int, exact: bool = False) -> tuple | str | None:
        """What kind of cell this is, for comparing cells a formula adds.

        Subtotals compare by direction; other formulas by shape, or with ``exact`` by
        their relative form with sheet names masked.
        """
        p = self.parsed.get((sheet, r, c))
        if p is None:
            return ("n",) if self.kind(sheet, r, c) == "n" else None
        if AGGREGATES.intersection(p.functions):
            span = self.line_range(sheet, r, c, p)
            return ("agg", None if span is None else span[0])
        return self.free((sheet, r, c)) if exact else _skeleton(p)


def _merge(spans: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    starts: list[int] = []
    ends: list[int] = []
    for a, b in sorted(spans):
        if ends and a <= ends[-1] + 1:
            ends[-1] = max(ends[-1], b)
        else:
            starts.append(a)
            ends.append(b)
    return starts, ends


class _Readers:
    """Whether any formula reads a cell. Ranges become merged intervals per row or column."""

    def __init__(self, ix: _Index):
        self.single: set[tuple[str, int, int]] = set()
        cols: dict[tuple[str, int], list] = defaultdict(list)
        rows: dict[tuple[str, int], list] = defaultdict(list)
        big: set[tuple[str, int, int, int, int]] = set()
        for node, p in ix.parsed.items():
            for ref in p.refs:
                sheet = ix.resolve(node[0], ref)
                if sheet is None:
                    continue
                width, height = ref.c2 - ref.c1 + 1, ref.r2 - ref.r1 + 1
                if ref.area == 1:
                    self.single.add((sheet, ref.r1, ref.c1))
                elif width <= min(height, STRIPES):
                    for c in range(ref.c1, ref.c2 + 1):
                        cols[sheet, c].append((ref.r1, ref.r2))
                elif height <= STRIPES:
                    for r in range(ref.r1, ref.r2 + 1):
                        rows[sheet, r].append((ref.c1, ref.c2))
                else:
                    big.add((sheet, ref.r1, ref.c1, ref.r2, ref.c2))
        self.big = sorted(big)
        self.cols = {k: _merge(v) for k, v in cols.items()}
        self.rows = {k: _merge(v) for k, v in rows.items()}

    def __contains__(self, cell: tuple[str, int, int]) -> bool:
        sheet, r, c = cell
        if cell in self.single:
            return True
        for spans, pos in ((self.cols.get((sheet, c)), r), (self.rows.get((sheet, r)), c)):
            if spans:
                i = bisect_right(spans[0], pos) - 1
                if i >= 0 and spans[1][i] >= pos:
                    return True
        return any(s == sheet and r1 <= r <= r2 and c1 <= c <= c2 for s, r1, c1, r2, c2 in self.big)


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


# --- fixed numbers where a formula elsewhere in the row or column applies --------------------


def _local(p: Parsed, r: int, c: int, vertical: bool) -> bool:
    """Reads its own row (for copies down a column) or column, apart from fixed cells."""
    own = False
    for ref in p.refs:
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


def _link(p: Parsed) -> bool:
    """A bare reference such as =B4 or =+Sheet2!C7: a copy, not a computation."""
    return len(p.refs) == 1 and all(
        i.kind in ("ref", "open", "close") or i.value in ("u+", "u-") for i in p.items
    )


def _line_candidates(ix: _Index, memo: dict, sheet: str, vertical: bool, line: int) -> list:
    """Most common formulas on a line that could be copied along it to any cell.

    Each reads only its own row (column) apart from fixed cells and computes something
    rather than linking one cell. Along a row, formulas copied down their own column
    (running counts, per-column chains) are left out: they describe that column only.
    """
    key = (sheet, vertical, line)
    hit = memo.get(key)
    if hit is not None:
        return hit
    groups: dict[str, list[int]] = defaultdict(list)
    for pos in ix.formulas_on.get(key, ()):
        p = ix.parsed[(sheet, pos, line) if vertical else (sheet, line, pos)]
        if p.supported and p.refs:
            groups[p.template].append(pos)
    out = []
    for tpl, positions in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[1][0])):
        cells = [(q, line) if vertical else (line, q) for q in positions]
        p = ix.parsed[(sheet, *cells[0])]
        if _link(p) or not _local(p, *cells[0], vertical):
            continue
        if not vertical and any(
            getattr(ix.parsed.get((sheet, r + dr, c)), "template", None) == tpl
            for r, c in cells
            for dr in (-1, 1)
        ):
            continue
        out.append(positions)
        if len(out) >= LINE_CANDIDATES:
            break
    memo[key] = out
    return out


def _copied_inputs(ix: _Index, sheet: str, p: Parsed, shift, at) -> list[str] | None:
    """A1 text of the copied references when every one lands on values; else None."""
    texts = []
    for ref in p.refs:
        moved = ref.shifted(*shift)
        target = ix.resolve(sheet, moved)
        if target is None or not moved.in_bounds() or moved.area > CHECK_AREA:
            return None
        if target == sheet and moved.contains(*at):
            return None
        if moved.area == 1:
            if ix.kind(target, moved.r1, moved.c1) not in ("n", "f"):
                return None
        else:
            kinds = [ix.kind(target, r, c) for r, c in ix.occupied(target, moved)]
            values = sum(k in ("n", "f") for k in kinds)
            if not values or 4 * (len(kinds) - values) > moved.area:
                return None
        texts.append(moved.to_a1())
    return texts


def _line_template(ix: _Index, out: _Out, nodes) -> None:
    memo: dict = {}
    for node in nodes:
        sheet, r, c = node
        if ix.kind(sheet, r, c) != "n":
            continue
        best = None
        for vertical in (True, False):
            line, pos = (c, r) if vertical else (r, c)
            for positions in _line_candidates(ix, memo, sheet, vertical, line):
                if not vertical and pos < positions[0]:
                    continue  # left of a row's formulas sit its labels and parameters
                i = bisect_left(positions, pos)
                near = min(positions[max(0, i - 1) : i + 1], key=lambda q: abs(q - pos))
                r0, c0 = (near, c) if vertical else (r, near)
                p = ix.parsed[sheet, r0, c0]
                inputs = _copied_inputs(ix, sheet, p, (r - r0, c - c0), (r, c))
                if inputs is None:
                    continue
                n = len(positions)
                if best is None or n > best[0]:
                    line_name = "column" if vertical else "row"
                    own = "row" if vertical else "column"
                    others = f" and {n - 1} other{'s' if n > 2 else ''}" if n > 1 else ""
                    verb = "compute" if n > 1 else "computes"
                    note = (
                        f"{address(r0, c0)}{others} in this {line_name} {verb} {p.text} from "
                        f"its own {own}; here that would read {', '.join(inputs)}, but this cell is "
                        f"the fixed number {_fmt(ix.value(sheet, r, c))}"
                    )
                    best = (n, note)
                break  # the most common applicable formula on this line decides
        if best:
            out.emit(node, "structure_line_template", _squash(best[0]), best[1])


# --- the same row label elsewhere -----------------------------------------------------------


def _roles(ix: _Index, out: _Out, nodes) -> None:
    """Fixed numbers whose row label is computed elsewhere.

    Stacked: same label in the same column further up or down the sheet (repeated
    blocks). Paired: same row label under the same column header anywhere.
    """
    counts: dict[tuple, Counter] = defaultdict(Counter)
    peers: dict[tuple, list[tuple[str, int, int]]] = defaultdict(list)

    def keys(sheet: str, r: int, c: int) -> list[tuple]:
        lab = ix.row_label(sheet, r, c)
        if not lab:
            return []
        head = ix.header(sheet, r, c)
        return [("stacked", sheet, c, lab[1])] + ([("paired", lab[1], head[1])] if head else [])

    for sheet, cells in ix.cells.items():
        for (r, c), v in cells.items():
            k = _kind(v)
            if k in ("n", "f"):
                for key in keys(sheet, r, c):
                    counts[key][k] += 1
                    if k == "f" and len(peers[key]) < PEERS:
                        peers[key].append((sheet, r, c))
    for node in nodes:
        sheet, r, c = node
        if ix.kind(sheet, r, c) != "n":
            continue
        for key in keys(sheet, r, c):
            f, n = counts[key]["f"], counts[key]["n"] - 1
            if not f or any(ix.reads(q, node) for q in peers[key]):
                continue  # those formulas consolidate this value rather than replace it
            ex = _where(sheet, *peers[key][0])
            label = str(ix.value(sheet, r, ix.row_label(sheet, r, c)[0])).strip()
            if key[0] == "stacked":
                name = "structure_stacked_label"
                place = f"in this column labelled {label!r}"
            else:
                name = "structure_label_header"
                head = ix.header(sheet, r, c)
                place = (
                    f"where the row label {label!r} meets the column header "
                    f"{str(ix.value(sheet, head[0], c)).strip()!r}"
                )
            out.emit(
                node,
                name,
                f / (f + n + 1),
                f"{f} of {f + n} other cells {place} are formulas, such as {ex}; this one is a "
                f"fixed number",
            )


# --- sheets with the same layout --------------------------------------------------------------


def _aligned(ix: _Index) -> dict[str, list[str]]:
    """Sheets whose labels and formulas mostly sit at the same addresses."""
    entries: dict[tuple, list[str]] = defaultdict(list)
    sample: dict[str, list[tuple]] = {}
    for sheet, cells in ix.cells.items():
        own = []
        for (r, c), v in sorted(cells.items()):
            k = _kind(v)
            if k == "t":
                e = (r, c, "t", v.strip().casefold())
            elif k == "f":
                e = (r, c, "f", ix.free((sheet, r, c)))
            else:
                continue
            entries[e].append(sheet)
            own.append(e)
        sample[sheet] = own[:SAMPLE]
    if len(sample) < 2:
        return {}
    shared: dict[str, Counter] = {}
    for sheet, own in sample.items():
        counts: Counter = Counter()
        for e in own:
            for other in entries[e]:
                if other != sheet:
                    counts[other] += 1
        shared[sheet] = counts
    out: dict[str, list[str]] = {}
    for sheet, counts in shared.items():
        if len(sample[sheet]) < 6:
            continue  # too little layout to compare
        mates = [
            (n, other)
            for other, n in counts.items()
            if n >= ALIGNED_SHARE * len(sample[sheet])
            and shared[other][sheet] >= ALIGNED_SHARE * len(sample[other])
        ]
        if mates:
            mates.sort(key=lambda m: (-m[0], ix.order[m[1]]))
            out[sheet] = [other for _, other in mates[:ALIGNED_MAX]]
    return out


def _parallel(ix: _Index, out: _Out, nodes, aligned: dict) -> None:
    for node in nodes:
        sheet, r, c = node
        mates = aligned.get(sheet)
        if not mates:
            continue
        k = ix.kind(sheet, r, c)
        if k not in ("n", "f"):
            continue
        formulas: dict[str, list[str]] = defaultdict(list)
        numbers = 0
        for other in mates:
            p = ix.parsed.get((other, r, c))
            if p is not None:
                formulas[ix.free((other, r, c))].append(other)
            elif ix.kind(other, r, c) == "n":
                numbers += 1
        total = sum(map(len, formulas.values()))
        if not total:
            continue
        where = address(r, c)
        if k == "n":
            if any(ix.reads((s, r, c), node) for users in formulas.values() for s in users):
                continue  # a summary sheet that adds this value up
            first = next(iter(formulas.values()))[0]
            out.emit(
                node,
                "structure_parallel_missing",
                total / (total + numbers + 1),
                f"{total} of {total + numbers} sheets with the same layout hold a formula in "
                f"{where}, such as {quote_sheet(first)}!{where} {ix.value(first, r, c)}; "
                f"this one is a fixed number",
            )
            continue
        mine = ix.free(node)
        same = len(formulas.get(mine, ()))
        tpl, users = max(formulas.items(), key=lambda kv: (len(kv[1]), kv[0] == mine))
        if tpl != mine and len(users) > same:
            out.emit(
                node,
                "structure_parallel_mismatch",
                (len(users) - same) / (total + numbers + 1),
                f"{len(users)} of {len(mates)} sheets with the same layout use "
                f"{ix.value(users[0], r, c)} in {where} (as {quote_sheet(users[0])}!{where} "
                f"does), not {ix.value(sheet, r, c)}",
            )
        elif same:
            out.emit(node, "structure_parallel_mismatch", -same / (total + numbers + 1))


# --- what totals add up -----------------------------------------------------------------------


def _operands(ix: _Index, sheet: str, p: Parsed) -> list[tuple[str, int, int]]:
    seen: dict[tuple[str, int, int], None] = {}
    for ref in p.refs:
        target = ix.resolve(sheet, ref)
        if target is None or ref.area > OPERAND_AREA:
            continue
        for r, c in ix.occupied(target, ref):
            seen[target, r, c] = None
    return list(seen)


def _operand_peers(ix: _Index, out: _Out, nodes) -> None:
    wanted = {n for n in nodes if ix.kind(*n) == "n"}
    if not wanted:
        return
    for node, p in ix.parsed.items():
        if not _additive(p):
            continue
        sheet = node[0]
        ops = [q for q in _operands(ix, sheet, p) if q != node]
        if not any(q in wanted for q in ops):
            continue
        numbers = [q for q in ops if ix.kind(*q) == "n"]
        kinds = Counter(ix.role(*q, exact=True) for q in ops if q in ix.parsed)
        if not kinds:
            continue
        role, same = kinds.most_common(1)[0]
        if same < 2 or same < len(numbers):
            continue  # needs several formulas of one kind, outnumbering the fixed numbers
        formulas = [q for q in ops if q in ix.parsed and ix.role(*q, exact=True) == role]
        shown = " and ".join(_where(sheet, *q) for q in formulas[:2])
        more = f" (and {same - 2} more)" if same > 2 else ""
        for q in numbers:
            if q in wanted:
                out.emit(
                    q,
                    "structure_operand_peers",
                    same / (same + len(numbers)),
                    f"{_where(q[0], *node)} ({p.text}) adds this fixed number alongside "
                    f"formulas of one form, {shown}{more}",
                )


def _skipped_peer(ix: _Index, out: _Out, node, p: Parsed) -> None:
    """A total that adds cells of one kind but leaves out a like cell that nothing reads."""
    if not _additive(p) or not _plus_only(p):
        return
    host, hr, hc = node
    lines: dict[tuple[str, bool, int], set[int]] = defaultdict(set)
    for ref in p.refs:
        target = ix.resolve(host, ref)
        if target is None or ref.area != 1:
            continue
        lines[target, True, ref.c1].add(ref.r1)
        lines[target, False, ref.r1].add(ref.c1)
    readers = ix.readers()
    for (sheet, vertical, line), picked in lines.items():

        def at(pos: int, vertical: bool = vertical, line: int = line) -> tuple[int, int]:
            return (pos, line) if vertical else (line, pos)

        roles = {ix.role(sheet, *at(q)) for q in picked}
        if len(roles) != 1 or None in roles:
            continue
        role = roles.pop()
        ordered = sorted(picked)
        lo, hi = ordered[0], ordered[-1]
        skipped: list[int] = []
        if role == ("n",):
            # Listed numbers on a regular step: =B5+B6+B8 skips B7.
            if len(ordered) < 3:
                continue
            step = math.gcd(*(b - a for a, b in zip(ordered, ordered[1:])))
            missing = [q for q in range(lo, hi, step) if q not in picked]
            if missing and all(
                ix.kind(sheet, *at(q)) == "n" and (sheet, *at(q)) not in readers for q in missing
            ):
                skipped = missing
        else:
            own = hr if vertical else hc
            below = sheet == host and (hc if vertical else hr) == line and own > hi
            if len(ordered) == 1 and not (below and own - lo <= 2):
                continue  # one linked cell is a total only right below what it reads
            positions = ix.formulas_on.get((sheet, vertical, line), [])
            covered = [
                ref
                for q in ordered
                for ref in ix.parsed[(sheet, *at(q))].refs
                if ix.resolve(sheet, ref) == sheet
            ]

            def unread_like(q: int) -> bool:
                cell = (sheet, *at(q))
                return (
                    q not in picked
                    and cell not in readers
                    and ix.role(*cell) == role
                    and not any(ref.contains(*cell[1:]) for ref in covered)
                    and not any(
                        ref.contains(*at(x)) for ref in ix.parsed[cell].refs for x in ordered
                    )
                )

            end = own if below else hi
            span = positions[bisect_right(positions, lo) : bisect_left(positions, end)]
            skipped = [q for q in span[:SCAN_LIMIT] if unread_like(q)]
            if role == ("agg", vertical):
                # Walk up through sections that run back to back with the first one added.
                subtotals = ix.subtotals(sheet, vertical, line)
                i = bisect_left(subtotals, (lo,))
                start = subtotals[i][1]
                for q, first, _ in reversed(subtotals[max(0, i - SCAN_LIMIT) : i]):
                    if start - q > 2 or not unread_like(q):
                        break  # a gap (heading, other table) or a subtotal accounted for
                    skipped.append(q)
                    start = first
            skipped.sort()
        if skipped:
            names = [_where(host, sheet, *at(q)) for q in ordered]
            shown = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            gap = ", ".join(_where(host, sheet, *at(q)) for q in skipped[:3])
            like = "a fixed number like them" if role == ("n",) else "the same kind of formula"
            out.emit(
                node,
                "structure_skipped_peer",
                _squash(len(skipped), 0.5),
                f"adds {shown} but not {gap}, which holds {like} and is read by no formula",
            )
            return


def _double_count(ix: _Index, out: _Out, node, p: Parsed) -> None:
    """Adds a cell twice, or adds a subtotal together with cells that subtotal adds.

    Totals that subtract anything are left alone: =SUM(B5:B30)-B10 is a correction.
    """
    if not _additive(p) or not _plus_only(p):
        return
    host = node[0]
    refs = [(ref, ix.resolve(host, ref)) for ref in p.refs]
    for i, (a, sa) in enumerate(refs):
        for b, sb in refs[i + 1 :]:
            if sa is None or sa != sb:
                continue
            r1, r2 = max(a.r1, b.r1), min(a.r2, b.r2)
            c1, c2 = max(a.c1, b.c1), min(a.c2, b.c2)
            if r1 <= r2 and c1 <= c2:
                both = Ref(None, r1, c1, r2, c2).to_a1()
                out.emit(
                    node,
                    "structure_double_count",
                    1.0,
                    f"adds {both} twice, through {a.to_a1()} and {b.to_a1()}",
                )
                return
    for ref, sheet in refs:
        if sheet is None or ref.area < 2 or (ref.c1 != ref.c2 and ref.r1 != ref.r2):
            continue
        vertical = ref.c1 == ref.c2
        line, lo, hi = (ref.c1, ref.r1, ref.r2) if vertical else (ref.r1, ref.c1, ref.c2)
        subtotals = ix.subtotals(sheet, vertical, line)
        i = bisect_left(subtotals, (lo,))
        for q, start, stop in subtotals[i : i + SCAN_LIMIT]:
            if q > hi:
                break
            inner = (sheet, q, line) if vertical else (sheet, line, q)
            if inner != node and start <= hi and lo <= stop:
                ip = ix.parsed[inner]
                first, last = max(lo, start), min(hi, stop)
                cell = (lambda x: (x, line)) if vertical else (lambda x: (line, x))
                both = address(*cell(first)) + (f":{address(*cell(last))}" if last > first else "")
                out.emit(
                    node,
                    "structure_double_count",
                    1.0,
                    f"{ref.to_a1()} includes the subtotal {_where(host, *inner)} ({ip.text}) "
                    f"as well as {both}, which that subtotal already adds",
                )
                return


# --- runs of formulas that read parallel sheets -----------------------------------------------


def _sheet_sequence(
    ix: _Index, out: _Out, node, p: Parsed, forms_memo: dict, aligned: dict
) -> None:
    """A formula in a run that reads the same cells on one same-layout sheet per cell."""
    host, r, c = node

    def forms(n: tuple[str, int, int]) -> tuple:
        hit = forms_memo.get(n)
        if hit is None:
            q = ix.parsed.get(n)
            first = next((ref for ref in q.refs if ref.sheet), None) if q and q.supported else None
            hit = ()
            if first is not None and (target := ix.resolve(n[0], first)) is not None:
                rel, fixed = ix.free(n), _free(q, n[1], n[2], True)
                hit = (rel, fixed, _skeleton(q), target)
            forms_memo[n] = hit
        return hit

    mine = forms(node)
    if not mine:
        return
    mates = set(aligned.get(mine[3], ()))
    for vertical in (True, False):
        around = []
        for d in range(-SEQUENCE_WINDOW, SEQUENCE_WINDOW + 1):
            rr, cc = (r + d, c) if vertical else (r, c + d)
            if d and rr >= 1 and cc >= 1 and (f := forms((host, rr, cc))):
                around.append((d, rr, cc, f))
        for variant in (0, 1):
            votes = Counter(f[variant] for *_, f in around)
            if not votes:
                continue
            form, n = votes.most_common(1)[0]
            members = sorted(a for a in around if a[3][variant] == form)
            sheets = [a[3][3] for a in members]
            distinct = len(set(sheets))
            if n < 3 or distinct < max(3, n - 1) or not mates.intersection(sheets):
                continue  # not a run over sheets that share this sheet's layout
            rep = min(members, key=lambda a: abs(a[0]))
            shown = f"{address(rep[1], rep[2])} ({ix.value(host, rep[1], rep[2])})"
            if mine[variant] != form:
                if mine[2] == rep[3][2]:
                    out.emit(
                        node,
                        "structure_sheet_sequence",
                        _squash(n, 1),
                        f"{n} neighbouring formulas such as {shown} read the same cells on a "
                        f"different sheet each; this one reads other cells ({p.text})",
                    )
                    return
                continue
            # Sheet order: most of the run must step one sheet per cell, so a single
            # wrong neighbour does not hide or move the expected sheet.
            expected = None
            for step in (1, -1):
                offsets = Counter(ix.order[a[3][3]] - step * a[0] for a in members)
                offset, agree = offsets.most_common(1)[0]
                if agree >= 3 and 3 * agree >= 2 * n:
                    expected = offset
                    break
            if expected is not None:
                if expected != ix.order[mine[3]] and 0 <= expected < len(ix.order):
                    name = list(ix.order)[expected]
                    out.emit(
                        node,
                        "structure_sheet_sequence",
                        _squash(n, 1),
                        f"{n} neighbouring formulas such as {shown} step through the sheets "
                        f"in order, so this one should read {quote_sheet(name)} rather than "
                        f"{quote_sheet(mine[3])}",
                    )
                    return
            elif mine[3] in sheets:
                twin = members[sheets.index(mine[3])]
                out.emit(
                    node,
                    "structure_sheet_sequence",
                    _squash(n, 1),
                    f"{n} neighbouring formulas such as {shown} read a different sheet each, "
                    f"but this one reads {quote_sheet(mine[3])} like {address(twin[1], twin[2])}",
                )
                return


# --- literals that shadow shared inputs -------------------------------------------------------


def _trivial(x: float) -> bool:
    if x == int(x):
        return abs(x) < 100 or math.log10(abs(x)).is_integer()
    return x in (0.5, 0.1, 0.01, 0.001)


def _shared_inputs(ix: _Index) -> dict[float, tuple[str, int, int, int]]:
    """Value -> (sheet, row, col, readers) for fixed numbers read by two or more formulas."""
    readers: dict[tuple[str, int, int], set] = defaultdict(set)
    for node, p in ix.parsed.items():
        for ref in p.refs:
            if ref.area == 1:
                target = ix.resolve(node[0], ref)
                if target is not None:
                    readers[target, ref.r1, ref.c1].add(node)
    best: dict[float, tuple[str, int, int, int]] = {}
    for (sheet, r, c), who in readers.items():
        v = ix.value(sheet, r, c)
        if len(who) < 2 or _kind(v) != "n" or not math.isfinite(v) or _trivial(v):
            continue
        hit = best.get(float(v))
        if hit is None or len(who) > hit[3]:
            best[float(v)] = (sheet, r, c, len(who))
    return best


def _literal_shadow(ix: _Index, out: _Out, node, p: Parsed, inputs: dict) -> None:
    host = node[0]
    for x in p.numbers:
        hit = inputs.get(x) if x is not None else None
        if hit is None:
            continue
        sheet, r, c, n = hit
        if any(ix.resolve(host, ref) == sheet and ref.contains(r, c) for ref in p.refs):
            continue
        out.emit(
            node,
            "structure_literal_shadow",
            _squash(n, 2),
            f"uses the fixed value {x:g}, which {n} formulas read from {_where(host, sheet, r, c)}",
        )
        return


# --- one reference away from a common formula elsewhere ---------------------------------------


def _near_index(ix: _Index) -> tuple[dict, dict]:
    positions: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for (sheet, r, c), p in ix.parsed.items():
        if p.supported and len(p.refs) >= 2:
            positions[sheet, p.template].append((r, c))
    groups: dict[tuple, list[tuple[str, list]]] = defaultdict(list)
    for (sheet, tpl), where in positions.items():
        if len(where) >= NEAR_MIN:
            r, c = where[0]
            groups[sheet, _skeleton(ix.parsed[sheet, r, c])].append((tpl, where))
    for key, items in groups.items():
        items.sort(key=lambda t: -len(t[1]))
        del items[NEAR_GROUP:]
    return positions, groups


def _near_miss(ix: _Index, out: _Out, node, p: Parsed, index: tuple[dict, dict]) -> None:
    positions, groups = index
    sheet, r, c = node
    if not p.supported or len(p.refs) < 2 or len(positions.get((sheet, p.template), ())) != 1:
        return
    window = {(r + d, c) for d in range(-NEAR_WINDOW, NEAR_WINDOW + 1)}
    window |= {(r, c + d) for d in range(-NEAR_WINDOW, NEAR_WINDOW + 1)}
    for tpl, where in groups.get((sheet, _skeleton(p)), ()):
        if window.intersection(where):
            continue  # a nearby copy: the neighbourhood comparison already covers it
        r0, c0 = min(where, key=lambda q: abs(q[0] - r) + abs(q[1] - c))
        theirs = [ref.shifted(r - r0, c - c0) for ref in ix.parsed[sheet, r0, c0].refs]
        diff = [
            (a, b)
            for a, b in zip(p.refs, theirs)
            if (a.sheet or "").casefold() != (b.sheet or "").casefold()
            or a.flags != b.flags
            or (a.r1, a.c1, a.r2, a.c2) != (b.r1, b.c1, b.r2, b.c2)
        ]
        if len(diff) != 1:
            continue
        a, b = diff[0]
        if a.area != 1 or b.area != 1 or (a.r1, a.c1) == (b.r1, b.c1):
            continue
        if abs(a.r1 - b.r1) > 2 or abs(a.c1 - b.c1) > 2:
            continue
        if ix.resolve(sheet, a) != ix.resolve(sheet, b):
            continue
        n = len(where)
        out.emit(
            node,
            "structure_near_miss",
            _squash(n, NEAR_MIN),
            f"{n} formulas on this sheet such as {address(r0, c0)} ({ix.value(sheet, r0, c0)}) "
            f"have the same form; copied here they would read {b.to_a1()} where this one "
            f"reads {a.to_a1()}",
        )
        return


def signals(
    book: Book, keys: Iterable[Key]
) -> dict[Key, tuple[tuple[float, ...], tuple[str, ...]]]:
    """Structural evidence for each requested cell, in NAMES order with plain-English notes.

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
        nodes = sorted(n for n in wanted if n[0] in ix.cells)
        aligned = _aligned(ix)
        _line_template(ix, out, nodes)
        _roles(ix, out, nodes)
        _parallel(ix, out, nodes, aligned)
        _operand_peers(ix, out, nodes)
        mine = [(n, ix.parsed[n]) for n in nodes if n in ix.parsed]
        if mine:
            inputs = _shared_inputs(ix)
            near = _near_index(ix)
            forms: dict = {}
            for node, p in mine:
                _skipped_peer(ix, out, node, p)
                _double_count(ix, out, node, p)
                _sheet_sequence(ix, out, node, p, forms, aligned)
                _literal_shadow(ix, out, node, p, inputs)
                _near_miss(ix, out, node, p, near)
    result = {}
    for node, same in wanted.items():
        notes = out.notes.get(node, {})
        row = (tuple(out.values[node]), tuple(notes[name] for name in NAMES if name in notes))
        result.update(dict.fromkeys(same, row))
    return result
