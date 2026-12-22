"""Per-cell anomaly features for formula cells in an in-memory workbook.

A Book maps (sheet name, uppercase A1 address) to a non-empty value; formula
strings start with '='. ``extract`` returns one FeatureRow for every formula
cell, plus numeric constants and blank positions that sit between repeated
copies of one formula (likely pasted values or deleted formulas).

Each cell is compared with its neighbours along the dominant axis (the row or
column whose nearby formulas share one relative template, with the target
masked out). Formulas are parsed, never evaluated.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from difflib import SequenceMatcher

from miscell.context import EXTRA, add_context
from miscell.formulas import Parsed, Ref, address, parse, split_address, translate

Book = dict[tuple[str, str], "str | int | float | bool"]
Key = tuple[str, str]

WINDOW = 4  # neighbours inspected on each side along an axis
MAX_GAP = 3  # widest run of non-formula cells treated as a hole in a formula run
EXPAND_LIMIT = 4096  # ranges larger than this are intersected with occupied cells
DEPENDENT_CAP = 1000  # transitive dependent search stops here
RANGE_NODE_MIN = 32  # ranges with this many occupied cells share one graph node
LABEL_SPAN = 30  # how far left/up to look for a "Total" label

AGGREGATES = frozenset(
    {"SUM", "SUBTOTAL", "AVERAGE", "COUNT", "COUNTA", "MIN", "MAX", "PRODUCT", "AGGREGATE"}
)
_TOTAL_LABEL = re.compile(r"\b(total|totals|subtotal|sum|grand|net|overall)\b", re.IGNORECASE)

FEATURE_NAMES: tuple[str, ...] = (
    # what the cell is
    "is_formula",
    "is_number",
    "is_blank",
    "unsupported",
    # neighbourhood consensus along the dominant axis (target masked)
    "axis",  # +1 along a row, -1 down a column, 0 no repeated neighbour
    "consensus",  # share of neighbouring formulas using the majority template
    "coverage",  # share of neighbouring positions using the majority template
    "both_sides",
    "mode_match",  # +1 same template as majority, -1 different, 0 no majority
    "prev_match",
    "next_match",
    "other_consensus",
    "other_match",
    "run_boundary",  # majority copies only on one side: start or end of a run
    "template_freq",
    "mode_freq",
    # difference from the majority formula copied to this position
    "shape_distance",
    "op_changes",
    "sign_flip",
    "func_change",
    "ref_count_delta",
    "ref_moved",
    "shift_along",
    "shift_across",
    "anchor_change",
    "sheet_change",
    "range_size_delta",
    "const_change",
    "operand_swap",
    # properties of the formula itself
    "n_refs",
    "n_tokens",
    "literal_count",
    "cross_sheet",
    "abs_ref_frac",
    "ref_blank_frac",
    "ref_text_frac",
    "bad_ref",
    "self_ref",
    "dynamic_ref",
    # legitimate exceptions: totals and block edges
    "aggregate",
    "agg_covers_block",
    "agg_skipped",
    "total_label",
    "expected_hits_empty",  # copied formula would read a header/blank (worst reference)
    "bottom_edge",  # last number/formula in its column, where totals sit
    # graph
    "dependents",
    "precedents",
)
EXTENDED_NAMES = FEATURE_NAMES + EXTRA
_INDEX = {name: i for i, name in enumerate(EXTENDED_NAMES)}


@dataclass(frozen=True)
class FeatureRow:
    values: tuple[float, ...]  # FEATURE_NAMES order, each finite in [-1, 1]
    reasons: tuple[str, ...]  # visible evidence for findings; empty when nothing stands out
    supported: bool
    dependents: int  # transitive downstream cells, capped at DEPENDENT_CAP
    kind: str = "formula"  # formula | number | blank
    axis: str = ""  # "row", "column" or "" (dominant comparison axis)
    expected: str | None = None  # majority formula copied to this cell, if any
    precedents: int = 0  # direct precedent cells; ranges count their occupied cells

    def get(self, name: str) -> float:
        return self.values[_INDEX[name]]


def _squash(x: float, scale: float = 1.0) -> float:
    return x / (abs(x) + scale)


def _log_scale(n: int, cap: int) -> float:
    return min(1.0, math.log1p(max(n, 0)) / math.log1p(cap))


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_formula(v: object) -> bool:
    return isinstance(v, str) and v.startswith("=")


class _Workbook:
    """Indexed view of a Book: positions, parsed formulas and reference resolution."""

    def __init__(self, book: Book):
        self.cells: dict[str, dict[tuple[int, int], object]] = defaultdict(dict)
        self.sheet_names: dict[str, str] = {}
        for (sheet, addr), value in book.items():
            self.sheet_names.setdefault(sheet.casefold(), sheet)
            self.cells[sheet][split_address(addr.upper())] = value
        self.parsed: dict[tuple[str, int, int], Parsed] = {}
        self.template_counts: dict[str, Counter[str]] = {}
        self.bottom: dict[tuple[str, int], int] = {}  # last number/formula row per column
        for sheet, cells in self.cells.items():
            counts: Counter[str] = Counter()
            for (r, c), v in cells.items():
                if _is_formula(v):
                    p = parse(v, r, c)
                    self.parsed[(sheet, r, c)] = p
                    counts[p.template] += 1
            self.template_counts[sheet] = counts
            for (r, c), v in cells.items():
                if _is_number(v) or _is_formula(v):
                    self.bottom[(sheet, c)] = max(r, self.bottom.get((sheet, c), r))
        self._expansions: dict[tuple, tuple[tuple[str, int, int], ...]] = {}
        self._profiles: dict[tuple, tuple[float, float]] = {}

    def value(self, sheet: str, r: int, c: int) -> object:
        return self.cells[sheet].get((r, c)) if sheet in self.cells else None

    def template(self, sheet: str, r: int, c: int) -> str | None:
        p = self.parsed.get((sheet, r, c))
        return p.template if p is not None else None

    def resolve_sheet(self, host: str, ref: Ref) -> str | None:
        if ref.sheet is None:
            return host
        return self.sheet_names.get(ref.sheet.casefold())

    def expand(self, sheet: str, ref: Ref) -> tuple[tuple[str, int, int], ...]:
        """Occupied cells inside ref (bounded work: big ranges scan occupied cells)."""
        key = (sheet, ref.r1, ref.c1, ref.r2, ref.c2)
        hit = self._expansions.get(key)
        if hit is not None:
            return hit
        cells = self.cells.get(sheet, {})
        if ref.area <= EXPAND_LIMIT:
            out = tuple(
                (sheet, r, c)
                for r in range(ref.r1, ref.r2 + 1)
                for c in range(ref.c1, ref.c2 + 1)
                if (r, c) in cells
            )
        else:
            out = tuple((sheet, r, c) for (r, c) in cells if ref.contains(r, c))
        self._expansions[key] = out
        return out

    def ref_profile(self, sheet: str, ref: Ref) -> tuple[float, float] | None:
        """(blank fraction, text fraction) of the cells a ref covers; None if too large."""
        if ref.area > EXPAND_LIMIT:
            return None
        if not ref.in_bounds():
            return 1.0, 0.0
        key = (sheet, ref.r1, ref.c1, ref.r2, ref.c2)
        hit = self._profiles.get(key)
        if hit is None:
            cells = self.expand(sheet, ref)
            values = [self.cells[s][(r, c)] for s, r, c in cells]
            text = sum(1 for v in values if not _is_number(v) and not _is_formula(v))
            hit = self._profiles[key] = (1 - len(cells) / ref.area, text / ref.area)
        return hit


@dataclass
class _Axis:
    name: str  # "row" or "column"
    mode: str | None = None
    support: int = 0
    formulas: int = 0
    positions: int = 0
    both_sides: bool = False
    prev_tpl: str | None = None
    next_tpl: str | None = None
    rep: tuple[int, int] | None = None  # nearest neighbour using the mode
    target_matches: bool = False

    @property
    def consensus(self) -> float:
        return self.support / self.formulas if self.formulas else 0.0

    @property
    def coverage(self) -> float:
        return self.support / self.positions if self.positions else 0.0


def _scan_axis(wb: _Workbook, sheet: str, r: int, c: int, vertical: bool, target: str | None) -> _Axis:
    ax = _Axis("column" if vertical else "row")
    votes: dict[str, float] = defaultdict(float)
    seen: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)  # tpl -> (dist, side, r, c)
    for side in (-1, 1):
        for d in range(1, WINDOW + 1):
            rr, cc = (r + side * d, c) if vertical else (r, c + side * d)
            if rr < 1 or cc < 1:
                break
            ax.positions += 1
            tpl = wb.template(sheet, rr, cc)
            if d == 1:
                if side < 0:
                    ax.prev_tpl = tpl
                else:
                    ax.next_tpl = tpl
            if tpl is None:
                continue
            ax.formulas += 1
            votes[tpl] += 1.0 / d
            seen[tpl].append((d, side, rr, cc))
    if votes:
        ax.mode = max(votes, key=lambda t: (votes[t], len(seen[t])))
        hits = seen[ax.mode]
        ax.support = len(hits)
        ax.both_sides = {s for _, s, _, _ in hits} == {-1, 1}
        _, _, rr, cc = min(hits)
        ax.rep = (rr, cc)
        ax.target_matches = target == ax.mode
    return ax


def _match(tpl: str | None, target: str | None) -> float:
    if tpl is None:
        return 0.0
    return 1.0 if tpl == target else -1.0


@dataclass
class _Diff:
    shape_distance: float = 0.0
    op_changes: int = 0
    sign_flip: bool = False
    sign_text: str = ""
    op_text: str = ""
    func_change: str = ""
    ref_count_delta: int = 0
    ref_moved: float = 0.0
    shift_along: int = 0
    shift_across: int = 0
    anchor_change: float = 0.0
    sheet_change: str = ""
    range_size_delta: float = 0.0
    range_text: str = ""
    const_change: str = ""
    operand_swap: bool = False
    moved_text: tuple[str, ...] = ()


def _ref_key(wb: _Workbook, host: str, ref: Ref) -> tuple:
    sheet = wb.resolve_sheet(host, ref) or (ref.sheet or "").casefold()
    return (sheet, ref.r1, ref.c1, ref.r2, ref.c2)


def _diff(
    wb: _Workbook, sheet: str, target: Parsed, rep: Parsed, shift: tuple[int, int], vertical: bool
) -> _Diff:
    """Compare the target with the representative neighbour's formula copied onto it."""
    out = _Diff()
    t_items, e_items = target.items, rep.items
    matcher = SequenceMatcher(None, [i.key for i in t_items], [i.key for i in e_items], autojunk=False)
    out.shape_distance = 1.0 - matcher.ratio()
    t_refs, e_refs = target.refs, tuple(r.shifted(*shift) for r in rep.refs)
    out.ref_count_delta = len(t_refs) - len(e_refs)
    pairs: list[tuple[Ref, Ref]] = []
    nums: list[tuple[float, float]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for a, b in zip(t_items[i1:i2], e_items[j1:j2]):
                if a.ref is not None and b.ref is not None:
                    pairs.append((a.ref, b.ref.shifted(*shift)))
                elif a.num is not None and b.num is not None and a.num != b.num:
                    nums.append((a.num, b.num))
            continue
        t_ops = [i.value for i in t_items[i1:i2] if i.kind == "op"]
        e_ops = [i.value for i in e_items[j1:j2] if i.kind == "op"]
        out.op_changes += max(len(t_ops), len(e_ops))
        if tag == "replace" and len(t_ops) == len(e_ops):
            for a, b in zip(t_ops, e_ops):
                if {a, b} == {"+", "-"}:
                    out.sign_flip, out.sign_text = True, f"sign '{b}' became '{a}'"
                elif a != b:
                    out.op_text = out.op_text or f"operator '{b}' became '{a}'"
        if "u-" in t_ops and "u-" not in e_ops:
            out.sign_flip, out.sign_text = True, "extra leading minus"
        elif "u-" in e_ops and "u-" not in t_ops:
            out.sign_flip, out.sign_text = True, "missing leading minus"
        t_funcs = [i.value for i in t_items[i1:i2] if i.kind == "func"]
        e_funcs = [i.value for i in e_items[j1:j2] if i.kind == "func"]
        if t_funcs != e_funcs:
            out.func_change = (
                f"function {'/'.join(t_funcs) or 'none'} instead of {'/'.join(e_funcs) or 'none'}"
            )
        if len([i for i in t_items[i1:i2] if i.kind == "num"]) != len(
            [i for i in e_items[j1:j2] if i.kind == "num"]
        ):
            out.const_change = out.const_change or "different number of constants"
    if nums:
        a, b = nums[0]
        out.const_change = f"constant {a:g} instead of {b:g}"

    moved = 0
    anchors = 0
    texts: list[str] = []
    best_shift = (0, 0)
    for t, e in pairs:
        if t.flags != e.flags:
            anchors += 1
        tk, ek = _ref_key(wb, sheet, t), _ref_key(wb, sheet, e)
        if tk == ek:
            continue
        moved += 1
        if tk[0] != ek[0]:
            out.sheet_change = f"sheet {t.sheet or sheet} instead of {e.sheet or sheet}"
        if t.area != e.area:
            delta = math.log2(t.area / e.area)
            if abs(delta) > abs(out.range_size_delta):
                out.range_size_delta = delta
                out.range_text = f"range {t.to_a1()} ({t.area} cells) instead of {e.to_a1()} ({e.area})"
        dr = max((t.r1 - e.r1, t.r2 - e.r2), key=abs)
        dc = max((t.c1 - e.c1, t.c2 - e.c2), key=abs)
        along, across = (dr, dc) if vertical else (dc, dr)
        if abs(along) + abs(across) > abs(best_shift[0]) + abs(best_shift[1]):
            best_shift = (along, across)
        if len(texts) < 2:
            texts.append(f"{t.to_a1()} instead of {e.to_a1()}")
    if pairs:
        out.ref_moved = moved / len(pairs)
        out.anchor_change = anchors / len(pairs)
    out.shift_along, out.shift_across = best_shift
    out.moved_text = tuple(texts)
    t_keys = [_ref_key(wb, sheet, r) for r in t_refs]
    e_keys = [_ref_key(wb, sheet, r) for r in e_refs]
    out.operand_swap = len(t_keys) >= 2 and t_keys != e_keys and sorted(t_keys) == sorted(e_keys)
    return out


def _total_label(wb: _Workbook, sheet: str, r: int, c: int) -> bool:
    cells = wb.cells[sheet]
    for d in range(1, LABEL_SPAN + 1):
        for pos in ((r, c - d), (r - d, c)):
            v = cells.get(pos)
            if isinstance(v, str) and not v.startswith("=") and _TOTAL_LABEL.search(v):
                return True
    return False


def _block_kind(wb: _Workbook, sheet: str, r: int, c: int) -> str | None:
    """What a total would add up here: "number", a formula template, or None.

    Aggregates (subtotals) end a block. Year-like integers (1900-2100) only
    count below another number or formula, so a numeric year header is not
    mistaken for data a total has skipped.
    """
    v = wb.value(sheet, r, c)
    if _is_number(v):
        if isinstance(v, int) and 1900 <= v <= 2100:
            above = wb.value(sheet, r - 1, c)
            if not (_is_number(above) or _is_formula(above)):
                return None
        # A number pasted inside a formula run is its own finding, not data.
        return None if _hole_axis(wb, sheet, r, c) else "number"
    p = wb.parsed.get((sheet, r, c))
    if p is None or set(p.functions) & AGGREGATES:
        return None
    return p.template


def _aggregate_check(wb: _Workbook, sheet: str, r: int, c: int, p: Parsed) -> tuple[bool, bool, int, str]:
    """(is aggregate, covers its block, skipped cells, evidence) for a row or column total.

    A cell is skipped when it continues the summed block, directly after the
    range end (towards the total) or directly before the range start.
    """
    if not set(p.functions) & AGGREGATES:
        return False, False, 0, ""
    for ref in p.refs:
        if ref.area < 2 or wb.resolve_sheet(sheet, ref) != sheet:
            continue
        if ref.c1 == ref.c2 == c and ref.r2 < r:
            vertical = True
        elif ref.r1 == ref.r2 == r and ref.c2 < c:
            vertical = False
        else:
            continue
        lo, hi, me = (ref.r1, ref.r2, r) if vertical else (ref.c1, ref.c2, c)

        def at(i: int, vertical: bool = vertical) -> tuple[int, int]:
            return (i, c) if vertical else (r, i)

        def kind(i: int) -> str | None:
            return _block_kind(wb, sheet, *at(i))

        def name(i: int) -> str:
            return address(*at(i))

        end_kind, start_kind = kind(hi), kind(lo)
        after = hi + 1
        while after < me and end_kind is not None and kind(after) == end_kind:
            after += 1
        before = lo - 1
        while before >= 1 and start_kind is not None and kind(before) == start_kind:
            before -= 1
        skipped = (after - hi - 1) + (lo - before - 1)
        evidence = ""
        if after > hi + 1:
            evidence = f"{ref.to_a1()} stops before {name(hi + 1)}, next to the total"
        elif before < lo - 1:
            evidence = f"{ref.to_a1()} starts after {name(lo - 1)} in the same block"
        return True, skipped == 0, skipped, evidence
    return True, False, 0, ""


def _dependents_graph(wb: _Workbook) -> tuple[dict, dict]:
    """Direct precedents and dependents between occupied cells.

    Cells are (sheet, row, col). A large range becomes one shared node
    ("", sheet, r1, c1, r2, c2) between its cells and the formulas reading it,
    so many formulas over one column do not create quadratic edges.
    """
    precedents: dict[tuple, set] = {}
    dependents: dict[tuple, set] = defaultdict(set)
    for node, p in wb.parsed.items():
        sheet = node[0]
        prec: set = set()
        for ref in p.refs:
            target = wb.resolve_sheet(sheet, ref)
            if target is None:
                continue
            members = wb.expand(target, ref)
            if len(members) < RANGE_NODE_MIN:
                prec.update(members)
                continue
            shared = ("", target, ref.r1, ref.c1, ref.r2, ref.c2)
            if shared not in precedents:
                precedents[shared] = set(members)
                for q in members:
                    dependents[q].add(shared)
            prec.add(shared)
        prec.discard(node)
        precedents[node] = prec
        for q in prec:
            dependents[q].add(node)
    return precedents, dependents


def _bfs_downstream(node: tuple, start: set, dependents: dict) -> int:
    """Distinct downstream cells (range nodes are not counted), capped."""
    seen = {node}
    queue: deque = deque()
    cells = 0
    for n in start:
        if n not in seen:
            seen.add(n)
            queue.append(n)
            cells += len(n) == 3
    while queue and cells < DEPENDENT_CAP:
        for nxt in dependents.get(queue.popleft(), ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
                cells += len(nxt) == 3
                if cells >= DEPENDENT_CAP:
                    break
    return min(cells, DEPENDENT_CAP)


def _is_acyclic(precedents: dict, dependents: dict) -> bool:
    indegree = {n: sum(1 for q in prec if q in precedents) for n, prec in precedents.items()}
    queue = deque(n for n, d in indegree.items() if d == 0)
    done = 0
    while queue:
        done += 1
        for m in dependents.get(queue.popleft(), ()):
            indegree[m] -= 1
            if indegree[m] == 0:
                queue.append(m)
    return done == len(indegree)


class _Downstream:
    """Transitive dependent counts, capped at DEPENDENT_CAP.

    In an acyclic graph a cell with exactly one direct dependent has one more
    downstream cell than that dependent, so chains (running totals, weight
    updates) are counted once and memoised.
    """

    def __init__(self, precedents: dict, dependents: dict):
        self.dependents = dependents
        self.acyclic = _is_acyclic(precedents, dependents)
        self.memo: dict[tuple[str, int, int], int] = {}

    def count(self, node: tuple[str, int, int], direct: set | None = None) -> int:
        if direct is not None or not self.acyclic:
            start = self.dependents.get(node, set()) if direct is None else direct
            return _bfs_downstream(node, start, self.dependents) if start else 0
        chain = []
        cur = node
        while cur not in self.memo and len(self.dependents.get(cur, ())) == 1:
            chain.append(cur)
            cur = next(iter(self.dependents[cur]))
        if cur not in self.memo:
            start = self.dependents.get(cur, set())
            self.memo[cur] = _bfs_downstream(cur, start, self.dependents) if start else 0
        total = self.memo[cur]
        for n in reversed(chain):
            child = next(iter(self.dependents[n]))
            total = self.memo[n] = min(DEPENDENT_CAP, total + (len(child) == 3))
        return self.memo[node]


def _blank_dependents(wb: _Workbook, sheet: str, r: int, c: int) -> set:
    """Formulas whose references cover an unoccupied cell."""
    return {
        q
        for q, qp in wb.parsed.items()
        if any(ref.contains(r, c) and wb.resolve_sheet(q[0], ref) == sheet for ref in qp.refs)
    }


def _hole_axis(wb: _Workbook, sheet: str, r: int, c: int) -> tuple[int, int] | None:
    """A formula copy beside (r, c) when one template runs on both sides of it.

    The template must appear within WINDOW on each side and fill distances 1
    and 2 on at least one side, so alternating input/formula columns do not
    count as holes.
    """
    for vertical in (True, False):
        sides: list[dict[str, list[int]]] = []
        for side in (-1, 1):
            found: dict[str, list[int]] = defaultdict(list)
            for d in range(1, WINDOW + 1):
                rr, cc = (r + side * d, c) if vertical else (r, c + side * d)
                tpl = wb.template(sheet, rr, cc) if rr >= 1 and cc >= 1 else None
                if tpl is not None:
                    found[tpl].append(d)
            sides.append(found)
        for tpl in sides[0].keys() & sides[1].keys():
            if any(ds[:2] == [1, 2] for ds in (sides[0][tpl], sides[1][tpl])):
                d, side = min((d, side) for side, ds in zip((-1, 1), sides) for d in ds[tpl])
                return (r + side * d, c) if vertical else (r, c + side * d)
    return None


def _candidates(wb: _Workbook) -> set[tuple[str, int, int]]:
    """Numbers and blanks sitting inside a run of copies of one formula."""
    found: set[tuple[str, int, int]] = set()
    for sheet, cells in wb.cells.items():
        spots = {pos for pos, v in cells.items() if _is_number(v)}
        for _, r, c in (k for k in wb.parsed if k[0] == sheet):
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                for d in range(1, MAX_GAP + 1):
                    pos = (r + dr * d, c + dc * d)
                    if pos[0] >= 1 and pos[1] >= 1 and pos not in cells:
                        spots.add(pos)
        for r, c in spots:
            rep = _hole_axis(wb, sheet, r, c)
            if rep is None:
                continue
            if (r, c) in cells or _expected_touches_data(wb, sheet, (r, c), rep):
                found.add((sheet, r, c))
    return found


def _expected_touches_data(wb: _Workbook, sheet: str, at: tuple[int, int], rep: tuple[int, int]) -> bool:
    """A blank only counts if the copied formula would read something there."""
    p = wb.parsed[(sheet, *rep)]
    shift = (at[0] - rep[0], at[1] - rep[1])
    for ref in p.refs:
        moved = ref.shifted(*shift)
        target = wb.resolve_sheet(sheet, moved)
        if target is not None and moved.in_bounds() and wb.expand(target, moved):
            return True
    return False


def _row_for(
    wb: _Workbook,
    node: tuple[str, int, int],
    precedents: dict,
    downstream: _Downstream,
    extended: bool = False,
    inside_run: bool = False,
) -> FeatureRow:
    sheet, r, c = node
    value = wb.value(sheet, r, c)
    p = wb.parsed.get(node)
    kind = "formula" if p is not None else ("number" if _is_number(value) else "blank")
    target_tpl = p.template if p is not None else None
    names = EXTENDED_NAMES if extended else FEATURE_NAMES
    f = dict.fromkeys(names, 0.0)
    reasons: list[str] = []
    f["is_formula"] = float(kind == "formula")
    f["is_number"] = float(kind == "number")
    f["is_blank"] = float(kind == "blank")

    col_ax = _scan_axis(wb, sheet, r, c, True, target_tpl)
    row_ax = _scan_axis(wb, sheet, r, c, False, target_tpl)
    # Prefer an axis the target is consistent with; otherwise the strongest majority.
    ranked = sorted(
        (col_ax, row_ax),
        key=lambda a: (a.target_matches and a.support > 0, a.support, a.name == "column"),
        reverse=True,
    )
    dom, other = ranked
    vertical = dom.name == "column"
    has_mode = dom.mode is not None
    if has_mode:
        f["axis"] = -1.0 if vertical else 1.0
        f["consensus"] = dom.consensus
        f["coverage"] = dom.coverage
        f["both_sides"] = float(dom.both_sides)
        f["mode_match"] = 1.0 if dom.target_matches else -1.0
        f["run_boundary"] = float(not dom.both_sides)
        f["mode_freq"] = _log_scale(wb.template_counts[sheet][dom.mode] - dom.target_matches, 64)
    f["prev_match"] = _match(dom.prev_tpl, target_tpl)
    f["next_match"] = _match(dom.next_tpl, target_tpl)
    f["other_consensus"] = other.consensus
    f["other_match"] = (1.0 if other.target_matches else -1.0) if other.mode else 0.0

    expected = None
    diff = _Diff()
    rep_parsed = None
    if has_mode and dom.rep is not None:
        rep_parsed = wb.parsed[(sheet, *dom.rep)]
        shift = (r - dom.rep[0], c - dom.rep[1])
        expected = translate(rep_parsed.text, address(*dom.rep), address(r, c))
        profiles = [
            wb.ref_profile(wb.resolve_sheet(sheet, ref) or "", ref.shifted(*shift))
            for ref in rep_parsed.refs
        ]
        profiles = [x for x in profiles if x is not None]
        if profiles:
            f["expected_hits_empty"] = max(min(1.0, b + t) for b, t in profiles)
        if p is not None and not dom.target_matches and p.items and rep_parsed.items:
            diff = _diff(wb, sheet, p, rep_parsed, shift, vertical)

    f["shape_distance"] = diff.shape_distance
    f["op_changes"] = _squash(diff.op_changes)
    f["sign_flip"] = float(diff.sign_flip)
    f["func_change"] = float(bool(diff.func_change))
    f["ref_count_delta"] = _squash(diff.ref_count_delta)
    f["ref_moved"] = diff.ref_moved
    f["shift_along"] = _squash(diff.shift_along)
    f["shift_across"] = _squash(diff.shift_across)
    f["anchor_change"] = diff.anchor_change
    f["sheet_change"] = float(bool(diff.sheet_change))
    f["range_size_delta"] = _squash(diff.range_size_delta)
    f["const_change"] = float(bool(diff.const_change))
    f["operand_swap"] = float(diff.operand_swap)

    supported = True
    agg_evidence = ""
    if p is not None:
        supported = p.supported
        f["unsupported"] = float(not p.supported)
        f["template_freq"] = _log_scale(wb.template_counts[sheet][p.template] - 1, 64)
        refs = p.refs
        f["n_refs"] = _squash(len(refs), 3)
        f["n_tokens"] = _squash(len(p.items), 12)
        f["literal_count"] = _squash(len(p.numbers), 2)
        f["dynamic_ref"] = float(any(fn in ("INDIRECT", "OFFSET") for fn in p.functions))
        if refs:
            f["cross_sheet"] = sum(
                1 for ref in refs if wb.resolve_sheet(sheet, ref) not in (sheet,)
            ) / len(refs)
            f["abs_ref_frac"] = sum(sum(ref.flags) for ref in refs) / (4 * len(refs))
            profiles = [
                wb.ref_profile(s, ref)
                for ref in refs
                if (s := wb.resolve_sheet(sheet, ref)) is not None
            ]
            profiles = [x for x in profiles if x is not None]
            if profiles:
                f["ref_blank_frac"] = sum(b for b, _ in profiles) / len(profiles)
                f["ref_text_frac"] = sum(t for _, t in profiles) / len(profiles)
        missing = sorted({ref.sheet for ref in refs if wb.resolve_sheet(sheet, ref) is None})
        if missing or p.errors:
            f["bad_ref"] = 1.0
            reasons.append(
                f"refers to missing sheet {missing[0]}" if missing else f"contains {p.errors[0]}"
            )
        if any(ref.contains(r, c) and wb.resolve_sheet(sheet, ref) == sheet for ref in refs):
            f["self_ref"] = 1.0
            reasons.append("refers to itself (circular)")
        is_agg, covers, skipped, agg_evidence = _aggregate_check(wb, sheet, r, c, p)
        f["aggregate"] = float(is_agg)
        f["agg_covers_block"] = float(covers)
        f["agg_skipped"] = _squash(skipped)
        if not p.supported:
            reasons.append(f"unsupported: {p.problem}")
    f["total_label"] = float(_total_label(wb, sheet, r, c))
    f["bottom_edge"] = float(r >= wb.bottom.get((sheet, c), 0))

    # Evidence for findings. A run boundary explained by a total or by the copied
    # formula reading headers/blanks is a legitimate exception, not a finding.
    legit = (
        f["run_boundary"] == 1.0
        and (f["agg_covers_block"] == 1.0 or f["expected_hits_empty"] >= 0.5)
    )
    if has_mode and not dom.target_matches and dom.support >= 2 and not legit:
        where = f"({dom.support}/{dom.formulas} {dom.name} neighbours)"
        if kind == "number":
            reasons.insert(0, f"number {value!r} instead of formula {expected} {where}")
        elif kind == "blank":
            reasons.insert(0, f"blank instead of formula {expected} {where}")
        else:
            detail = [
                diff.sign_text,
                diff.op_text,
                diff.func_change,
                diff.sheet_change,
                diff.range_text,
                diff.const_change,
                "operands swapped" if diff.operand_swap else "",
                *(() if diff.range_text or diff.operand_swap else diff.moved_text),
            ]
            if diff.anchor_change and not diff.moved_text:
                detail.append("different $ anchors")
            reasons.insert(0, f"expected {expected} {where}")
            reasons[1:1] = [d for d in detail if d]
    if agg_evidence:
        reasons.append(agg_evidence)

    prec = precedents.get(node, set())
    n_prec = sum(1 if len(q) == 3 else len(precedents[q]) for q in prec)
    if kind == "blank":
        n_dep = downstream.count(node, _blank_dependents(wb, sheet, r, c))
    else:
        n_dep = downstream.count(node)
    f["dependents"] = _log_scale(n_dep, DEPENDENT_CAP)
    f["precedents"] = _log_scale(n_prec, 256)

    if extended:
        add_context(f, reasons, wb, node, dom, rep_parsed, value, inside_run, AGGREGATES)
    values = tuple(
        max(-1.0, min(1.0, v)) if math.isfinite(v) else 0.0 for v in (f[n] for n in names)
    )
    return FeatureRow(
        values=values,
        reasons=tuple(dict.fromkeys(reasons)),
        supported=supported,
        dependents=n_dep,
        kind=kind,
        axis=dom.name if has_mode else "",
        expected=expected,
        precedents=n_prec,
    )


def extract(book: Book, *, keys: set[Key] | None = None, extended=False) -> dict[Key, FeatureRow]:
    """Use full book context. The extended schema also considers every literal number."""
    if not book:
        return {}
    wb = _Workbook(book)
    precedents, dependents = _dependents_graph(wb)
    downstream = _Downstream(precedents, dependents)
    holes = _candidates(wb)
    nodes = set(wb.parsed) | holes
    if extended:
        nodes.update((s,r,c) for s,cells in wb.cells.items() for (r,c),v in cells.items() if _is_number(v))
    if keys is not None:
        nodes.intersection_update((sheet,*split_address(addr)) for sheet,addr in keys)
    return {
        (sheet, address(r, c)): _row_for(wb, (sheet, r, c), precedents, downstream, extended, (sheet,r,c) in holes)
        for sheet, r, c in sorted(nodes)
    }
