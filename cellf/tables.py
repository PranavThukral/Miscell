"""Table-level numeric evidence that a fixed number was once computed.

The signals look past the 4-cell window used in features.py and context.py, at
the table a number sits in: relations that repeat on other rows or columns,
rates and shares, block totals across blank lines, totals and formulas
elsewhere on the same line, copies of what neighbouring formulas would read,
runs of copies, and numbers that match a number or total stored far away.

Only literal numbers are compared. Formulas are parsed for structure (which
cells a copy would read, is it a SUM of one range) but never evaluated, and
formula cells carry no value here. Work is bounded per line and vectorised, so
100,000 cells stay practical.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .formulas import address, parse, parse_ref, split_address

NAMES = (
    "table_relation_add",  # x = a + b or a - b after both on its line, repeated on other lines
    "table_relation_mul",  # x = a * b, a / b, or a rate per 100 or 1,000, repeated likewise
    "table_relation_total",  # x is the total of two same-sign parts on its line, repeated
    "table_relation_scale",  # x = k * a with one k on other lines (units, fixed divisor)
    "table_share",  # x is a part of a whole on its line, as a fraction or percent
    "table_sum_col",  # x totals a block above or below it, blank rows allowed
    "table_sum_row",  # x totals a block to its left or right, blank columns allowed
    "table_total_line",  # other cells on its line total their own blocks
    "table_peer_aggregate",  # SUM formulas on its line; full when x equals one copied here
    "table_peer_copy",  # x equals the cell a reference on its line would read if copied here
    "table_formula_col",  # share of formulas above it in its column block
    "table_formula_row",  # share of formulas left of it in its row block
    "table_repeat_run",  # repeats the detailed number before it in a run of copies
    "table_copy_elsewhere",  # the same detailed number is stored far away
    "table_total_elsewhere",  # equals the total of a numeric block elsewhere
)

PAIR = 12  # operands at most this many numbers apart on a line
LOCAL = 24  # result at most this many numbers from each operand
SHORT = 40  # lines up to this long are searched together and use the full window
LONG_PAIR, LONG_LOCAL = 6, 12  # narrower window on longer lines (long columns, wide rows)
CHUNK = 2048  # numbers on one long line searched at once
SCALE_PAIR = 8  # operands tried before a result for a fixed multiplier
MAX_GAP = 3  # widest run of blanks inside a block
MAX_TERMS = 64  # terms in one block total
REACH = 64  # farthest formula on a line used as a peer
PEER_AREA = 256  # largest range a copied peer SUM may read
_RATES = (1.0, 100.0, 1000.0)
_REF = r"((?:'(?:[^']|'')+'|[A-Za-z_][\w.]*)!)?\$?[A-Za-z]{1,3}\$?\d+"
_PLAIN = re.compile(rf"^=\s*\+?\s*({_REF})\s*$")
_SUM = re.compile(rf"^=\s*\+?\s*SUM\(\s*({_REF}(?::\$?[A-Za-z]{{1,3}}\$?\d+)?)\s*\)\s*$", re.I)


def _number(v):
    """A literal int or float that fits a finite float."""
    if type(v) not in (int, float):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


@lru_cache(maxsize=1 << 16)
def _precision(x):
    """(rounding tolerance, significant digits) of a stored number.

    A stored number may be a rounded copy of the computed one, so it matches
    anything within half a unit of its last decimal place.
    """
    for d in range(10):
        if abs(x - round(x, d)) <= 1e-9 * max(1.0, abs(x)):
            break
    tol = max(0.5 * 10.0**-d, 1e-9 * abs(x)) + 1e-12
    text = f"{abs(x):.9g}".split("e")[0].replace(".", "").strip("0")
    return tol, len(text)


def _scaled(n, cap=8):
    return min(1.0, math.log1p(n) / math.log1p(cap))


def _agrees(x, y, tol):
    """y matches x to the precision x was stored with; rounding counts only for coarse x."""
    return abs(x - y) <= tol + 1e-9 * abs(y) and (x == y or abs(x) >= 100 * tol)


class _View:
    """Literal numbers as records u holding fields v.

    In the row view u is a row and v a column: relations sit inside a row and
    repeat down the table, and blocks are totalled down a column. The column
    view swaps both, so one routine covers row and column layouts.
    """

    def __init__(self, sheet, rows):
        self.sheet = sheet
        self.rows = rows
        self.line = "rows" if rows else "columns"
        flip = (lambda p: p) if rows else (lambda p: (p[1], p[0]))
        self.num = {flip(p): x for p, x in sheet.nums.items()}
        self.tol = {flip(p): sheet.prec[p][0] for p in sheet.nums}
        self.formula = {flip(p) for p in sheet.formulas}
        self.text = {flip(p) for p in sheet.texts}
        records, fields = defaultdict(list), defaultdict(list)
        for u, v in self.num:
            records[u].append(v)
            fields[v].append(u)
        self.records = {u: sorted(vs) for u, vs in records.items()}
        self.fields = {v: sorted(us) for v, us in fields.items()}
        self._located = None
        self._reads = {}
        self._sorted = {}

    def cell(self, u, v):
        return (u, v) if self.rows else (v, u)

    def a1(self, u, v):
        return address(*self.cell(u, v))

    def trials(self, t, others, lo, hi, n):
        """Records between lo and hi where field t and every other field hold nonzero numbers.

        A sparse span gives up early: the relation is too rare to matter there.
        """
        us = self.fields[t]
        i, j = bisect_left(us, lo), bisect_right(us, hi)
        if j - i > 8 * n + 16:
            return j - i
        return sum(
            1 for w in us[i:j] if self.num[w, t] and all(self.num.get((w, v)) for v in others)
        )

    def readers(self, t, a, b):
        """How many formulas in field t read fields a and b of their own record."""
        if self._located is None:
            self._located = defaultdict(list)
            for u, v in sorted(self.formula):
                self._located[v].append(u)
        if t not in self._reads:
            reads = []
            for u in self._located.get(t, ())[:PEER_AREA]:
                fields = set()
                for ref in self.sheet.parsed(*self.cell(u, t)).refs:
                    if ref.sheet is not None or ref.area > 64:
                        continue
                    lo, hi = (ref.r1, ref.r2) if self.rows else (ref.c1, ref.c2)
                    if lo <= u <= hi:
                        first, last = (ref.c1, ref.c2) if self.rows else (ref.r1, ref.r2)
                        fields.update(range(first, last + 1))
                reads.append(fields)
            self._reads[t] = reads
        return sum(a in fields and b in fields for fields in self._reads[t])

    def holds(self, v, w):
        """Does field v store a number equal to w, to that number's precision?"""
        if v not in self._sorted:
            self._sorted[v] = sorted((self.num[u, v], self.tol[u, v]) for u in self.fields[v])
        values = self._sorted[v]
        slack = 0.5 + 1e-9 * abs(w)
        lo = bisect_left(values, (w - slack,))
        return any(
            abs(w - y) <= tol for y, tol in values[lo : bisect_right(values, (w + slack, math.inf))]
        )


def _combos_for(k, pair):
    """Index arrays (first operand, second operand, op, rate) for k numbers on a line."""
    first, second, ops = [], [], []
    for d in range(1, min(pair, k - 1) + 1):
        a = np.arange(k - d)
        # a + b and a * b once per pair; a - b and the ratios both ways round
        for i, j, codes in ((a, a + d, (0, 1, 2, 3, 4, 5)), (a + d, a, (1, 3, 4, 5))):
            for op in codes:
                first.append(i)
                second.append(j)
                ops.append(np.full(len(i), op, dtype=np.int8))
    ops = np.concatenate(ops)
    rates = np.array([1.0, 1.0, 1.0, *_RATES])[ops]
    return np.concatenate(first), np.concatenate(second), ops, rates


_combos_small = lru_cache(maxsize=256)(_combos_for)


def _combos(k, pair=PAIR):
    return _combos_small(k, pair) if k <= 256 else _combos_for(k, pair)


def _line_hits(vs, xs, tols, own):
    """Relations x[t] = op(x[i], x[j]) among the numbers of one long line.

    Keeps the result when it comes after both operands, or when it is the
    same-sign total of an addition wherever it sits.
    """
    k = len(vs)
    ia, ib, ops, rates = _combos(k, LONG_PAIR)
    keep = (ia >= own[0]) & (ia < own[1])
    ia, ib, ops, rates = ia[keep], ib[keep], ops[keep], rates[keep]
    a, b = xs[ia], xs[ib]
    ok = (a != 0) & (b != 0)
    ok &= (ops < 2) | (np.abs(b) != 1)
    ok &= (ops != 2) | (np.abs(a) != 1)
    ok &= (ops < 3) | (np.abs(b) != rates)
    ia, ib, ops, a, b, rates = ia[ok], ib[ok], ops[ok], a[ok], b[ok], rates[ok]
    with np.errstate(all="ignore"):
        y = np.select([ops == 0, ops == 1, ops == 2], [a + b, a - b, a * b], rates * a / b)
    order = np.argsort(xs, kind="stable")
    pos = np.searchsorted(xs[order], y)
    noise = 1e-9 * (np.abs(a) + np.abs(b)) + 1e-12 * np.abs(y)
    best = None
    for t in (order[np.minimum(pos, k - 1)], order[np.maximum(pos - 1, 0)]):
        x, tol = xs[t], tols[t]
        gap = np.abs(x - y)
        hit = (gap <= tol + noise) & ((x == y) | (np.abs(x) > 2 * tol))
        hit &= (t != ia) & (t != ib) & (x != 0) & (np.abs(x) != 1)
        hit &= (np.abs(np.abs(x) - np.abs(a)) > tol) & (np.abs(np.abs(x) - np.abs(b)) > tol)
        hit &= (np.abs(t - ia) <= LONG_LOCAL) & (np.abs(t - ib) <= LONG_LOCAL)
        after = (vs[t] > vs[ia]) & (vs[t] > vs[ib])
        total = (ops == 0) & (np.sign(x) == np.sign(a)) & (np.sign(a) == np.sign(b))
        hit &= after | total
        exact = gap <= 1e-9 * np.maximum(1, np.abs(x)) + noise
        if best is None:
            best = [hit, t, after, total, exact]
        else:
            take = hit & ~best[0]
            best = [
                np.where(take, new, old) for new, old in zip((hit, t, after, total, exact), best)
            ]
    hit, t, after, total, exact = best
    m = np.flatnonzero(hit)
    return vs[t[m]], vs[ia[m]], vs[ib[m]], ops[m], after[m], total[m], exact[m]


def _short_hits(VS, XS, TS):
    """_line_hits for many lines of one short length: the nearest other number is the result."""
    R, k = XS.shape
    ia, ib, ops, rates = _combos(k)
    a, b = XS[:, ia], XS[:, ib]
    ok = (a != 0) & (b != 0)
    ok &= (ops < 2) | (np.abs(b) != 1)
    ok &= (ops != 2) | (np.abs(a) != 1)
    ok &= (ops < 3) | (np.abs(b) != rates)
    with np.errstate(all="ignore"):
        y = np.select([ops == 0, ops == 1, ops == 2], [a + b, a - b, a * b], rates * a / b)
    y = np.where(ok, y, np.inf)
    # Single precision is enough to pick the nearest number; the match is checked below.
    with np.errstate(over="ignore"):
        near = np.abs(XS.astype(np.float32)[:, None, :] - y.astype(np.float32)[..., None])
    combos = np.arange(len(ia))
    near[:, combos, ia] = np.inf
    near[:, combos, ib] = np.inf
    t = near.argmin(-1)
    rows = np.arange(R)[:, None]
    x, tol = XS[rows, t], TS[rows, t]
    gap = np.abs(x - y)
    noise = 1e-9 * (np.abs(a) + np.abs(b)) + 1e-12 * np.abs(y)
    hit = ok & (gap <= tol + noise) & ((gap == 0) | (np.abs(x) > 2 * tol))
    hit &= (x != 0) & (np.abs(x) != 1)
    hit &= (np.abs(np.abs(x) - np.abs(a)) > tol) & (np.abs(np.abs(x) - np.abs(b)) > tol)
    hit &= (np.abs(t - ia) <= LOCAL) & (np.abs(t - ib) <= LOCAL)
    V = VS[rows, t]
    after = (V > VS[:, ia]) & (V > VS[:, ib])
    total = (ops == 0) & (np.sign(x) == np.sign(a)) & (np.sign(a) == np.sign(b))
    hit &= after | total
    rr, pp = np.nonzero(hit)
    tt = t[rr, pp]
    exact = gap[rr, pp] <= 1e-9 * np.maximum(1, np.abs(x[rr, pp])) + noise[rr, pp]
    found = (
        VS[rr, tt],
        VS[rr, ia[pp]],
        VS[rr, ib[pp]],
        ops[pp],
        after[rr, pp],
        total[rr, pp],
        exact,
    )
    return rr, found


def _relations(sheet, view):
    """Relations on each line, scored by how consistently they repeat on other lines."""
    parts = defaultdict(list)

    def keep(us, found):
        if len(us):
            parts["u"].append(us)
            for name, arr in zip(("t", "a", "b", "op", "after", "total", "exact"), found):
                parts[name].append(arr)

    short = defaultdict(list)
    for u, fields in view.records.items():
        k = len(fields)
        if 3 <= k <= SHORT:
            short[k].append(u)
        elif k > SHORT:
            vs = np.array(fields)
            xs = np.array([view.num[u, v] for v in fields])
            tols = np.array([view.tol[u, v] for v in fields])
            for start in range(0, k, CHUNK):
                reach = LONG_PAIR + LONG_LOCAL
                lo, hi = max(0, start - reach), min(k, start + CHUNK + reach)
                own = (start - lo, min(start + CHUNK, k) - lo)
                found = _line_hits(vs[lo:hi], xs[lo:hi], tols[lo:hi], own)
                keep(np.full(len(found[0]), u), found)
    for k, records in short.items():
        step = max(1, 4_000_000 // (len(_combos(k)[0]) * k))
        for start in range(0, len(records), step):
            us = records[start : start + step]
            VS = np.array([view.records[u] for u in us])
            XS = np.array([[view.num[u, v] for v in view.records[u]] for u in us])
            TS = np.array([[view.tol[u, v] for v in view.records[u]] for u in us])
            rr, found = _short_hits(VS, XS, TS)
            keep(np.array(us)[rr], found)
    if not parts:
        return
    h = {name: np.concatenate(arrs) for name, arrs in parts.items()}
    keys = np.stack([h["op"].astype(np.int64), h["t"], h["a"], h["b"]], axis=1)
    groups, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    strength = np.zeros(len(groups))
    tried = np.zeros(len(groups), dtype=np.int64)
    order = np.argsort(inverse, kind="stable")
    ends = np.cumsum(counts)
    for g in np.flatnonzero(counts >= 2):
        us = h["u"][order[ends[g] - counts[g] : ends[g]]]
        _, t, a, b = (int(x) for x in groups[g])
        n = int(counts[g])
        tried[g] = max(n, view.trials(t, (a, b), int(us.min()), int(us.max()), n))
        strength[g] = (n - 1) / (tried[g] - 1) * _scaled(n - 1)
    readers = {}
    symbols = {
        0: "{} + {}",
        1: "{} - {}",
        2: "{} * {}",
        3: "{} / {}",
        4: "100 * {} / {}",
        5: "1000 * {} / {}",
    }
    for i in np.flatnonzero((strength[inverse] >= 0.05) | ((counts[inverse] == 1) & h["exact"])):
        g = inverse[i]
        u, t, a, b, op = (int(h[k][i]) for k in ("u", "t", "a", "b", "op"))
        r, c = view.cell(u, t)
        n = int(counts[g])
        if (t, a, b) not in readers:
            readers[t, a, b] = view.readers(t, a, b)
        peers = readers[t, a, b]
        value = float(strength[g])
        support = f", as in {n - 1} of {tried[g] - 1} other {view.line}" if n > 1 else ""
        if peers:
            # Formulas elsewhere in this field read the same two cells of their own line.
            value = max(value, 0.9)
            field = "column" if view.rows else "row"
            support += f"; {peers} formulas in its {field} read the same cells of their own line"
        elif n == 1:
            # One line only: count it when an accidental exact match is unlikely.
            if sheet.prec[r, c][1] < 4:
                continue
            value = 0.3
        reason = "fixed number equals " + symbols[op].format(view.a1(u, a), view.a1(u, b)) + support
        if h["after"][i]:
            if op < 2:
                name = "table_relation_add"
            elif op in (3, 4) and 0 < view.num[u, a] / view.num[u, b] <= 1:
                name = "table_share"
            else:
                name = "table_relation_mul"
            sheet.put(r, c, name, value, reason)
        if h["total"][i]:
            sheet.put(r, c, "table_relation_total", value, reason)


def _scales(sheet, view):
    """x = k * a for one k on several lines, with a up to SCALE_PAIR numbers before x."""
    cells = sorted(view.num)
    if len(cells) < 4:
        return
    U = np.array([p[0] for p in cells])
    V = np.array([p[1] for p in cells])
    X = np.array([view.num[p] for p in cells])
    T = np.array([view.tol[p] for p in cells])
    pairs = []
    for d in range(1, SCALE_PAIR + 1):
        i = np.arange(d, len(X))
        j = i - d
        m = (U[i] == U[j]) & (X[i] != 0) & (X[j] != 0)
        m &= np.abs(np.abs(X[i]) - np.abs(X[j])) > T[i]
        pairs.append((i[m], j[m]))
    ia = np.concatenate([p[0] for p in pairs])
    ib = np.concatenate([p[1] for p in pairs])
    K = X[ia] / X[ib]
    rel = T[ia] / np.abs(X[ia]) + T[ib] / np.abs(X[ib]) + 1e-12
    precise = rel <= 2e-3  # rounded small integers agree by accident
    ia, ib, K, rel = ia[precise], ib[precise], K[precise], rel[precise]
    if len(ia) < 3:
        return
    order = np.lexsort((K, V[ib], V[ia]))
    ia, ib, K, rel = ia[order], ib[order], K[order], rel[order]
    same = (V[ia][1:] == V[ia][:-1]) & (V[ib][1:] == V[ib][:-1])
    same &= np.abs(K[1:] - K[:-1]) <= (rel[1:] + rel[:-1]) * np.abs(K[1:])
    cluster = np.concatenate([[0], np.cumsum(~same)])
    size = np.bincount(cluster)
    starts = np.concatenate([[0], np.cumsum(size)[:-1]])
    for g in np.flatnonzero(size >= 3):
        m = np.arange(starts[g], starts[g] + size[g])
        operands = X[ib[m]]
        if len(np.unique(operands)) < 3 or np.ptp(K[m]) > 2 * np.median(rel[m]) * abs(K[m[0]]):
            continue
        us = U[ia[m]]
        t, a = int(V[ia[m[0]]]), int(V[ib[m[0]]])
        n = len(m)
        tried = max(n, view.trials(t, (a,), int(us.min()), int(us.max()), n))
        value = (n - 1) / (tried - 1) * _scaled(n - 1)
        if value < 0.05:
            continue
        k = float(np.median(K[m]))
        whole = None
        biggest = np.abs(operands).max()
        for rate in (1.0, 100.0):
            w = rate / k
            if abs(w) >= biggest and view.holds(a, w):
                whole = w
        for i in m:
            u = int(U[ia[i]])
            r, c = view.cell(u, t)
            reason = (
                f"fixed number is {k:.6g} times {view.a1(u, a)}, as in {n - 1} other {view.line}"
            )
            if whole is not None:
                sheet.put(r, c, "table_share", value, reason + f" (a share of {whole:g})")
            sheet.put(r, c, "table_relation_scale", value, reason)


def _block_sums(view):
    """(strength, far end) of numbers that total a block along their field, blanks allowed.

    Terms are added one at a time rather than by prefix differences, so sums of
    decimals stay exact enough to compare.
    """
    cells, seg = [], []
    s = 0
    for v, us in view.fields.items():
        prev = None
        for u in us:
            if prev is not None and (
                u - prev > MAX_GAP + 1
                or any((w, v) in view.formula or (w, v) in view.text for w in range(prev + 1, u))
            ):
                s += 1
            cells.append((u, v))
            seg.append(s)
            prev = u
        s += 1
    out = {}
    if not cells:
        return out
    X = np.array([view.num[p] for p in cells])
    T = np.array([view.tol[p] for p in cells])
    S = np.array(seg)
    n = len(X)
    idx = np.arange(n)
    for step in (-1, 1):
        total = np.zeros(n)
        nonzero = np.zeros(n, dtype=np.int64)
        found = np.zeros(n, dtype=np.int64)
        terms = np.zeros(n, dtype=np.int64)
        exact = np.zeros(n, dtype=bool)
        for d in range(1, MAX_TERMS + 1):
            k = idx + step * d
            inside = (k >= 0) & (k < n)
            k = np.clip(k, 0, n - 1)
            inside &= S[k] == S
            if not inside.any():
                break
            y = np.where(inside, X[k], 0.0)
            total += y
            nonzero += y != 0
            gap = np.abs(total - X)
            tight = gap <= 1e-9 * np.maximum(1, np.abs(X)) + 1e-12 * np.abs(total)
            near = (gap <= T + 1e-12 * np.abs(total)) & (np.abs(X) >= 100 * T)
            hit = inside & (found == 0) & (nonzero >= 2) & (y != 0) & (X != 0) & (tight | near)
            found[hit] = d
            terms[hit] = nonzero[hit]
            exact[hit] = tight[hit]
        for i in np.flatnonzero(found):
            u, v = cells[i]
            end = cells[i + step * int(found[i])][0]
            # Totals usually sit below or right of their block.
            value = (1.0 if exact[i] else 0.6) * min(1.0, terms[i] / 3) * (1.0 if step < 0 else 0.8)
            if value > out.get((u, v), (0.0,))[0]:
                out[u, v] = (value, end)
    return out


def _peer_value(sheet, kind, ref, shift, at):
    """What a copy of a peer's pattern would read at cell `at`, from literal numbers only.

    A copied reference reads one cell; a copied SUM adds a range that must hold
    only numbers, blanks and labels. None when it would read a formula, too
    little, or the cell itself.
    """
    moved = ref.shifted(*shift)
    target = sheet.book.sheet(ref.sheet, sheet)
    if target is None or not moved.in_bounds() or moved.area > PEER_AREA:
        return None
    if target is sheet and moved.contains(*at):
        return None
    if kind == "ref":
        x = target.nums.get((moved.r1, moved.c1))
        return None if x is None else (x, moved)
    values = []
    for r in range(moved.r1, moved.r2 + 1):
        for c in range(moved.c1, moved.c2 + 1):
            if (r, c) in target.formulas:
                return None
            if (r, c) in target.nums:
                values.append(target.nums[r, c])
    return (math.fsum(values), moved) if len(values) >= 2 else None


def _nearest(positions, i, limit):
    """Up to limit entries of sorted positions closest to i, nearest first."""
    k = bisect_left(positions, i)
    left, right = k - 1, k
    out = []
    while len(out) < limit and (left >= 0 or right < len(positions)):
        if right >= len(positions) or (left >= 0 and i - positions[left] <= positions[right] - i):
            out.append(positions[left])
            left -= 1
        else:
            out.append(positions[right])
            right += 1
    return out


def _peers(sheet, view, u, block, positions, i, x):
    """Check x against copies of the nearest reference and SUM formulas on its line."""
    r, c = view.cell(u, block[i])
    tol = sheet.prec[r, c][0]
    seen = set()
    out = {}
    for j in _nearest(positions, i, 8):
        if abs(j - i) > REACH:
            break
        pr, pc = view.cell(u, block[j])
        kind, ref = sheet.pattern(pr, pc)
        if kind is None:
            continue
        shape = (kind, ref.relative(pr, pc))
        if shape in seen:
            continue
        seen.add(shape)
        found = _peer_value(sheet, kind, ref, (r - pr, c - pc), (r, c))
        if found is not None and _agrees(x, found[0], tol):
            name = "table_peer_copy" if kind == "ref" else "table_peer_aggregate"
            what = "copies" if kind == "ref" else "totals"
            out.setdefault(
                name,
                (
                    1.0 if x else 0.3,
                    f"fixed number equals {found[1].to_a1()}, which {address(pr, pc)} on the same "
                    f"line {what} for its own position",
                ),
            )
        if len(seen) == 3:
            break
    return out


def _is_block_total(sheet, rows, r, c):
    """A SUM over the block above or below it (rows), or beside it (columns)."""
    kind, ref = sheet.pattern(r, c)
    if kind != "sum" or ref.sheet is not None:
        return False
    if rows:
        return ref.c1 == ref.c2 == c and not ref.r1 <= r <= ref.r2
    return ref.r1 == ref.r2 == r and not ref.c1 <= c <= ref.c2


def _blocks(fields, labels):
    """Split sorted fields at labels and at gaps wider than MAX_GAP."""
    blocks, block = [], [fields[0]]
    for v in fields[1:]:
        prev = block[-1]
        if v - prev > MAX_GAP + 1 or bisect_left(labels, v) != bisect_left(labels, prev):
            blocks.append(block)
            block = []
        block.append(v)
    blocks.append(block)
    return blocks


def _lines(sheet, view, sums):
    """Totals and formulas on each number's line, peer patterns, and runs of copies."""
    occupied = defaultdict(list)
    texts = defaultdict(list)
    for u, v in list(view.num) + list(view.formula):
        occupied[u].append(v)
    for u, v in view.text:
        texts[u].append(v)
    across = "table_formula_row" if view.rows else "table_formula_col"
    what = "row" if view.rows else "column"
    for u, fields in occupied.items():
        fields.sort()
        for block in _blocks(fields, sorted(texts.get(u, ()))):
            cells = [view.cell(u, v) for v in block]
            formula = [(u, v) in view.formula for v in block]
            positions = [j for j, f in enumerate(formula) if f]
            if not positions and len(block) < 3:
                continue
            aggregate = [
                f and _is_block_total(sheet, view.rows, *p) for f, p in zip(formula, cells)
            ]
            total = [
                a or (not f and sums.get((u, v), (0.0,))[0] >= 0.6)
                for a, f, v in zip(aggregate, formula, block)
            ]
            n, totals, peers = len(block), sum(total), sum(aggregate)
            peer = next((address(*p) for p, a in zip(cells, aggregate) if a), None)
            before = 0
            for i, v in enumerate(block):
                if formula[i]:
                    before += 1
                    continue
                r, c = cells[i]
                others = totals - total[i]
                if n > 1 and (others >= 2 or peers):
                    sheet.put(
                        r,
                        c,
                        "table_total_line",
                        others / (n - 1),
                        f"{others} of {n - 1} other cells in its {what} total their blocks",
                    )
                if peers:
                    sheet.put(
                        r,
                        c,
                        "table_peer_aggregate",
                        0.5 * min(1.0, peers / 2),
                        f"{peer} on the same {what} totals the block beside it with SUM",
                    )
                if positions:
                    found = _peers(sheet, view, u, block, positions, i, view.num[u, v])
                    for name, (value, reason) in found.items():
                        sheet.put(r, c, name, value, reason)
                if i >= 2 and before:
                    sheet.put(
                        r,
                        c,
                        across,
                        before / i,
                        f"{before} of the {i} cells before it in its {what} are formulas",
                    )
    # Runs of one detailed number copied cell after cell along a line.
    for u, fields in view.records.items():
        start = 0
        for i in range(1, len(fields) + 1):
            if (
                i < len(fields)
                and fields[i] == fields[i - 1] + 1
                and view.num[u, fields[i]] == view.num[u, fields[i - 1]]
            ):
                continue
            run, x = i - start, view.num[u, fields[start]]
            if run >= 2 and x:
                digits = sheet.prec[view.cell(u, fields[start])][1]
                weight = 1.0 if digits >= 6 else 0.6 if digits >= 4 else 0.25
                first = view.a1(u, fields[start])
                for v in fields[start + 1 : i]:
                    sheet.put(
                        *view.cell(u, v),
                        "table_repeat_run",
                        weight * min(1.0, (run - 1) / 4),
                        f"fixed number repeats {first} ({run} copies in a run)",
                    )
            start = i


class _Sheet:
    def __init__(self, book, cells):
        self.book = book
        self.nums, self.formulas, self.texts = {}, {}, set()
        for pos, v in cells.items():
            if isinstance(v, bool) or v is None:
                continue
            if _number(v):
                self.nums[pos] = float(v)
            elif isinstance(v, str) and v.startswith("="):
                self.formulas[pos] = v
            else:
                self.texts.add(pos)
        self.prec = {pos: _precision(x) for pos, x in self.nums.items()}
        self.best = defaultdict(dict)
        self.done = False
        self._views = {}
        self._parsed = {}
        self._patterns = {}

    def view(self, rows):
        if rows not in self._views:
            self._views[rows] = _View(self, rows)
        return self._views[rows]

    def parsed(self, r, c):
        p = self._parsed.get((r, c))
        if p is None:
            p = self._parsed[r, c] = parse(self.formulas[r, c], r, c)
        return p

    def pattern(self, r, c):
        """("ref", ref) for a plain cell reference, ("sum", ref) for a SUM of one range."""
        hit = self._patterns.get((r, c))
        if hit is not None:
            return hit
        text = self.formulas[r, c]
        hit = (None, None)
        quick = _PLAIN.match(text) or _SUM.match(text)
        if quick:
            ref, _ = parse_ref(quick.group(1))
            if ref is not None and (quick.re is _SUM or ref.area == 1):
                hit = ("ref" if quick.re is _PLAIN else "sum", ref)
        elif "SUBTOTAL(" in text.upper():
            p = self.parsed(r, c)
            items = [i for i in p.items if not (i.kind == "op" and i.value == "u+")]
            if (
                p.supported
                and [i.kind for i in items] == ["func", "num", "sep", "ref", "close"]
                and items[0].value == "SUBTOTAL"
                and items[1].num in (9, 109)
            ):
                hit = ("sum", p.refs[0])
        self._patterns[r, c] = hit
        return hit

    def put(self, r, c, name, value, reason):
        if not value > 0:
            return
        current = self.best[r, c].get(name)
        if current is None or value > current[0]:
            self.best[r, c][name] = (min(1.0, float(value)), reason)

    def analyse(self):
        if self.done:
            return
        self.done = True
        for rows in (True, False):
            view = self.view(rows)
            _relations(self, view)
            _scales(self, view)
            sums = _block_sums(view)
            name = "table_sum_col" if rows else "table_sum_row"
            where = "column" if rows else "row"
            for (u, v), (value, end) in sums.items():
                first, last = sorted((u, end))
                self.put(
                    *view.cell(u, v),
                    name,
                    value,
                    f"fixed number totals {view.a1(first, v)}:{view.a1(last, v)} in its {where}",
                )
            _lines(self, view, sums)


class _Book:
    def __init__(self, book):
        grouped = defaultdict(dict)
        for (sheet, addr), v in book.items():
            try:
                grouped[sheet][split_address(str(addr).upper())] = v
            except ValueError:
                continue
        self.sheets = {s: _Sheet(self, cells) for s, cells in grouped.items()}
        self._names = {}
        for s in self.sheets:
            self._names.setdefault(s.casefold(), s)
        self._values = self._totals = None

    def sheet(self, name, host):
        """The sheet a reference names, or the host sheet for an unqualified one."""
        if name is None:
            return host
        found = self._names.get(name.casefold())
        return None if found is None else self.sheets[found]

    def values(self):
        """Literal numbers with 4+ significant digits, sorted, with their cells.

        Whole numbers from 1900 to 2100 are left out: they are mostly year labels.
        """
        if self._values is None:
            items = sorted(
                (x, s, r, c)
                for s, sh in self.sheets.items()
                for (r, c), x in sh.nums.items()
                if sh.prec[r, c][1] >= 4 and not (x.is_integer() and 1900 <= x <= 2100)
            )
            self._values = ([i[0] for i in items], items)
        return self._values

    def totals(self):
        """Totals of unbroken numeric runs (2+ nonzero terms) down columns and along rows."""
        if self._totals is None:
            items = []
            for s, sh in self.sheets.items():
                for rows in (True, False):
                    view = sh.view(rows)
                    for v, us in view.fields.items():
                        start = 0
                        for i in range(1, len(us) + 1):
                            if i < len(us) and us[i] == us[i - 1] + 1:
                                continue
                            run, start = us[start:i], i
                            xs = [view.num[w, v] for w in run]
                            if not 2 <= len(run) <= MAX_TERMS or sum(1 for x in xs if x) < 2:
                                continue
                            total = math.fsum(xs)
                            if _precision(total)[1] >= 3:
                                items.append(
                                    (total, s, view.cell(run[0], v), view.cell(run[-1], v))
                                )
            items.sort()
            self._totals = ([i[0] for i in items], items)
        return self._totals

    def elsewhere(self, s, r, c, x):
        """A detailed x stored again far away, or equal to the total of a block elsewhere."""
        sh = self.sheets[s]
        tol, digits = sh.prec[r, c]
        if digits >= 4 and not (x.is_integer() and 1900 <= x <= 2100):
            keys, items = self.values()
            lo = bisect_left(keys, x - tol)
            best = None
            for item in items[lo : min(bisect_right(keys, x + tol), lo + 32)]:
                _, s2, r2, c2 = item
                if s2 != s or abs(r2 - r) + abs(c2 - c) > 2:
                    best = item
                    if s2 != s:
                        break
            if best is not None:
                _, s2, r2, c2 = best
                where = address(r2, c2) if s2 == s else f"{s2}!{address(r2, c2)}"
                sh.put(
                    r,
                    c,
                    "table_copy_elsewhere",
                    1.0 if s2 != s else 0.7,
                    f"the same fixed number is stored at {where}",
                )
        if digits >= 3:
            keys, items = self.totals()
            lo = bisect_left(keys, x - tol)
            best = None
            for item in items[lo : min(bisect_right(keys, x + tol), lo + 32)]:
                _, s2, a, b = item
                if s2 != s or not (a[0] - 1 <= r <= b[0] + 1 and a[1] - 1 <= c <= b[1] + 1):
                    best = item  # not its own block, nor a total right beside it
                    if s2 != s:
                        break
            if best is not None:
                _, s2, a, b = best
                span = f"{address(*a)}:{address(*b)}" + ("" if s2 == s else f" on {s2}")
                sh.put(
                    r,
                    c,
                    "table_total_elsewhere",
                    1.0 if s2 != s else 0.8,
                    f"fixed number equals the total of {span}",
                )


def _collect(index, sheet, cells, out):
    """Add the evidence for the requested cells of one sheet to out."""
    sh = index.sheets.get(sheet)
    cells = sorted(p for p in cells if sh is not None and p in sh.nums)
    if not cells:
        return
    sh.analyse()
    for r, c in cells:
        index.elsewhere(sheet, r, c, sh.nums[r, c])
        best = sh.best.get((r, c))
        if best:
            values = tuple(best[n][0] if n in best else 0.0 for n in NAMES)
            ranked = sorted(best.values(), key=lambda e: -e[0])
            out[sheet, address(r, c)] = (values, tuple(dict.fromkeys(e[1] for e in ranked)))


def signals(book, keys):
    """Map requested literal numbers to (values in NAMES order, plain-English evidence).

    Values are finite and within [0, 1]. Keys that are not literal numbers, or
    that show no evidence, are left out and count as all zeros. Evidence is
    measured over the whole book, so a key's result does not depend on which
    other keys are requested.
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
    out = {}
    with np.errstate(all="ignore"):  # huge literals may overflow; such matches just fail
        for sheet, cells in wanted.items():
            _collect(index, sheet, cells, out)
    return out
