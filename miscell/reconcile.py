"""Cross-foot redundant totals in one workbook. Formulas are read, never run.

    findings(book, values) -> (flags, abstentions)

A table with a column of row totals and a row of column totals carries two formula
paths to one number. The rows holding row totals and the columns holding column
totals fix a data rectangle from layout alone, whatever ranges the totals use.
Each total is compared with its rectangle line, and the sum of the row totals with
the sum of the column totals.

A total is flagged only when the two paths disagree and every total on the other
axis equals its rectangle line, so one axis independently confirms the data. The
corner cell is flagged when it differs from the confirmed sum. Any other mismatch
is an abstention with its reason: both axes off, or both off but still agreeing,
which is how a deliberately excluded line looks.

`values` maps keys to numbers the caller already trusts, such as cached results or
the built-in evaluator on generated controls.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from miscell.formulas import address, col_index, split_address

_A1 = r"\$?([A-Z]{1,3})\$?(\d+)"
_RANGE = re.compile(rf"^=SUM\({_A1}:{_A1}\)$")
_TERMS = re.compile(rf"^=(?:SUM\()?{_A1}(?:[+,]{_A1})+\)?$")
_TERM = re.compile(_A1)
MIN_LINES = 2  # rows and columns the rectangle needs on each axis
MAX_LENGTH = 4096


@dataclass(frozen=True)
class Flag:
    key: tuple[str, str]
    value: float
    expected: float
    reason: str


def _inputs(formula):
    """Cells added by a plain SUM over one local range or a chain of local terms."""
    text = formula.replace(" ", "").upper()
    if m := _RANGE.match(text):
        c0, r0, c1, r1 = col_index(m[1]), int(m[2]), col_index(m[3]), int(m[4])
        if (c0 != c1 and r0 != r1) or max(abs(r1 - r0), abs(c1 - c0)) >= MAX_LENGTH:
            return None
        return {
            (r, c)
            for r in range(min(r0, r1), max(r0, r1) + 1)
            for c in range(min(c0, c1), max(c0, c1) + 1)
        }
    if _TERMS.match(text) and text.count("(") == text.count(")"):
        if text.startswith("=SUM(") != text.endswith(")"):
            return None
        return {(int(r), col_index(c)) for c, r in _TERM.findall(text)}
    return None


def totals(book):
    """Per sheet: row totals by column and column totals by row."""
    across = defaultdict(lambda: defaultdict(dict))  # sheet -> column -> row -> columns read
    down = defaultdict(lambda: defaultdict(set))  # sheet -> row -> columns
    for (sheet, cell), v in book.items():
        if not (isinstance(v, str) and v.startswith("=")):
            continue
        cells = _inputs(v)
        if not cells or len(cells) < 2:
            continue
        r, c = split_address(cell)
        if all(i == r and j < c for i, j in cells):
            across[sheet][c][r] = frozenset(j for _, j in cells)
        elif all(j == c and i < r for i, j in cells):
            down[sheet][r].add(c)
    return across, down


def _num(values, sheet, r, c):
    v = values.get((sheet, address(r, c)))
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def _close(a, b):
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def findings(book, values):
    flags, abstain = [], []
    across, down = totals(book)
    for sheet in sorted(set(across) & set(down)):
        hcols, vrows = across[sheet], down[sheet]
        for x in sorted(hcols):
            for y in sorted(vrows):
                above = max((r for r in vrows if r < y), default=0)
                left = max((c for c in hcols if c < x), default=0)
                rows = sorted(r for r in hcols[x] if above < r < y)
                # A record whose own total broke stays in the table between its peers.
                read = Counter(hcols[x][r] for r in rows).most_common(1)
                if rows:
                    if rows[-1] - rows[0] >= MAX_LENGTH:
                        continue
                    rows = list(range(rows[0], rows[-1] + 1))
                cols = sorted(c for c in vrows[y] if left < c < x)
                # Fields may be left out by design (hours beside fees), so the columns
                # follow what most row totals read. Records follow the layout.
                cols = [c for c in cols if c in read[0][0]] if read else []
                if len(rows) < MIN_LINES or len(cols) < MIN_LINES or len(rows) * len(cols) > 100000:
                    continue
                grid = {(r, c): _num(values, sheet, r, c) for r in rows for c in cols}
                h = {r: _num(values, sheet, r, x) for r in rows}
                v = {c: _num(values, sheet, y, c) for c in cols}
                if None in grid.values() or None in h.values() or None in v.values():
                    abstain.append((sheet, address(y, x), "non-numeric cell in the table"))
                    continue
                site = (sheet, address(y, x))
                eh = {r: sum(grid[r, c] for c in cols) for r in rows}
                ev = {c: sum(grid[r, c] for r in rows) for c in cols}
                bad_h = [r for r in rows if not _close(h[r], eh[r])]
                bad_v = [c for c in cols if not _close(v[c], ev[c])]
                a, b = sum(h.values()), sum(v.values())
                corner = book.get(site)
                if _close(a, b):
                    if bad_h or bad_v:
                        abstain.append((*site, "totals agree but skip table cells"))
                        continue
                    confirmed = a
                elif bad_h and not bad_v:
                    confirmed = b
                    for r in bad_h:
                        flags.append(
                            Flag(
                                (sheet, address(r, x)),
                                h[r],
                                eh[r],
                                "row total differs from its row; column totals confirm",
                            )
                        )
                elif bad_v and not bad_h:
                    confirmed = a
                    for c in bad_v:
                        flags.append(
                            Flag(
                                (sheet, address(y, c)),
                                v[c],
                                ev[c],
                                "column total differs from its column; row totals confirm",
                            )
                        )
                else:
                    abstain.append((*site, "both axes disagree with the table"))
                    continue
                if isinstance(corner, str) and corner.startswith("="):
                    # A corner reading every total of one line only inherits their error.
                    reads = _inputs(corner)
                    if not reads:
                        abstain.append((*site, "unsupported corner calculation"))
                        continue
                    whole = {(r, x) for r in rows} <= reads or {(y, c) for c in cols} <= reads
                    k = _num(values, sheet, y, x)
                    if k is not None and not whole and not _close(k, confirmed):
                        flags.append(
                            Flag(site, k, confirmed, "corner total differs from the confirmed sum")
                        )
    seen, out = set(), []
    for f in flags:
        if f.key not in seen:
            seen.add(f.key)
            out.append(f)
    return out, abstain
