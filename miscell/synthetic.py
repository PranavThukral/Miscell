"""Controlled synthetic exercises: small valid workbooks with one injected fault.

    generate(seed, count) -> [Exercise], `count` distinct faulted books

Each family builds a deliberately valid Book (see miscell.corpus) around a table
pattern real workbooks use: sectioned subtotals, region sheets rolled into a
consolidation, rate cards read through anchors, blocks aligned at different
offsets, typed prior-year totals beside live ones, driver-based allocations
and running meter logs. Optional lines hold zeros. Builders also record
legitimate exceptional cells (a fixed fee, a first-row formula, a typed
reported total) that are never faulted, and check cells that read zero.

An exercise changes exactly one formula cell, picked from the faults its family
offers for that layout. A fault is kept only when the built-in evaluator
computes the target before and after the change. `silent` marks a fault that
leaves the target's value unchanged, such as a subtotal dropping a zero line,
an anchor dropped in the first row of a fill or a pasted current value.
Nothing here reads files, the network or benchmark workbooks.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from miscell.corpus import Book, Key, evaluate
from miscell.formulas import address, col_letters, quote_sheet

KINDS = (
    "hardcode",
    "reference",
    "range",
    "omission",
    "operator",
    "anchor",
    "constant",
    "cross_sheet",
)
SILENT_SHARE = 0.3  # chance of asking for a silent fault when the chosen kind offers one

__all__ = ["Exercise", "KINDS", "generate"]

_PASTE, _STALE = object(), object()  # hardcode placeholders resolved against the clean value


@dataclass(frozen=True, eq=False)
class Exercise:
    family: str
    clean: Book
    book: Book  # copy of clean with only `target` changed
    target: Key
    kind: str  # one of KINDS
    detail: str
    silent: bool  # target value unchanged by the fault
    exceptions: frozenset[Key]  # legitimate pattern breaks, never faulted
    checks: frozenset[Key]  # cells that evaluate to zero in the clean book


def _num(x: float) -> str:
    return format(x, ".12g")


class _B:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.book: Book = {}
        self.sites: list[tuple[str, Key, object, str]] = []
        self.exceptions: set[Key] = set()
        self.checks: set[Key] = set()

    def put(self, sheet: str, row: int, col: int, value) -> None:
        if value is not None and value != "":
            self.book[(sheet, address(row, col))] = value

    def row(self, sheet: str, row: int, col: int, values: list) -> None:
        for i, v in enumerate(values):
            self.put(sheet, row, col + i, v)

    def fault(self, kind: str, sheet: str, row: int, col: int, new, detail: str) -> None:
        self.sites.append((kind, (sheet, address(row, col)), new, detail))

    def hardcode(self, sheet: str, row: int, col: int) -> None:
        self.fault("hardcode", sheet, row, col, _PASTE, "formula replaced by its value")
        self.fault("hardcode", sheet, row, col, _STALE, "formula replaced by a stale value")

    def sums(self, sheet: str, row: int, col: int, r0: int, r1: int, what: str) -> None:
        """A column total over rows r0..r1 with its omission faults."""
        C = col_letters(col)
        self.put(sheet, row, col, f"=SUM({C}{r0}:{C}{r1})")
        self.fault("range", sheet, row, col, f"=SUM({C}{r0}:{C}{r1 - 1})", f"{what} omits last row")
        self.fault(
            "range", sheet, row, col, f"=SUM({C}{r0 + 1}:{C}{r1})", f"{what} omits first row"
        )
        self.hardcode(sheet, row, col)

    def title(self, sheet: str, text: str) -> int:
        """Header row: row 1, or row 3 under a title."""
        if self.rng.random() < 0.5:
            return 1
        self.put(sheet, 1, 1, text)
        return 3


_SECTIONS = {
    "Staff": ["Salaries", "Contractors", "Pension", "Recruitment", "Training"],
    "Premises": ["Rent", "Rates", "Utilities", "Cleaning", "Repairs"],
    "Systems": ["Licences", "Hosting", "Devices", "Support", "Security"],
    "Marketing": ["Advertising", "Events", "Print", "Sponsorship", "Agency"],
}
_STREAMS = ["Retail", "Online", "Wholesale", "Services", "Licensing", "Rentals", "Grants"]
_EXPENSES = ["Travel", "Catering", "Stationery", "Couriers", "Insurance", "Fuel", "Contingency"]
_CLIENTS = ["Abbot", "Birch", "Calder", "Dunmore", "Ewell", "Fenwick", "Garth", "Holloway"]
_CLIENTS += ["Ives", "Jessop", "Kerr", "Lomax", "Marlow", "Nash"]
_DEPTS = ["Sales", "Support", "Engineering", "Operations", "Legal", "Design", "Research"]
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _sectioned_costs(b: _B) -> None:
    """Sections of lines, a subtotal under each and a grand total adding the subtotals."""
    rng = b.rng
    s = rng.choice(["Costs", "Opex", "Project costs", "Overheads"])
    periods = rng.choice([["Q1", "Q2", "Q3"], ["Jan", "Feb", "Mar", "Apr"], ["H1", "H2"]])
    tc = 2 + len(periods)
    P, T = col_letters(tc - 1), col_letters(tc)
    top = b.title(s, "Cost report")
    b.row(s, top, 1, ["Line", *periods, "Total"])
    r, subs = top + 1, []
    for section in rng.sample(sorted(_SECTIONS), rng.randint(2, 3)):
        b.put(s, r, 1, section)
        lines = rng.sample(_SECTIONS[section], rng.randint(3, 5))
        zero = rng.choice([0, len(lines) - 1, None])  # an optional line with nothing booked
        carried = (2 if zero == 1 else 1) if rng.random() < 0.4 else None
        r0 = r + 1
        for i, line in enumerate(lines):
            r += 1
            values = [0 if i == zero else rng.randint(2, 90) * 50 for _ in periods]
            b.row(s, r, 1, [line, *values, f"=SUM(B{r}:{P}{r})"])
            if i == carried:  # flat accrual carried from the first period
                b.put(s, r, 3, f"=B{r}")
                b.put(s, r, tc + 1, "flat accrual")
                b.exceptions.add((s, f"C{r}"))
            short = f"=SUM(B{r}:{col_letters(tc - 2)}{r})"
            b.fault("range", s, r, tc, short, "row total omits last period")
            b.hardcode(s, r, tc)
        r += 1
        b.put(s, r, 1, f"Total {section.lower()}")
        for c in range(2, tc + 1):
            b.sums(s, r, c, r0, r - 1, "subtotal")
        subs.append(r)
        r += 1 + rng.randint(0, 1)
    g = r
    b.put(s, g, 1, "Grand total")
    for c in range(2, tc + 1):
        C = col_letters(c)
        terms = [f"{C}{x}" for x in subs]
        b.put(s, g, c, "=" + "+".join(terms))
        for j in range(len(terms)):
            skip = "=" + "+".join(terms[:j] + terms[j + 1 :])
            b.fault("omission", s, g, c, skip, "grand total skips a subtotal")
        both = f"=SUM({C}{top + 1}:{C}{g - 1})"
        b.fault("range", s, g, c, both, "grand total adds lines and subtotals")
        minus = "=" + "+".join(terms[:-1]) + "-" + terms[-1]
        b.fault("operator", s, g, c, minus, "operator + -> -")
        b.hardcode(s, g, c)
    b.put(s, g + 1, 1, "Check")
    b.put(s, g + 1, tc, f"={T}{g}-SUM(B{g}:{P}{g})")
    b.checks.add((s, f"{T}{g + 1}"))


def _regional_rollup(b: _B) -> None:
    """Identical region sheets added cell by cell into a consolidation sheet."""
    rng = b.rng
    regions = rng.sample(
        ["North", "South", "East", "West", "Central", "Coastal"], rng.randint(3, 4)
    )
    months = rng.choice([_MONTHS[6:9], _MONTHS[9:12], _MONTHS[3:6]])[: 6 - len(regions)]
    lines = rng.sample(_STREAMS, rng.randint(4, 5))
    n, tc = len(lines), 2 + len(months)
    P = col_letters(tc - 1)
    optional = rng.choice([0, n - 1])  # a line some regions do not trade

    def header(sheet: str) -> None:
        b.row(sheet, 1, 1, ["Line", *months, "Total"])
        for i, line in enumerate(lines):
            b.row(sheet, i + 2, 1, [line])
            b.put(sheet, i + 2, tc, f"=SUM(B{i + 2}:{P}{i + 2})")

    for reg in regions:
        header(reg)
        idle = rng.random() < 0.6
        for i in range(n):
            for c in range(2, tc):
                b.put(reg, i + 2, c, 0 if i == optional and idle else rng.randint(10, 200) * 25)
        b.put(reg, n + 2, 1, "Total")
        for c in range(2, tc + 1):
            b.sums(reg, n + 2, c, 2, n + 1, "region total")

    g = rng.choice(["Group", "Consolidated", "All regions"])
    header(g)
    for i in range(n):
        r = i + 2
        for c in range(2, tc):
            C = col_letters(c)
            terms = [f"{quote_sheet(reg)}!{C}{r}" for reg in regions]
            b.put(g, r, c, "=" + "+".join(terms))
            j, k = rng.sample(range(len(regions)), 2)
            twice = terms[:j] + [f"{quote_sheet(regions[k])}!{C}{r}"] + terms[j + 1 :]
            b.fault("cross_sheet", g, r, c, "=" + "+".join(twice), "one region added twice")
            near = r + 1 if r <= n else r - 1
            moved = terms[:j] + [f"{quote_sheet(regions[j])}!{C}{near}"] + terms[j + 1 :]
            b.fault("reference", g, r, c, "=" + "+".join(moved), "region term reads the wrong line")
            b.fault(
                "omission", g, r, c, "=" + "+".join(terms[:j] + terms[j + 1 :]), "region left out"
            )
            b.hardcode(g, r, c)
    t = n + 2
    if rng.random() < 0.5:  # typed group-only adjustments
        b.row(g, t, 1, ["Eliminations"])
        for c in range(2, tc):
            b.put(g, t, c, -rng.randint(1, 20) * 25)
            b.exceptions.add((g, address(t, c)))
        b.put(g, t, tc, f"=SUM(B{t}:{P}{t})")
        t += 1
    b.put(g, t, 1, "Total")
    for c in range(2, tc + 1):
        b.sums(g, t, c, 2, t - 1, "group total")


def _rate_card(b: _B) -> None:
    """Fees from hours at a rate held in a settings block, read through anchors."""
    rng = b.rng
    s = rng.choice(["Billing", "Fees", "Client charges"])
    rate, markup, vat = (
        rng.choice([65, 80, 95, 120]),
        rng.choice([0.1, 0.15, 0.2]),
        rng.choice([0.2, 0.15, 0.1]),
    )
    if rng.random() < 0.5:
        cfg, prefix, top = s, "", 5
    else:
        cfg = rng.choice(["Rates", "Settings"])
        prefix, top = cfg + "!", 1
    for i, (label, v) in enumerate([("Hourly rate", rate), ("Markup", markup), ("VAT", vat)]):
        b.row(cfg, i + 1, 1, [label, v])

    def ref(row: int, drift: int | None = None) -> str:
        return f"{prefix}$B${row}" if drift is None else f"{prefix}B{row + drift}"

    def drop(i: int) -> str:
        return "anchor dropped" + (f", fill drift {i}" if i else "")

    b.row(
        s, top, 1, ["Client", "Hours", "Fee", "Expenses", "Markup", "Net", "VAT", "Gross", "Note"]
    )
    n = rng.randint(8, 13)
    r0 = top + 1
    fixed, exempt = rng.sample(range(n), 2)
    fixed = fixed if rng.random() < 0.6 else None
    exempt = exempt if rng.random() < 0.6 else None
    for i, client in enumerate(rng.sample(_CLIENTS, n)):
        r = r0 + i
        hours = rng.choice([2, 4, 6, 7.5, 10, 12, 16, 20, 24])
        spent = 0 if rng.random() < 0.25 else round(rng.uniform(15, 400), 2)
        fee, tax, note = f"=B{r}*{ref(1)}", f"=F{r}*{ref(3)}", ""
        if i == fixed:
            fee, note = rate * rng.randint(6, 20), "Fixed fee"
            b.exceptions.add((s, f"C{r}"))
        else:
            b.fault("anchor", s, r, 3, f"=B{r}*{ref(1, i)}", drop(i))
            b.fault("constant", s, r, 3, f"=B{r}*{rate}", "rate typed into the formula")
            b.fault("constant", s, r, 3, f"=B{r}*{rate - 5}", "last year's rate typed in")
        if i == exempt:
            tax, note = 0, "VAT exempt"
            b.exceptions.add((s, f"G{r}"))
        else:
            b.fault("anchor", s, r, 7, f"=F{r}*{ref(3, i)}", drop(i))
            b.fault("constant", s, r, 7, f"=F{r}*{_num(vat)}", "VAT rate typed into the formula")
        row = [
            client,
            hours,
            fee,
            spent,
            f"=D{r}*{ref(2)}",
            f"=C{r}+D{r}+E{r}",
            tax,
            f"=F{r}+G{r}",
            note,
        ]
        b.row(s, r, 1, row)
        b.fault("anchor", s, r, 5, f"=D{r}*{ref(2, i)}", drop(i))
        if i:
            b.fault("reference", s, r, 6, f"=C{r}+D{r}+E{r - 1}", "markup from the row above")
        b.fault("operator", s, r, 6, f"=C{r}+D{r}-E{r}", "operator + -> -")
        b.fault("operator", s, r, 8, f"=F{r}-G{r}", "operator + -> -")
        b.hardcode(s, r, 8)
    t = r0 + n
    b.put(s, t, 1, "Total")
    for c in range(2, 9):
        b.sums(s, t, c, r0, t - 1, "column total")


def _aligned_blocks(b: _B) -> None:
    """Budget and Actual blocks at different offsets, differenced on a third sheet."""
    rng = b.rng
    lines = rng.sample(_EXPENSES, rng.randint(5, 7))
    periods = rng.choice([["Q1", "Q2"], ["Q1", "Q2", "Q3"], ["Spring", "Summer", "Autumn"]])
    n, m = len(lines), len(periods)
    zero = rng.choice([0, n - 1, None])
    budget = [[0 if i == zero else rng.randint(4, 60) * 100 for _ in periods] for i in range(n)]
    actual = [[round(v * rng.uniform(0.85, 1.2)) for v in row] for row in budget]
    origin = {}
    for name, data in (("Budget", budget), ("Actual", actual)):
        top, left = rng.randint(1, 4), rng.randint(1, 3)
        if top > 2:
            b.put(name, 1, 1, f"{name} {rng.choice(['FY25', 'FY26', '2026'])}")
        b.row(name, top, left, ["Line", *periods])
        for i, line in enumerate(lines):
            b.row(name, top + 1 + i, left, [line, *data[i]])
        t = top + 1 + n
        b.put(name, t, left, "Total")
        for j in range(m):
            c = left + 1 + j
            C = col_letters(c)
            b.put(name, t, c, f"=SUM({C}{top + 1}:{C}{t - 1})")
            b.fault("range", name, t, c, f"=SUM({C}{top}:{C}{t - 2})", "range shifted up one row")
            b.hardcode(name, t, c)
        origin[name] = (top + 1, left + 1)

    def cell(name: str, i: int, j: int, sheet: str | None = None) -> str:
        r, c = origin[name]
        return f"{sheet or name}!{address(r + i, c + j)}"

    v = rng.choice(["Variance", "Over-under"])
    top, left = rng.randint(1, 3), rng.randint(1, 2)
    tc = left + 1 + m
    b.row(v, top, left, ["Line", *periods, "Total"])
    for i, line in enumerate(lines):
        r = top + 1 + i
        b.put(v, r, left, line)
        for j in range(m):
            c = left + 1 + j
            a, z = cell("Actual", i, j), cell("Budget", i, j)
            b.put(v, r, c, f"={a}-{z}")
            other = i + 1 if i + 1 < n else i - 1
            b.fault(
                "reference", v, r, c, f"={a}-{cell('Budget', other, j)}", "budget row misaligned"
            )
            b.fault("operator", v, r, c, f"={a}+{z}", "operator - -> +")
            wrong = cell("Budget", i, j, "Actual")
            b.fault("cross_sheet", v, r, c, f"={a}-{wrong}", "budget term reads the Actual sheet")
            b.hardcode(v, r, c)
        b.put(v, r, tc, f"=SUM({col_letters(left + 1)}{r}:{col_letters(tc - 1)}{r})")
    t = top + 1 + n
    b.put(v, t, left, "Total")
    for c in range(left + 1, tc + 1):
        C = col_letters(c)
        b.put(v, t, c, f"=SUM({C}{top + 1}:{C}{t - 1})")
        b.fault("range", v, t, c, f"=SUM({C}{top}:{C}{t - 2})", "range shifted up one row")
        b.hardcode(v, t, c)


def _prior_year(b: _B) -> None:
    """Live quarterly totals beside a typed prior-year column and reported totals."""
    rng = b.rng
    s = rng.choice(["Revenue", "Income", "Channel sales"])
    lines = rng.sample(_STREAMS, rng.randint(5, 6))
    n = len(lines)
    top = b.title(s, "Revenue by channel")
    b.row(
        s,
        top,
        1,
        ["Channel", "Q1", "Q2", "Q3", "Q4", "This year", "Last year", "Change", "Change %"],
    )
    new = rng.randrange(n) if rng.random() < 0.6 else None  # launched mid-year, no prior year
    r0, t = top + 1, top + n + 1
    pys = []
    for i, line in enumerate(lines):
        r = r0 + i
        if i == new:
            qs, py = [0, 0, rng.randint(5, 40) * 100, rng.randint(5, 40) * 100], 0
        else:
            qs = [rng.randint(20, 120) * 100 for _ in range(4)]
            py = int(round(sum(qs) * rng.uniform(0.8, 1.15), -2))
        pys.append(py)
        pct = "new" if i == new else f"=IF(G{r}=0,0,H{r}/G{r})"
        b.row(s, r, 1, [line, *qs, f"=SUM(B{r}:E{r})", py, f"=F{r}-G{r}", pct])
        b.exceptions.add((s, f"G{r}"))
        b.fault("range", s, r, 6, f"=SUM(B{r}:D{r})", "total omits Q4")
        b.fault("range", s, r, 6, f"=SUM(C{r}:E{r})", "total omits Q1")
        b.hardcode(s, r, 6)
        b.fault("operator", s, r, 8, f"=F{r}+G{r}", "operator - -> +")
        if i == new:
            b.exceptions.add((s, f"I{r}"))
        else:
            other = r + 1 if i + 1 < n else r - 1
            b.fault("reference", s, r, 9, f"=IF(G{r}=0,0,H{r}/G{other})", "divides by another line")
    b.put(s, t, 1, "Total")
    for c in range(2, 7):
        b.sums(s, t, c, r0, t - 1, "column total")
    b.row(s, t, 7, [sum(pys), f"=F{t}-G{t}", f"=IF(G{t}=0,0,H{t}/G{t})"])  # typed reported total
    b.exceptions.add((s, f"G{t}"))
    b.hardcode(s, t, 8)
    b.row(s, t + 2, 1, ["Reported last year", sum(pys)])
    b.exceptions.add((s, f"B{t + 2}"))
    b.row(s, t + 3, 1, ["Check", f"=SUM(G{r0}:G{t - 1})-B{t + 2}"])
    b.row(s, t + 4, 1, ["Quarter check", f"=F{t}-SUM(B{t}:E{t})"])
    b.checks |= {(s, f"B{t + 3}"), (s, f"B{t + 4}")}


def _allocation(b: _B) -> None:
    """Overhead pools spread over departments by headcount share."""
    rng = b.rng
    ps, s = rng.choice(["Pools", "Overheads"]), rng.choice(["Allocation", "Recharges"])
    pools = rng.sample(["Rent", "IT", "HR", "Finance", "Facilities"], rng.randint(2, 3))
    b.row(ps, 1, 1, ["Pool", *pools])
    b.row(ps, 2, 1, ["Annual cost", *[rng.randint(20, 300) * 500 for _ in pools]])
    depts = rng.sample(_DEPTS, rng.randint(5, 7))
    n = len(depts)
    vacant = rng.choice([n - 1, rng.randrange(n), None])  # space with no headcount
    top = b.title(s, "Overhead recharges")
    tc = 4 + len(pools)
    b.row(s, top, 1, ["Department", "Headcount", "Share", *pools, "Total"])
    r0, t = top + 1, top + n + 1
    for i, dept in enumerate(depts):
        r = r0 + i
        hc = 0 if i == vacant else rng.randint(2, 40)
        b.row(s, r, 1, ["Vacant space" if i == vacant else dept, hc, f"=B{r}/B${t}"])
        b.fault(
            "anchor",
            s,
            r,
            3,
            f"=B{r}/B{t + i}",
            "anchor dropped" + (f", fill drift {i}" if i else ""),
        )
        b.fault("operator", s, r, 3, f"=B{r}*B${t}", "operator / -> *")
        for j in range(len(pools)):
            c, P = 4 + j, col_letters(2 + j)
            b.put(s, r, c, f"=$C{r}*{ps}!{P}$2")
            b.fault(
                "anchor", s, r, c, f"=$C{r}*{ps}!{P}{2 + i}", f"row anchor dropped, fill drift {i}"
            )
            b.fault(
                "anchor",
                s,
                r,
                c,
                f"={col_letters(3 + j)}{r}*{ps}!{P}$2",
                f"column anchor dropped, fill drift {j}",
            )
            b.fault("cross_sheet", s, r, c, f"=$C{r}*{P}$2", "sheet prefix dropped")
            if i:
                b.fault("reference", s, r, c, f"=$C{r - 1}*{ps}!{P}$2", "share from the row above")
            b.hardcode(s, r, c)
        b.put(s, r, tc, f"=SUM(D{r}:{col_letters(tc - 1)}{r})")
        b.hardcode(s, r, tc)
    b.put(s, t, 1, "Total")
    for c in range(2, tc + 1):
        b.sums(s, t, c, r0, t - 1, "column total")
    b.put(s, t + 1, 1, "Check")
    for j in range(len(pools)):
        b.put(s, t + 1, 4 + j, f"={col_letters(4 + j)}{t}-{ps}!{col_letters(2 + j)}2")
        b.checks.add((s, address(t + 1, 4 + j)))


def _meter_log(b: _B) -> None:
    """Cumulative readings differenced into usage and costed at a tariff that changes."""
    rng = b.rng
    s, tf = rng.choice(["Readings", "Meter log", "Electricity"]), "Tariff"
    old, new = rng.sample([0.24, 0.28, 0.31, 0.33, 0.35], 2)
    standing, opening = rng.choice([9.5, 12.75, 15.2]), rng.randint(10000, 40000)
    for i, row in enumerate(
        [
            ["Rate before change", old],
            ["Rate after change", new],
            ["Standing charge", standing],
            ["Opening reading", opening],
        ]
    ):
        b.row(tf, i + 1, 1, row)
    top = b.title(s, "Meter readings")
    b.row(s, top, 1, ["Period", "Reading", "Usage", "Rate", "Cost"])
    n = rng.randint(10, 15)
    r0, start = top + 1, rng.randrange(12)
    change = rng.randint(3, n - 3)  # first period at the new rate
    idle = rng.randrange(1, n)  # a period with no use
    reading = opening
    for i in range(n):
        r = r0 + i
        reading += 0 if i == idle else rng.randint(150, 900)
        usage = f"=B{r}-{tf}!$B$4" if i == 0 else f"=B{r}-B{r - 1}"
        rate = f"={tf}!$B$1" if i < change else f"={tf}!$B$2"
        period = _MONTHS[(start + i) % 12]
        b.row(s, r, 1, [period, reading, usage, rate, f"=ROUND(C{r}*D{r}+{tf}!$B$3,2)"])
        if i == 0:
            b.exceptions.add((s, f"C{r}"))
        else:
            b.fault("operator", s, r, 3, f"=B{r}+B{r - 1}", "operator - -> +")
        if i >= 2:
            b.fault("reference", s, r, 3, f"=B{r}-B{r - 2}", "usage skips a period")
        if i == change:
            b.exceptions.add((s, f"D{r}"))
        elif i > change:
            b.fault("reference", s, r, 4, f"={tf}!$B$1", "old rate after the change")
        b.fault(
            "constant", s, r, 5, f"=ROUND(C{r}*D{r}+{_num(standing)},2)", "standing charge typed in"
        )
        stale = f"=ROUND(C{r}*D{r}+{_num(standing - 1.5)},2)"
        b.fault("constant", s, r, 5, stale, "old standing charge typed in")
        drift = "anchor dropped" + (f", fill drift {i}" if i else "")
        b.fault("anchor", s, r, 5, f"=ROUND(C{r}*D{r}+{tf}!B{3 + i},2)", drift)
        b.hardcode(s, r, 5)
    t = r0 + n
    b.put(s, t, 1, "Total")
    b.sums(s, t, 3, r0, t - 1, "usage total")
    b.sums(s, t, 5, r0, t - 1, "cost total")


_FAMILIES: dict[str, Callable[[_B], None]] = {
    "sectioned_costs": _sectioned_costs,
    "regional_rollup": _regional_rollup,
    "rate_card": _rate_card,
    "aligned_blocks": _aligned_blocks,
    "prior_year": _prior_year,
    "allocation": _allocation,
    "meter_log": _meter_log,
}


def _stale(v, rng: random.Random):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return None
    if v == 0:
        return rng.randint(1, 50) * 10
    x = round(v * rng.choice([0.9, 0.95, 1.04, 1.1]), 2)
    return int(x) if x.is_integer() else x


def _inject(family: str, b: _B, rng: random.Random) -> Exercise | None:
    clean = b.book
    by_kind: dict[str, list] = {}
    for site in b.sites:
        if site[1] not in b.exceptions:
            by_kind.setdefault(site[0], []).append(site)
    want_silent = rng.random() < SILENT_SHARE
    for kind in rng.sample(sorted(by_kind), len(by_kind)):
        sites = by_kind[kind]
        rng.shuffle(sites)
        fallback = None
        for _, key, new, detail in sites:
            before = evaluate(clean, key)
            if before is None:
                continue
            new = before if new is _PASTE else _stale(before, rng) if new is _STALE else new
            if new is None or new == clean[key]:
                continue
            book = dict(clean)
            book[key] = new
            after = evaluate(book, key)
            if after is None:
                continue
            ex = Exercise(
                family,
                clean,
                book,
                key,
                kind,
                detail,
                after == before,
                frozenset(b.exceptions),
                frozenset(b.checks),
            )
            if ex.silent == want_silent:
                return ex
            fallback = fallback or ex
        if fallback:
            return fallback
    return None


def generate(seed: int = 17, count: int = 256) -> list[Exercise]:
    """`count` distinct exercises cycling through the families, deterministic in `seed`."""
    names = list(_FAMILIES)
    out: list[Exercise] = []
    seen: set[frozenset] = set()
    attempt = 0
    while len(out) < count:
        if attempt > 10 * count + 100:
            raise RuntimeError("could not build enough distinct exercises")
        name = names[attempt % len(names)]
        rng = random.Random(f"cellf:synthetic:{seed}:{attempt}")
        attempt += 1
        b = _B(rng)
        _FAMILIES[name](b)
        ex = _inject(name, b, rng)
        if ex is None or (sig := frozenset(ex.book.items())) in seen:
            continue
        seen.add(sig)
        out.append(ex)
    return out
