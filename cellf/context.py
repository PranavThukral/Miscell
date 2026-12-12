"""Value and table evidence for hardcoded cells outside clean fill runs.

Only literal numbers are read. No calculation of source formulas or cached results.
"""

import math

from .formulas import address

EXTRA = (
    "inside_run",
    "adjacent_formulas",
    "adjacent_numbers",
    "number_fractional",
    "number_fine_precision",
    "number_zero",
    "number_repeats",
    "number_equals_sum",
    "number_matches_ratio",
    "neighbor_aggregate",
    "neighbor_cross_sheet",
    "neighbor_support",
    "neighbor_inputs",
    "neighbor_sum_matches",
    "subtotal_gap",
    "subtotal_edge",
)


def _number(v):
    return type(v) in (int, float)


def _sum_before(wb, s, r, c, value):
    if value == 0:
        return None
    for dr, dc in ((1, 0), (0, 1)):
        total = count = 0
        for i in range(1, 65):
            v = wb.value(s, r - dr * i, c - dc * i)
            if not _number(v):
                break
            total += v
            count += v != 0
            if count >= 2 and v and math.isclose(total, value, rel_tol=1e-9, abs_tol=1e-10):
                return f"{address(r - dr * i, c - dc * i)}:{address(r - dr, c - dc)}"
    return None


def _ratio(wb, s, r, c, value):
    # Same multiplier across several distinct pairs. Avoid constant blocks,
    # trivial copies and accidental agreement from zeros.
    if value == 0:
        return None
    for dr, dc in ((0, 1), (1, 0)):
        first = wb.value(s, r - dr, c - dc)
        if not _number(first) or first in (0, value, -value):
            continue
        seen = {first}
        for i in (-3, -2, -1, 1, 2, 3):
            rr, cc = r + dc * i, c + dr * i
            a, b = wb.value(s, rr - dr, cc - dc), wb.value(s, rr, cc)
            if (
                _number(a)
                and _number(b)
                and a
                and b
                and math.isclose(b / a, value / first, rel_tol=1e-7)
            ):
                seen.add(a)
        if len(seen) >= 4:
            return address(r - dr, c - dc)
    return None


def _sum_range(wb, s, rep, shift, value):
    if rep.functions != ("SUM",) or len(rep.refs) != 1 or len(rep.items) != 3:
        return None
    ref = rep.refs[0].shifted(*shift)
    src = wb.resolve_sheet(s, ref)
    if not src or not ref.in_bounds() or not 2 <= ref.area <= 256:
        return None
    values = [wb.value(*q) for q in wb.expand(src, ref)]
    if (
        len(values) >= 2
        and all(map(_number, values))
        and math.isclose(sum(values), value, rel_tol=1e-8, abs_tol=1e-9)
    ):
        return ref.to_a1()
    return None


def add_context(f, reasons, wb, node, dom, rep, value, inside_run, aggregates):
    s, r, c = node
    coords = [(r + i, c + j) for i, j in ((0, -1), (-1, 0), (0, 1), (1, 0))]
    f["inside_run"] = float(inside_run)
    f["adjacent_formulas"] = sum((s, i, j) in wb.parsed for i, j in coords) / 4
    f["adjacent_numbers"] = sum(_number(wb.value(s, i, j)) for i, j in coords) / 4
    f["neighbor_support"] = dom.support / 8
    if rep:
        f["neighbor_aggregate"] = float(bool(aggregates.intersection(rep.functions)))
        f["neighbor_cross_sheet"] = float(any(ref.sheet for ref in rep.refs))
        f["neighbor_inputs"] = min(1, len(rep.refs) / 4)
    if _number(value):
        f["number_fractional"] = float(value != round(value))
        f["number_fine_precision"] = float(abs(value - round(value, 5)) > 1e-10)
        f["number_zero"] = float(value == 0)
        repeat = sum(wb.value(s, i, j) == value for i, j in coords)
        f["number_repeats"] = repeat / 4
        span = _sum_before(wb, s, r, c, value)
        if span:
            f["number_equals_sum"] = 1
            reasons.append(f"fixed number equals the sum of {span}")
        base = _ratio(wb, s, r, c, value)
        if base:
            f["number_matches_ratio"] = 1
            reasons.append(f"fixed number has the same ratio to {base} as nearby pairs")
        if rep:
            shift = (r - dom.rep[0], c - dom.rep[1])
            span = _sum_range(wb, s, rep, shift, value)
            if span:
                f["neighbor_sum_matches"] = 1
                reasons.append(
                    f"fixed number matches the sum of {span} implied by a nearby formula"
                )
        if not reasons and repeat and f["number_fine_precision"]:
            reasons.append("adjacent cells repeat this high-precision fixed number")
    elif f["aggregate"]:
        # An apparent total can include an extra blank line or end short.
        for ref in wb.parsed[node].refs:
            if wb.resolve_sheet(s, ref) != s or ref.area <= 1:
                continue
            if ref.c1 == c == ref.c2 and ref.r2 < r:
                gap = r - ref.r2 - 1
            elif ref.r1 == r == ref.r2 and ref.c2 < c:
                gap = c - ref.c2 - 1
            else:
                continue
            f["subtotal_gap"] = min(1, gap / 4)
            ends = (wb.value(s, ref.r1, ref.c1), wb.value(s, ref.r2, ref.c2))
            f["subtotal_edge"] = float(
                any(v is None or (isinstance(v, str) and not v.startswith("=")) for v in ends)
            )
            if f["subtotal_edge"]:
                reasons.append(f"{ref.to_a1()} starts or ends on a blank or text cell")
            break
