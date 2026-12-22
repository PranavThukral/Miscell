"""Find repeated cross-sheet consolidation faults in one workbook without running it.

A consolidation grid copies one formula across rows and columns, each copy reading
the same relative cell on several sheets. A fault filled through a whole row or
column agrees with itself along that run, so the run is compared with the parallel
runs beside it instead. One difference in one reference is reported only when the
neighbouring runs disagree with it and something independent backs them: a sheet
repeated in place of another, a term reading a different cell from its siblings,
row or column labels that line up only for the neighbours, or neighbours on both
sides. Differences in weights, operators or more than one term are left alone.
"""

from collections import Counter

from . import formulas

__all__ = ["findings"]

_AXES = ((1, 0), (0, 1))  # step along a run: down a column, along a row


def _tokens(book, key):
    """Copy-invariant tokens of a supported formula, or None."""
    value = book.get(key)
    if not isinstance(value, str) or not value.startswith("="):
        return None
    r, c = formulas.split_address(key[1])
    info = formulas.parse(value, r, c)
    if not info.supported or len(info.items) > 128:
        return None
    host = key[0].casefold()
    out = []
    for item in info.items:
        if item.ref is None:
            out.append((item.kind, item.value.upper()))
            continue
        sheet = item.ref.sheet.casefold() if item.ref.sheet is not None else None
        local = item.ref.relative(r, c).split("!")[-1]
        out.append(("ref", None if sheet == host else sheet, local, item.ref))
    # In an additive consolidation the spatial pattern across a grid can be
    # regular even when each individual address was entered with $ anchors.
    # Limit spatial comparison to sums across distinct source sheets. Rate
    # pointers and other non-additive calculations retain their anchors.
    if len(_sheets(out)) >= 2 and _pure_sum(out):
        for j, item in enumerate(out):
            if item[0] == "ref" and item[1] and any(item[3].flags):
                ref = item[3]
                spatial = formulas.Ref(ref.sheet, ref.r1, ref.c1, ref.r2, ref.c2)
                out[j] = ("ref", item[1], spatial.relative(r, c).split("!")[-1], spatial)
    return tuple(out)


def _shape(tokens):
    return tuple(t[:3] for t in tokens)


def _sheets(tokens):
    return Counter(t[1] for t in tokens if t[0] == "ref" and t[1] is not None)


def _pure_sum(tokens):
    for t in tokens:
        if t[0] == "ref":
            if t[3].area != 1:
                return False
        elif t not in (("op", "+"), ("sep", ","), ("func", "SUM"), ("close", ")")):
            return False
    return True


def _compare(mine, theirs):
    """Describe one bounded difference between two token runs, or None."""
    a, b = _shape(mine), _shape(theirs)
    if len(a) == len(b) + 2 and _pure_sum(mine) and _pure_sum(theirs):
        dropped = _compare(theirs, mine)
        if dropped and a.count(a[dropped[1]]) == 2:
            return "duplicate", dropped[1]
        return None
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) != 1 or a[diff[0]][0] != "ref" or b[diff[0]][0] != "ref":
            return None
        i = diff[0]
        if a[i][1] == b[i][1]:
            return "address", i
        if a[i][2] == b[i][2]:
            return "sheet", i
        return None
    if len(a) + 2 == len(b) and _pure_sum(theirs) and _pure_sum(mine):
        for i, t in enumerate(b):
            if t[0] != "ref" or t[1] is None:
                continue
            for j in (i - 1, i + 1):  # the joining operator on either side
                if 0 <= j < len(b) and b[j][0] in ("op", "sep"):
                    lo, hi = min(i, j), max(i, j)
                    if b[:lo] + b[hi + 1 :] == a:
                        return "omission", i
    return None


def _label(book, sheets, sheet, row, col, axis):
    """Nearest typed text before a cell along a row (axis 1) or up a column (axis 0)."""
    sheet = sheets.get(sheet.casefold(), sheet)
    for k in range(1, 64):
        r, c = (row, col - k) if axis else (row - k, col)
        if r < 1 or c < 1:
            return None
        v = book.get((sheet, formulas.address(r, c)))
        if isinstance(v, str) and v.strip() and not v.startswith("="):
            return v.strip().casefold()
    return None


def _aligned(book, sheets, key, ref):
    """Count label agreements and disagreements between a host cell and one reference."""
    r, c = formulas.split_address(key[1])
    other = ref.sheet if ref.sheet is not None else key[0]
    good = bad = 0
    for axis in (0, 1):
        here = _label(book, sheets, key[0], r, c, axis)
        there = _label(book, sheets, other, ref.r1, ref.c1, axis)
        if here and there:
            good += here == there
            bad += here != there
    return good, bad


def _intrinsic(kind, i, mine, theirs):
    """Evidence inside the formula itself that `mine` is the faulty version."""
    if kind == "sheet":
        new, old = mine[i][1], theirs[i][1]
        rest = Counter(t[1] for j, t in enumerate(mine) if t[0] == "ref" and j != i)
        if new is not None and rest[new] and not rest[old] and _sheets(theirs)[new] <= 1:
            return f"reads sheet {mine[i][3].sheet} twice and never reads {theirs[i][3].sheet}"
    if kind == "address":
        siblings = Counter(
            t[2] for j, t in enumerate(mine) if t[0] == "ref" and t[1] is not None and j != i
        )
        if sum(siblings.values()) >= 2 and len(siblings) == 1:
            (common,) = siblings
            if theirs[i][2] == common != mine[i][2]:
                return "one term reads a different cell from the other sheets' terms"
    return None


def _run(book, toks, key, axis):
    sheet = key[0]
    r, c = formulas.split_address(key[1])
    dr, dc = axis
    here = _shape(toks[key])
    cells = [(r, c)]
    for s in (-1, 1):
        i, j = r + s * dr, c + s * dc
        while i > 0 and j > 0:
            k = (sheet, formulas.address(i, j))
            if k not in toks or _shape(toks[k]) != here:
                break
            cells.append((i, j))
            i, j = i + s * dr, j + s * dc
    return sorted(cells)


def _parallel(book, toks, key, cells, axis):
    """Templates of the parallel runs on each side, nearest first, stopping at gaps."""
    sheet = key[0]
    dr, dc = axis
    pr, pc = dc, dr  # perpendicular step
    sides = []
    for s in (-1, 1):
        found = []
        for k in range(1, 64):
            run = []
            for i, j in cells:
                q = (sheet, formulas.address(i + s * k * pr, j + s * k * pc))
                if i + s * k * pr < 1 or j + s * k * pc < 1 or q not in toks:
                    run = None
                    break
                run.append(_shape(toks[q]))
            if not run:
                break
            found.append((run[0] if len(set(run)) == 1 else None, k * s))
        sides.append(found)
    return sides


def _judge(book, sheets, key, mine, theirs, donor, both):
    """Plain reasons that `mine` is the faulty side of one bounded difference, or None."""
    found = _compare(mine, theirs)
    if found is None or not any(t[0] == "ref" and t[1] for t in theirs):
        return None
    kind, i = found
    if kind == "duplicate":
        ref = mine[i][3]
        return kind, ref.to_a1(), ["the same source cell is added twice"]
    if kind == "address" and all(all(t[i][3].flags) for t in (mine, theirs)):
        return None  # a fixed pointer that changes part way down, such as a new rate
    r, c = formulas.split_address(key[1])
    dr, dc = formulas.split_address(donor[1])
    expected = theirs[i][3].shifted(r - dr, c - dc)
    if not expected.in_bounds():
        return None
    reasons = []
    if kind == "omission":
        if not both or _sheets(theirs)[theirs[i][1]] != 1:
            return None  # a subset at the edge of a grid can be a legitimate subtotal
        source = sheets.get(theirs[i][1])
        if (source, formulas.address(expected.r1, expected.c1)) not in book:
            return None  # omitting a blank source can be deliberate
        reasons.append(f"leaves out sheet {expected.sheet}")
    else:
        why = _intrinsic(kind, i, mine, theirs)
        if why:
            reasons.append(why)
        good, bad = _aligned(book, sheets, key, mine[i][3])
        good2, bad2 = _aligned(book, sheets, key, expected)
        if good2 > good and bad2 < bad:
            reasons.append("its row and column labels match only the neighbours' reference")
        if both:
            reasons.append("parallel runs on both sides agree with each other")
    if not reasons:
        return None
    return kind, expected.to_a1(), reasons


def findings(book):
    """Map suspect formula cells to plain evidence for a repeated consolidation fault."""
    sheets = {s.casefold(): s for s, _ in book}
    active = {
        s for (s, _), v in book.items() if isinstance(v, str) and v.startswith("=") and "!" in v
    }
    toks = {k: t for k in sorted(book) if k[0] in active and (t := _tokens(book, k))}
    out = {}
    scanned = set()
    for key, mine in toks.items():
        here = _shape(mine)
        if not any(t[0] == "ref" for t in mine):
            continue
        for axis in _AXES:
            if key in out:
                break
            if (key, axis) in scanned:
                continue
            cells = _run(book, toks, key, axis)
            scanned.update(((key[0], formulas.address(i, j)), axis) for i, j in cells)
            sides = _parallel(book, toks, key, cells, axis)
            if any(shape == here for side in sides for shape, _ in side):
                continue  # another run copies this version
            votes = {}
            for n, side in enumerate(sides):
                for shape, offset in side:
                    if shape is not None:
                        votes.setdefault(shape, [set(), offset, 0])
                        votes[shape][0].add(n)
                        votes[shape][2] += 1
            r, c = formulas.split_address(key[1])
            for shape, (where, offset, lines) in votes.items():
                donor = (key[0], formulas.address(r + offset * axis[1], c + offset * axis[0]))
                both = len(where) == 2 and lines >= 2
                verdict = _judge(book, sheets, key, mine, toks[donor], donor, both)
                if verdict is None:
                    continue
                kind, expected, reasons = verdict
                span = "column" if axis == (1, 0) else "row"
                text = (
                    f"{key[1]} disagrees with {lines} parallel {span} run(s) "
                    f"such as {donor[1]}. Check {expected}. " + ". ".join(reasons)
                )
                out[key] = text
                # The run is one copied decision, so every copy shares the finding.
                for i, j in cells:
                    copy = (key[0], formulas.address(i, j))
                    out.setdefault(copy, f"Same {span} pattern as {key[1]}. {text}")
                break
            if key in out:
                break
    return out
