"""Find repeated wrong cross-sheet references through the inverse reference map.

Formulas of one shape on one sheet that read single cells of another sheet usually
map host cells onto source cells by one fixed displacement, so the source grid is
covered once. A filled run whose reference slipped by one row or column breaks that
cover: the cells it should read are left as gaps, and the cells it does read either
collide with cells its neighbours already read or overhang the neighbours' extent.
A run is reported only when the displacement is held by most of the family, the
neighbours of the run keep it, and the slip leaves a gap with real values behind
and a collision or an aligned overhang ahead. No formula is evaluated.
"""

from collections import Counter, defaultdict

from . import formulas

__all__ = ["findings"]

_UNITS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_MIN_FAMILY = 6  # host cells holding the dominant displacement


def _valid(value):
    return type(value) in (int, float) or isinstance(value, str) and value.startswith("=")


def _edges(book):
    """Yield (family, host, source, displacement) for single-cell cross-sheet refs."""
    for (sheet, addr), value in book.items():
        if not isinstance(value, str) or not value.startswith("=") or "!" not in value:
            continue
        r, c = formulas.split_address(addr)
        info = formulas.parse(value, r, c)
        if not info.supported or len(info.items) > 128:
            continue
        host = sheet.casefold()
        # Shape without offsets, so a slipped copy stays in its original family.
        shape = tuple(
            ("ref", i.ref.sheet.casefold() if i.ref.sheet else None, i.ref.area > 1, i.ref.flags)
            if i.ref is not None
            else (i.kind, i.value.upper())
            for i in info.items
        )
        seen = Counter()
        for i in info.items:
            ref = i.ref
            if ref is None or ref.sheet is None or ref.area != 1:
                continue
            src = ref.sheet.casefold()
            if src == host or (ref.abs_r1 and ref.abs_c1):
                continue  # fixed pointers such as a rate cell are not mappings
            k = seen[src]
            seen[src] += 1
            # Anchored coordinates stay absolute; relative ones become offsets.
            d = (ref.r1 if ref.abs_r1 else ref.r1 - r, ref.c1 if ref.abs_c1 else ref.c1 - c)
            yield (sheet, ref.sheet, shape, k), (r, c), (ref.r1, ref.c1), d


def _components(cells):
    """4-connected components of a set of grid cells."""
    left = set(cells)
    while left:
        stack = [left.pop()]
        part = []
        while stack:
            r, c = stack.pop()
            part.append((r, c))
            for dr, dc in _UNITS:
                if (q := (r + dr, c + dc)) in left:
                    left.remove(q)
                    stack.append(q)
        yield sorted(part)


def _source(sheets, family, cell):
    return sheets.get(family[1].casefold()), formulas.address(*cell)


def _judge(book, sheets, family, part, e, D, home, cover, src_of):
    """Return evidence text for a slipped run, or None."""
    n = len(part)
    if n < 2:
        return None
    rows = {r for r, _ in part}
    cols = {c for _, c in part}
    if len(rows) > 1 and len(cols) > 1:
        axis = None  # a slipped block
    else:
        axis = (1, 0) if len(rows) > 1 else (0, 1)
    actual = [src_of[h] for h in part]
    expected = [(a[0] - e[0], a[1] - e[1]) for a in actual]
    if not all(_valid(book.get(_source(sheets, family, x))) for x in expected):
        return None  # the neighbours' reading must point at real values
    mine = set(actual)
    gaps = sum(x not in cover and x not in mine for x in expected)
    hits = sum(a in cover for a in actual)
    if not gaps:
        return None
    # Neighbours across the run must keep the dominant displacement.
    across = [(0, 1), (0, -1)] if axis == (1, 0) else [(1, 0), (-1, 0)]
    sides = [sum((h[0] + dr, h[1] + dc) in home for h in part) for dr, dc in across]
    if axis is not None and e in (axis, (-axis[0], -axis[1])):
        # A slip along the run: only the ends move, so the run must be long and
        # framed on both sides by runs that read the cells it skipped and stop
        # before the cell it adds.
        if n < 3 or min(sides) < n:
            return None
        expected_cells = set(expected)
        over = sum(a not in cover and a not in expected_cells for a in actual)
        if hits + over < 1:
            return None
        what = "collides with a neighbour" if hits else "runs past the neighbours"
        return (
            f"slips by {e[0]},{e[1]} along the run against {sum(sides)} aligned "
            f"neighbour cells on both sides; it skips {gaps} source cell(s) and {what}"
        )
    # A slip across the run lands on cells another run already reads.
    if hits < 2 or 2 * hits < n or gaps < 2 or max(sides) == 0:
        return None
    return (
        f"slips by {e[0]},{e[1]} onto {hits} source cell(s) already read by "
        f"neighbouring formulas and leaves {gaps} expected source cell(s) unread"
    )


def findings(book):
    """Map suspect formula cells to plain evidence for a repeated slipped mapping."""
    sheets = {s.casefold(): s for s, _ in book}
    families = defaultdict(dict)
    for family, host, source, d in _edges(book):
        families[family][host] = (source, d)
    out = {}
    for family, edges in families.items():
        counts = Counter(d for _, d in edges.values())
        D, top = counts.most_common(1)[0]
        if top < _MIN_FAMILY or 2 * top < len(edges):
            continue
        home = {h for h, (_, d) in edges.items() if d == D}
        cover = Counter(edges[h][0] for h in home)
        if len(cover) * 4 < len(home) * 3:
            continue  # the usual mapping is not one-to-one enough to read gaps
        src_of = {h: s for h, (s, _) in edges.items()}
        for e in _UNITS:
            slipped = (D[0] + e[0], D[1] + e[1])
            hosts = [h for h, (_, d) in edges.items() if d == slipped]
            if not hosts or len(hosts) * 2 >= top:
                continue
            for part in _components(hosts):
                why = _judge(book, sheets, family, part, e, D, home, cover, src_of)
                if why is None:
                    continue
                first = formulas.address(*part[0])
                last = formulas.address(*part[-1])
                text = (
                    f"{family[0]}!{first}:{last} reads {family[1]} with a shifted "
                    f"reference: it {why}"
                )
                for h in part:
                    out[family[0], formulas.address(*h)] = text
    return out
