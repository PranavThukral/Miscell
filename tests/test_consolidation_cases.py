import re
from collections import Counter, defaultdict

import pytest

from miscell.corpus import evaluate
from miscell.formulas import address, split_address
from tools import consolidation_cases as cc

_TERM = re.compile(r"('(?:[^']|'')+'|[A-Za-z_][A-Za-z0-9_.]*)!\$?([A-Z]+)\$?(\d+)")


@pytest.fixture(scope="module")
def cases():
    return cc.generate()


def _is_formula(v):
    return isinstance(v, str) and v.startswith("=")


def _terms(formula):
    """[(sheet, address)] for each sheet-qualified cell reference, anchors dropped."""
    out = []
    for sheet, col, row in _TERM.findall(formula):
        if sheet.startswith("'"):
            sheet = sheet[1:-1].replace("''", "'")
        out.append((sheet, f"{col}{row}"))
    return out


def _offset(group_addr, member_addr):
    gr, gc = split_address(group_addr)
    mr, mc = split_address(member_addr)
    return mr - gr, mc - gc


def _group_cells(case):
    """Group cells reading at least one member, by address."""
    return {
        k: v for k, v in case.clean.items() if k[0] == case.group and _is_formula(v) and _terms(v)
    }


def _member_offsets(case):
    """The one offset each member is read at across the clean group block."""
    seen = defaultdict(set)
    for (_, addr), v in _group_cells(case).items():
        for sheet, ref in _terms(v):
            seen[sheet].add(_offset(addr, ref))
    return seen


def test_count_distinct_deterministic_and_coverage(cases):
    assert len(cases) == 120
    assert len({frozenset(c.book.items()) for c in cases}) == 120
    assert [c.book for c in cc.generate(4, 9)] == [c.book for c in cc.generate(4, 9)]
    assert [c.book for c in cc.generate(4, 9)] != [c.book for c in cc.generate(5, 9)]
    combos = {(c.family, c.kind, c.axis) for c in cases}
    for family in cc.FAMILIES:
        assert (family, "clean", None) in combos
        for kind in cc.KINDS[1:]:
            for axis in cc.AXES:
                assert (family, kind, axis) in combos
    benign = Counter(x for c in cases for x in c.benign)
    assert set(benign) == set(cc.BENIGN) and min(benign.values()) >= 5
    clean_benign = {x for c in cases if c.kind == "clean" for x in c.benign}
    assert clean_benign == set(cc.BENIGN)
    assert len({c.group for c in cases}) >= 4
    assert len({frozenset(c.members) for c in cases}) >= 20


def test_layouts_vary(cases):
    texts = [v for c in cases for v in c.clean.values() if _is_formula(v)]
    assert any("'" in t and "''" in t for t in texts)  # quoted name with an apostrophe
    assert any(re.search(r"'[^']* [^']*'!", t) for t in texts)  # quoted name with a space
    assert any(re.search(r"!\$[A-Z]+\$\d", t) for t in texts)
    assert any(re.search(r"![A-Z]+\$\d", t) for t in texts)
    assert any(re.search(r"!\$[A-Z]+\d", t) for t in texts)
    group = [v for c in cases for v in _group_cells(c).values()]
    assert any(v.startswith("=SUM(") for v in group) and any("+" in v for v in group)
    offsets = {o for c in cases for os in _member_offsets(c).values() for o in os}
    assert (0, 0) in offsets and len(offsets) >= 6
    tops = {min(split_address(a)[0] for s, a in c.clean if s == c.group) for c in cases}
    assert len(tops) >= 3


def test_only_targets_change(cases):
    for c in cases:
        assert c.book is not c.clean and c.book.keys() == c.clean.keys()
        assert {k for k in c.clean if c.clean[k] != c.book[k]} == c.targets
        if c.kind == "clean":
            assert not c.targets and c.axis is None and c.book == c.clean
            continue
        assert c.targets and c.axis in cc.AXES
        assert all(k[0] == c.group and k in _group_cells(c) for k in c.targets)
        assert not c.targets & c.exceptions
        assert all(_is_formula(c.book[k]) for k in c.targets)


def test_clean_books_evaluate_and_faults_change_values(cases):
    for c in cases:
        for key, v in c.clean.items():
            if _is_formula(v):
                assert evaluate(c.clean, key) is not None, (c.group, key, v)
        for key in c.targets:
            after = evaluate(c.book, key)
            assert after is not None and after != evaluate(c.clean, key)


def test_axis_shape_and_remaining_evidence(cases):
    for c in cases:
        if c.kind == "clean":
            continue
        cells = [split_address(a) for _, a in c.targets]
        rows, cols = {r for r, _ in cells}, {col for _, col in cells}
        intact = [
            split_address(k[1])
            for k in _group_cells(c)
            if k not in c.targets and k not in c.exceptions
        ]
        if c.axis == "single":
            assert len(cells) == 1
        elif c.axis == "row":
            assert len(rows) == 1 and len(cells) >= 3
            assert len({r for r, _ in intact if r not in rows}) >= 2
        else:
            assert len(cols) == 1 and len(cells) >= 2
            assert len({col for _, col in intact if col not in cols}) >= 2
        assert len(intact) >= 2 * len(cells)


def test_clean_group_reads_every_member_once_at_one_offset(cases):
    for c in cases:
        cells = _group_cells(c)
        for key, v in cells.items():
            sheets = [s for s, _ in _terms(v)]
            assert len(sheets) == len(set(sheets))
            if key in c.exceptions:
                assert 1 <= len(sheets) < len(c.members) and set(sheets) < set(c.members)
            else:
                assert sheets and set(sheets) == set(c.members), (key, v)
        offsets = _member_offsets(c)
        assert set(offsets) == set(c.members)
        assert all(len(o) == 1 for o in offsets.values()), (c.group, offsets)
        if "shifted_member" in c.benign:
            assert len({o for os in offsets.values() for o in os}) >= 2


def test_exceptions_are_typed_or_read_blank_members(cases):
    for c in cases:
        offsets = {m: next(iter(o)) for m, o in _member_offsets(c).items()}
        for key in c.exceptions:
            v = c.clean[key]
            if not _is_formula(v):
                assert "adjustment" in c.benign and isinstance(v, int)
                continue
            assert "exception_row" in c.benign
            gr, gc = split_address(key[1])
            for m in set(c.members) - {s for s, _ in _terms(v)}:
                dr, dc = offsets[m]
                assert (m, address(gr + dr, gc + dc)) not in c.clean  # nothing booked there


def _delta(case, key, sheet, ref, offsets):
    dr, dc = _offset(key[1], ref)
    return dr - offsets[sheet][0], dc - offsets[sheet][1]


def test_fault_semantics(cases):
    for c in cases:
        if c.kind == "clean":
            continue
        offsets = {m: next(iter(o)) for m, o in _member_offsets(c).items()}
        signatures = set()
        for key in c.targets:
            before, after = _terms(c.clean[key]), _terms(c.book[key])
            sb, sa = Counter(s for s, _ in before), Counter(s for s, _ in after)
            moved = [(s, _delta(c, key, s, ref, offsets)) for s, ref in after]
            moved = tuple(sorted(m for m in moved if m[1] != (0, 0)))
            if c.kind == "omitted":
                assert len(after) == len(before) - 1 and set(sa) < set(sb) and not moved
            elif c.kind == "duplicate":
                assert max(sa.values()) == 2 and set(sa) <= set(sb) and not moved
            else:
                assert sa == sb and len(moved) == 1
                assert sum(map(abs, moved[0][1])) == 1
            signatures.add((tuple(sorted(sa.items())), moved))
        # A repeated fault is one fill: every target changes the same member the same way.
        assert len(signatures) == 1, (c.kind, c.detail, signatures)


def test_benign_structure_is_present(cases):
    for c in cases:
        read = {s for v in c.clean.values() if _is_formula(v) for s, _ in _terms(v)}
        assert set(c.members) <= read
        others = {s for s, _ in c.clean} - set(c.members) - {c.group}
        unread = {s for s in others if s not in read}
        spare = any(isinstance(v, int) for (s, _), v in c.clean.items() if s in unread)
        assert ("excluded_sheet" in c.benign) == spare
        readers = {}
        for (s, _), v in c.clean.items():
            if s in others and _is_formula(v) and _terms(v):
                readers.setdefault(s, set()).add(frozenset(x for x, _ in _terms(v)))
        assert ("subset" in c.benign) == bool(readers)
        for reads in readers.values():
            assert len(reads) == 1
            only = next(iter(reads))
            assert 2 <= len(only) < len(c.members) and only < set(c.members)
