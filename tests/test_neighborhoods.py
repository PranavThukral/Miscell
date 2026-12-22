import math
import random
import time

import pytest

from miscell import augmented, neighborhoods
from miscell.features import FeatureRow
from miscell.formulas import address

W = 3


def fr(*values, supported=True, axis="", kind="formula"):
    values = values or (0.0,) * W
    return FeatureRow(values=tuple(float(v) for v in values), reasons=("r",), supported=supported,
                      dependents=0, kind=kind, axis=axis)


def blocks(row, width=W):
    v = row.values
    return v[:width], v[width : 2 * width], v[2 * width :]


def approx(a, b):
    return all(math.isclose(x, y, abs_tol=1e-12) for x, y in zip(a, b, strict=True))


def test_names_triple_the_schema():
    base = augmented.names(augmented.PATTERNS)
    out = neighborhoods.names(base)
    assert len(out) == 3 * len(base) and len(set(out)) == len(out)
    assert out[: len(base)] == base


def test_empty_and_inconsistent_widths():
    assert neighborhoods.pack({}, {}) == {}
    rows = {("S", "A1"): fr(1, 2, 3), ("S", "A2"): fr(1, 2)}
    with pytest.raises(ValueError):
        neighborhoods.pack({("S", "A1"): 1, ("S", "A2"): 2}, rows)


def test_lone_cell_has_zero_contrast_and_keeps_other_fields():
    rows = {("S", "B2"): fr(0.1, -0.2, 0.3)}
    out = neighborhoods.pack({("S", "B2"): 5}, rows)
    row = out["S", "B2"]
    own, peer, ref = blocks(row)
    assert own == peer == ref == (0.1, -0.2, 0.3)
    assert row.reasons == ("r",) and row.supported and row.kind == "formula"


def test_column_axis_pools_down_its_column_only_and_excludes_self():
    book = {("S", a): 1 for a in ("A1", "A2", "A3", "B2", "C2")}
    rows = {
        ("S", "A1"): fr(1, 0, 0),
        ("S", "A2"): fr(9, 9, 9, axis="column"),
        ("S", "A3"): fr(0, 1, 0),
        ("S", "B2"): fr(0, 0, 1),
        ("S", "C2"): fr(0, 0, 1),
    }
    _, peer, _ = blocks(neighborhoods.pack(book, rows)["S", "A2"])
    assert approx(peer, (0.5, 0.5, 0.0))


def test_row_axis_pools_along_its_row():
    book = {("S", a): 1 for a in ("A1", "A2", "A3", "B2", "C2")}
    rows = {
        ("S", "A1"): fr(1, 0, 0),
        ("S", "A2"): fr(9, 9, 9, axis="row"),
        ("S", "A3"): fr(1, 0, 0),
        ("S", "B2"): fr(0, 0, 1),
        ("S", "C2"): fr(0, 1, 0),
    }
    _, peer, _ = blocks(neighborhoods.pack(book, rows)["S", "A2"])
    assert approx(peer, (0.0, 0.5, 0.5))


def test_no_axis_pools_both_lines_and_empty_axis_falls_back():
    book = {("S", a): 1 for a in ("B1", "B2", "C2")}
    rows = {("S", "B1"): fr(1, 0, 0), ("S", "B2"): fr(0, 0, 0), ("S", "C2"): fr(0, 1, 0)}
    _, peer, _ = blocks(neighborhoods.pack(book, rows)["S", "B2"])
    assert approx(peer, (0.5, 0.5, 0.0))
    # a row-axis cell with nothing on its row uses its column instead
    rows = {("S", "B1"): fr(1, 0, 0), ("S", "B2"): fr(0, 0, 0, axis="row")}
    _, peer, _ = blocks(neighborhoods.pack(book, rows)["S", "B2"])
    assert approx(peer, (1, 0, 0))


def test_peers_are_bounded_in_count_and_distance():
    n = 60
    book = {("S", f"A{r}"): r for r in range(1, n + 1)}
    rows = {("S", f"A{r}"): fr(r / 100, 0, 0, axis="column") for r in range(1, n + 1)}
    out = neighborhoods.pack(book, rows)
    k = neighborhoods.PEERS
    _, peer, _ = blocks(out["S", "A30"])
    expected = [r / 100 for r in range(30 - k, 30 + k + 1) if r != 30]
    assert math.isclose(peer[0], sum(expected) / len(expected))
    far = {("S", "A1"): fr(1, 0, 0, axis="column"), ("S", f"A{2 + neighborhoods.SPAN}"): fr(0, 1, 0)}
    _, peer, _ = blocks(neighborhoods.pack(book, far)["S", "A1"])
    assert peer == (1, 0, 0)  # beyond SPAN: absent, zero contrast


def test_unsupported_rows_are_kept_but_never_used_as_neighbours():
    book = {("S", "A1"): 1, ("S", "A2"): "=A1+A3", ("S", "A3"): 2, ("S", "A4"): "=A2"}
    rows = {
        ("S", "A1"): fr(1, 0, 0, kind="number"),
        ("S", "A2"): fr(0, 0, 0, supported=False),
        ("S", "A3"): fr(0, 1, 0, kind="number"),
        ("S", "A4"): fr(0, 0, 1),
    }
    out = neighborhoods.pack(book, rows)
    assert list(out) == list(rows)
    own, peer, ref = blocks(out["S", "A2"])
    assert own == (0, 0, 0) and not out["S", "A2"].supported
    assert approx(ref, (0.5, 0.5, 0))  # unsupported host still reads its supported inputs
    _, _, ref = blocks(out["S", "A1"])
    assert ref == (1, 0, 0)  # the unsupported formula reading A1 is not a dependent
    _, peer, ref = blocks(out["S", "A4"])
    assert ref == (0, 0, 1)  # its only precedent is unsupported
    assert approx(peer, (0.5, 0.5, 0))  # column peers A1 and A3; unsupported A2 skipped


def test_precedents_and_dependents_pool_together():
    book = {
        ("S", "A1"): 1, ("S", "B1"): 2, ("S", "D5"): "=A1*B1", ("S", "F9"): "=D5+1",
    }
    rows = {
        ("S", "A1"): fr(1, 0, 0, kind="number"),
        ("S", "B1"): fr(0, 1, 0, kind="number"),
        ("S", "D5"): fr(0, 0, 0),
        ("S", "F9"): fr(0, 0, 1),
    }
    out = neighborhoods.pack(book, rows)
    assert approx(blocks(out["S", "D5"])[2], (1 / 3, 1 / 3, 1 / 3))
    assert approx(blocks(out["S", "A1"])[2], (0, 0, 0))  # dependent D5
    assert approx(blocks(out["S", "F9"])[2], (0, 0, 0))


def test_cross_sheet_references_resolve_case_insensitively():
    book = {
        ("Inputs Sheet", "B2"): 10,
        ("Calc", "C3"): "='inputs sheet'!B2*2",
        ("Calc", "C4"): "=Missing!A1+'Inputs Sheet'!Z99",
    }
    rows = {
        ("Calc", "C3"): fr(0, 0, 0, axis="column"),
        ("Calc", "C4"): fr(0, 0, 1, axis="column"),
        ("Inputs Sheet", "B2"): fr(1, 0, 0, kind="number"),
    }
    out = neighborhoods.pack(book, rows)
    assert blocks(out["Calc", "C3"])[2] == (1, 0, 0)
    assert blocks(out["Inputs Sheet", "B2"])[2] == (0, 0, 0)
    assert blocks(out["Calc", "C4"])[2] == (0, 0, 1)  # missing sheet and empty cell: no neighbour


def test_self_reference_and_text_inputs_are_ignored():
    book = {("S", "A1"): "Label", ("S", "B1"): "=B1+A1"}
    rows = {("S", "B1"): fr(0.2, 0.3, 0.4)}
    own, peer, ref = blocks(neighborhoods.pack(book, rows)["S", "B1"])
    assert own == peer == ref


def test_large_ranges_are_sampled_and_diffuse():
    n = 2000
    book = {("S", f"A{r}"): r for r in range(1, n + 1)}
    book["S", "C1"] = f"=SUM(A1:A{n})"
    book["S", "C2"] = "=SUM(A1:A3)"
    rows = {("S", f"A{r}"): fr(0, 1, 0, kind="number", axis="column") for r in range(1, n + 1)}
    rows["S", "C1"] = fr(1, 0, 0)
    rows["S", "C2"] = fr(0, 0, 1)
    out = neighborhoods.pack(book, rows)
    assert blocks(out["S", "C1"])[2] == (0, 1, 0)
    assert blocks(out["S", "A2"])[2] == (0, 0, 1)  # only the small SUM counts as dependent
    assert blocks(out["S", "A500"])[2] == (0, 1, 0)  # no dependent: zero contrast


def test_whole_column_and_row_references_stay_cheap():
    book, rows = {}, {}
    for r in range(1, 401):
        for c in range(1, 6):
            book["S", address(r, c)] = r * c
            rows["S", address(r, c)] = fr(r / 400, c / 5, 0, kind="number")
    for r in range(1, 401):
        book["S", address(r, 7)] = f"=SUM(A:E)+SUM({r}:{r})"
        rows["S", address(r, 7)] = fr(0, 0, 1, axis="column")
    start = time.perf_counter()
    out = neighborhoods.pack(book, rows)
    assert time.perf_counter() - start < 10
    assert len(out) == len(rows)
    assert all(-1 <= v <= 1 for row in out.values() for v in row.values)


def test_dense_shared_inputs_cap_dependents():
    book = {("S", "A1"): 1}
    rows = {("S", "A1"): fr(1, 0, 0, kind="number")}
    for r in range(1, 3001):
        book["S", f"B{r}"] = "=$A$1*2"
        rows["S", f"B{r}"] = fr(0, r / 3000, 0, axis="column")
    start = time.perf_counter()
    out = neighborhoods.pack(book, rows)
    assert time.perf_counter() - start < 10
    _, _, ref = blocks(out["S", "A1"])
    assert ref[0] == 0 and 0 < ref[1] < 1  # an even sample of readers, not all 3000


def test_keys_subset_matches_full_filter_and_skips_missing():
    rng = random.Random(3)
    book = {}
    for sheet in ("Data", "Calc"):
        for r in range(1, 25):
            book[sheet, f"A{r}"] = rng.randint(1, 99)
            book[sheet, f"B{r}"] = f"=A{r}*2+Data!A{max(1, r - 1)}"
        book[sheet, "B30"] = "=SUM(B1:B24)"
    rows = augmented.extract(book, extended=augmented.PATTERNS)
    full = neighborhoods.pack(book, rows)
    assert list(full) == list(rows)
    keys = {("Calc", "B5"), ("Data", "a3"), ("Data", "B30"), ("Nope", "A1"), ("Calc", "ZZ1"), ("Calc", "bad")}
    part = neighborhoods.pack(book, rows, keys=keys)
    assert list(part) == [k for k in full if k in {("Calc", "B5"), ("Data", "A3"), ("Data", "B30")}]
    assert all(part[k] == full[k] for k in part)
    assert neighborhoods.pack(book, rows, keys=set()) == {}
    assert neighborhoods.pack(book, rows, keys=list(reversed(sorted(keys)))) == part


def test_extract_integration_is_deterministic_and_bounded():
    book = {("L", "A1"): "Item", ("L", "B1"): "Income", ("L", "C1"): "Costs", ("L", "D1"): "Net"}
    for r in range(2, 14):
        book["L", f"B{r}"] = 100 * r
        book["L", f"C{r}"] = 7 * r
        book["L", f"D{r}"] = f"=B{r}-C{r}" if r != 9 else 93 * r
    book["S", "A1"] = "=SUM(L!D2:D13)"
    rows = augmented.extract(book, extended=augmented.PATTERNS)
    width = len(augmented.names(augmented.PATTERNS))
    out = neighborhoods.pack(book, rows)
    again = neighborhoods.pack(dict(reversed(list(book.items()))), rows)
    assert out == again and list(out) == list(rows)
    for key, row in out.items():
        assert len(row.values) == 3 * width
        assert row.values[:width] == rows[key].values
        assert all(math.isfinite(v) and -1 <= v <= 1 for v in row.values)
    own, _, ref = blocks(out["S", "A1"], width)
    assert own != ref  # the cross-sheet total sees its inputs
    assert blocks(out["L", "D5"], width)[2] != own


def test_input_rows_are_not_mutated():
    book = {("S", "A1"): 1, ("S", "A2"): "=A1"}
    rows = {("S", "A1"): fr(1, 0, 0), ("S", "A2"): fr(0, 1, 0)}
    before = dict(rows)
    neighborhoods.pack(book, rows)
    assert rows == before and all(len(r.values) == W for r in rows.values())
