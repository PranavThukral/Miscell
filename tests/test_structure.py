import math
import time

import pytest

from miscell import features
from miscell.structure import NAMES, signals


def get(out, key, name):
    return out[key][0][NAMES.index(name)]


def notes(out, key):
    return " | ".join(out[key][1])


def cells(book):
    """Every number and formula in the book."""
    return [
        k
        for k, v in book.items()
        if not isinstance(v, bool) and (isinstance(v, (int, float)) or str(v).startswith("="))
    ]


def flagged(out, name):
    return {k for k in out if get(out, k, name) > 0}


def rates(n=40):
    """Rows of Births and Deaths; the Natural change column is computed only near the end."""
    book = {("V", "A1"): "Year", ("V", "B1"): "Births", ("V", "C1"): "Deaths"}
    book[("V", "D1")] = "Natural change"
    for r in range(2, n + 2):
        book[("V", f"A{r}")] = 1950 + r
        book[("V", f"B{r}")] = 1000 + 7 * r
        book[("V", f"C{r}")] = 400 + 3 * r
        book[("V", f"D{r}")] = 600 + 4 * r  # pasted values
    for r in (n + 2, n + 3):
        book[("V", f"A{r}")] = 1950 + r
        book[("V", f"B{r}")] = 1000 + 7 * r
        book[("V", f"C{r}")] = 400 + 3 * r
        book[("V", f"D{r}")] = f"=B{r}-C{r}"
    return book


def month(name, total="=SUM(B2:B5)"):
    book = {(name, "A1"): "Item", (name, "B1"): "Amount"}
    for r, item in enumerate(("Rent", "Power", "Staff", "Travel"), 2):
        book[(name, f"A{r}")] = item
        book[(name, f"B{r}")] = 100 * r
    book[(name, "A6")] = "Total"
    book[(name, "B6")] = total
    return book


def test_schema_and_return_contract():
    assert 8 <= len(NAMES) <= 14
    assert len(set(NAMES)) == len(NAMES)
    assert all(name.startswith("structure_") for name in NAMES)
    book = rates()
    book[("V", "E2")] = "=Nowhere!A1+#REF!"
    book[("V", "E3")] = '=SUM(A:A)+INDIRECT("A1")'
    book[("V", "E4")] = "=1/0"
    keys = cells(book) + [("V", "z99"), ("Absent", "A1"), ("V", "d2"), ("V", "D2")]
    out = signals(book, iter(keys))
    assert set(out) == set(keys)
    for vals, evidence in out.values():
        assert len(vals) == len(NAMES)
        assert all(type(v) is float and math.isfinite(v) and -1 <= v <= 1 for v in vals)
        assert isinstance(evidence, tuple) and all(isinstance(e, str) and e for e in evidence)
        assert len(evidence) == sum(v > 0 for v in vals)
    assert out[("V", "d2")] == out[("V", "D2")]
    assert out[("V", "z99")] == ((0.0,) * len(NAMES), ())
    assert out[("Absent", "A1")] == ((0.0,) * len(NAMES), ())
    assert signals(book, []) == {}
    assert signals({}, [("S", "A1")]) == {("S", "A1"): ((0.0,) * len(NAMES), ())}


def test_needs_no_feature_extraction(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("extract must not run")

    monkeypatch.setattr(features, "extract", boom)
    assert signals(rates(), [("V", "D2")])[("V", "D2")][0][0] > 0


def test_formula_far_down_the_column_applies_to_pasted_values():
    book = rates()
    out = signals(book, cells(book))
    hit = flagged(out, "structure_line_template")
    assert hit == {("V", f"D{r}") for r in range(2, 42)}
    assert get(out, ("V", "D2"), "structure_line_template") == pytest.approx(2 / 3)
    assert notes(out, ("V", "D2")).startswith(
        "D42 and 1 other in this column compute =B42-C42 from its own row; "
        "here that would read B2, C2, but this cell is the fixed number 608"
    )
    # Inputs and the year column are never projected onto.
    assert not any(k[1][0] in "ABC" for k in hit)


def test_column_total_applies_along_its_row_but_not_into_labels():
    book = {("P", "A1"): "Line", ("P", "B1"): "Rate"}
    for c in "CDEF":
        book[("P", f"{c}1")] = f"Q{'CDEF'.index(c) + 1}"
    for r in range(2, 6):
        book[("P", f"A{r}")] = f"line {r}"
        book[("P", f"B{r}")] = 0.5
        for c in "CDEF":
            book[("P", f"{c}{r}")] = r * 10
    book[("P", "A6")] = "Total"
    book[("P", "B6")] = 2.0  # a parameter left of the totals
    book[("P", "C6")] = "=SUM(C2:C5)"
    book[("P", "D6")] = 140  # typed-in total
    book[("P", "E6")] = "=SUM(E2:E5)"
    book[("P", "F6")] = "=SUM(F2:F5)"
    out = signals(book, cells(book))
    assert flagged(out, "structure_line_template") == {("P", "D6")}
    assert "would read D2:D5" in notes(out, ("P", "D6"))


def test_running_counts_and_links_are_not_projected():
    book = {("S", "A1"): 1, ("S", "B1"): 5, ("S", "C1"): "=A1"}
    for r in range(2, 30):
        book[("S", f"A{r}")] = f"=1+A{r - 1}"  # a counter copied down its column
        book[("S", f"B{r}")] = 5 * r
        book[("S", f"C{r}")] = f"=A{r}"  # a bare link
        book[("S", f"D{r}")] = 7
    out = signals(book, cells(book))
    assert not flagged(out, "structure_line_template")


def test_label_computed_in_an_earlier_block():
    book = {}
    for top in (1, 10):
        book[("R", f"A{top}")] = "Region"
        book[("R", f"B{top}")] = "Sales"
        for i, name in enumerate(("North", "South", "West")):
            book[("R", f"A{top + 1 + i}")] = name
            book[("R", f"B{top + 1 + i}")] = 10 * (i + 1) + top
        book[("R", f"A{top + 4}")] = "Total"
    book[("R", "B5")] = "=SUM(B2:B4)"
    book[("R", "B14")] = 93
    out = signals(book, cells(book))
    assert flagged(out, "structure_stacked_label") == {("R", "B14")}
    assert "1 of 1 other cells in this column labelled 'Total' are formulas, such as B5" in notes(
        out, ("R", "B14")
    )


def test_consolidated_inputs_are_not_missing_formulas():
    book = {}
    for name in ("North", "South"):
        book.update(month(name))
    summary = month("All")
    for r in range(2, 6):
        summary[("All", f"B{r}")] = f"=North!B{r}+South!B{r}"
    book.update(summary)
    out = signals(book, cells(book))
    for name in NAMES:
        assert not flagged(out, name), name


def test_same_layout_sheets():
    book = {}
    for name in ("Jan", "Feb", "Mar", "Apr"):
        book.update(month(name))
    book[("Feb", "B6")] = 1400  # typed in
    book[("Mar", "B6")] = "=SUM(B2:B4)"  # stops early
    out = signals(book, cells(book))
    assert flagged(out, "structure_parallel_missing") == {("Feb", "B6")}
    assert get(out, ("Feb", "B6"), "structure_parallel_missing") == pytest.approx(3 / 4)
    assert "3 of 3 sheets with the same layout hold a formula in B6" in notes(out, ("Feb", "B6"))
    assert flagged(out, "structure_parallel_mismatch") == {("Mar", "B6")}
    assert "use =SUM(B2:B5) in B6" in notes(out, ("Mar", "B6"))
    assert get(out, ("Jan", "B6"), "structure_parallel_mismatch") < 0  # Apr agrees
    assert get(out, ("Jan", "B2"), "structure_parallel_missing") == 0  # inputs everywhere


def sections(grand="=D7+D14+D21", d14="=SUM(D9:D13)"):
    book = {("C", "A1"): "Costs", ("C", "D1"): "Amount"}
    for start, label in ((2, "Staff"), (9, "Premises"), (16, "Travel")):
        book[("C", f"A{start}")] = label
        for r in range(start + 1, start + 5):
            book[("C", f"D{r}")] = 10 * r
        book[("C", f"A{start + 5}")] = f"Total {label.lower()}"
    book[("C", "D7")] = "=SUM(D2:D6)"
    book[("C", "D14")] = d14
    book[("C", "D21")] = "=SUM(D16:D20)"
    book[("C", "A23")] = "All costs"
    book[("C", "D23")] = grand
    return book


def test_hardcoded_subtotal_among_added_formulas():
    book = sections(d14=600)
    out = signals(book, cells(book))
    assert flagged(out, "structure_operand_peers") == {("C", "D14")}
    assert notes(out, ("C", "D14")).startswith(
        "D23 (=D7+D14+D21) adds this fixed number alongside formulas of one form, D7 and D21"
    )


def test_grand_total_skips_an_unused_subtotal():
    assert not flagged(signals(sections(), cells(sections())), "structure_skipped_peer")
    book = sections(grand="=D7+D21")
    out = signals(book, cells(book))
    assert flagged(out, "structure_skipped_peer") == {("C", "D23")}
    assert "adds D7 and D21 but not D14" in notes(out, ("C", "D23"))
    # A total right below one subtotal still answers for the section before it.
    book = sections(grand="=D21")
    book[("C", "D22")] = book.pop(("C", "D23"))
    out = signals(book, cells(book))
    assert "adds D21 but not D7, D14" in notes(out, ("C", "D22"))
    # Once something else reads D14, leaving it out is a choice, not an omission.
    book = sections(grand="=D7+D21")
    book[("C", "F14")] = "=D14*2"
    assert not flagged(signals(book, cells(book)), "structure_skipped_peer")


def test_listed_numbers_skip_one():
    book = {("L", f"B{r}"): r for r in range(5, 10)}
    book[("L", "B11")] = "=B5+B6+B8+B9"
    out = signals(book, cells(book))
    assert "adds B5, B6, B8 and B9 but not B7" in notes(out, ("L", "B11"))
    book[("L", "B11")] = "=B5+B7+B9"  # every other row, deliberately
    assert not flagged(signals(book, cells(book)), "structure_skipped_peer")


def test_double_counting():
    book = sections(grand="=SUM(D2:D21)")
    out = signals(book, cells(book))
    assert flagged(out, "structure_double_count") == {("C", "D23")}
    assert "includes the subtotal D7 (=SUM(D2:D6)) as well as D2:D6" in notes(out, ("C", "D23"))
    book = sections(grand="=D7+D14+D21+D14")
    assert "adds D14 twice" in notes(signals(book, cells(book)), ("C", "D23"))
    book = sections(grand="=SUM(D2:D21)-D7-D14-D21")  # removes what it counted twice
    assert not flagged(signals(book, cells(book)), "structure_double_count")


def test_run_over_parallel_sheets():
    book = {}
    names = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug")
    for name in names:
        book.update(month(name))
    for i, name in enumerate(names, 2):
        book[("Year", f"A{i}")] = name
        book[("Year", f"B{i}")] = f"={name}!B6"
    clean = signals(book, cells(book))
    assert not flagged(clean, "structure_sheet_sequence")
    book[("Year", "B4")] = "=Mar!B5"  # wrong row
    book[("Year", "B6")] = "=Apr!B6"  # May row reads April again
    out = signals(book, cells(book))
    assert flagged(out, "structure_sheet_sequence") == {("Year", "B4"), ("Year", "B6")}
    assert "read the same cells on a different sheet each" in notes(out, ("Year", "B4"))
    assert "should read May rather than Apr" in notes(out, ("Year", "B6"))
    # Without a usable sheet order a repeated sheet is still reported, on both cells.
    shuffled = {k: book[k] for k in sorted(book, key=lambda k: (k[0] != "Year", k[0]))}
    del shuffled[("Year", "B4")]
    out = signals(shuffled, cells(shuffled))
    assert {("Year", "B5"), ("Year", "B6")} <= flagged(out, "structure_sheet_sequence")


def test_literal_copies_a_shared_input():
    book = {("T", "A1"): "Tax", ("T", "B1"): 0.0725}
    for r in range(3, 9):
        book[("T", f"A{r}")] = 100 * r
        book[("T", f"B{r}")] = f"=A{r}*$B$1"
    book[("T", "B9")] = "=A9*0.0725"
    book[("T", "C3")] = "=A3*0.5"
    out = signals(book, cells(book))
    assert flagged(out, "structure_literal_shadow") == {("T", "B9")}
    assert "uses the fixed value 0.0725, which 6 formulas read from B1" in notes(out, ("T", "B9"))


def test_far_formula_one_reference_away():
    book = {}
    for r in range(2, 8):
        book[("N", f"A{r}")] = r
        book[("N", f"B{r}")] = 2 * r
        book[("N", f"C{r}")] = f"=A{r}*B{r}"
    for r in range(20, 23):
        book[("N", f"A{r}")] = r
        book[("N", f"B{r}")] = 2 * r
    book[("N", "C21")] = "=A21*B22"  # far below the copies, one row off
    book[("N", "E21")] = "=A21*B21*2"  # another shape altogether
    out = signals(book, cells(book))
    assert flagged(out, "structure_near_miss") == {("N", "C21")}
    assert notes(out, ("N", "C21")) == (
        "6 formulas on this sheet such as C7 (=A7*B7) have the same form; copied here they "
        "would read B21 where this one reads B22"
    )


def test_cost_is_bounded_for_large_books():
    book = {}
    for s in range(8):
        sheet = f"S{s}"
        book[(sheet, "A1")] = "Item"
        for r in range(2, 1252):
            book[(sheet, f"A{r}")] = f"item {r}"
            book[(sheet, f"B{r}")] = r
            book[(sheet, f"C{r}")] = r % 7
            book[(sheet, f"D{r}")] = f"=B{r}*C{r}"
            book[(sheet, f"E{r}")] = f"=SUM($D$2:D{r})"
        book[(sheet, "B1253")] = "=SUM(B2:B1252)"
    assert len(book) > 50_000
    start = time.perf_counter()
    out = signals(book, list(book))
    assert time.perf_counter() - start < 30
    assert len(out) == len(book)
