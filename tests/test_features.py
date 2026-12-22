import copy
import math

import pytest

from miscell.features import FEATURE_NAMES, FeatureRow, extract
from miscell.formulas import parse, parse_ref, translate


def test_translated_range_crosses_mixed_anchors():
    ref, _ = parse_ref("$B$4:C5")
    shifted = ref.shifted(-2, -2)
    assert shifted.area == 4
    assert shifted.to_a1() == "A3:$B$4"
    assert shifted.shifted(2, 2) == ref
    book = {("Data", "A3"): 7, ("Data", "B4"): 1, ("Data", "B5"): 6,
            ("Data", "C5"): "=SUM(B$4:B5)"}
    # Comparing the numeric input C3 to C5 would previously divide by zero.
    book["Data","C3"]=8
    assert extract(book,extended=True)["Data","C3"].supported


def sales(n=10, sheet="S"):
    """Header row, then Qty, Price and Amount = Qty * Price down column C."""
    book = {(sheet, "A1"): "Qty", (sheet, "B1"): "Price", (sheet, "C1"): "Amount"}
    for r in range(2, n + 1):
        book[(sheet, f"A{r}")] = r
        book[(sheet, f"B{r}")] = 1.5 * r
        book[(sheet, f"C{r}")] = f"=A{r}*B{r}"
    return book


def training_grid():
    """Weight updates shaped like Miscell's Training!U6, copied down and across."""
    book = {("Labels", "A15"): "Rate", ("Labels", "B15"): 0.1}
    cols = "UVWX"
    inputs = "JKLM"
    for k, (u, j) in enumerate(zip(cols, inputs)):
        book[("Training", f"{j}4")] = k
        book[("Training", f"{u}4")] = k
        book[("Training", f"{u}5")] = 0
    for r in range(6, 14):
        book[("Training", f"B{r}")] = r % 4
        book[("Training", f"D{r}")] = (r + 1) % 4
        for u, j in zip(cols, inputs):
            book[("Training", f"{j}{r}")] = 0.25
            book[("Training", f"{u}{r}")] = (
                f"={u}{r - 1}+Labels!$B$15*(({j}$4=$D{r})-{j}{r})*($B{r}={u}$4)"
            )
    return book


def findings(rows):
    return {k: r.reasons for k, r in rows.items() if r.reasons}


def test_schema_is_bounded_and_finite():
    assert len(FEATURE_NAMES) <= 48
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    book = sales()
    book[("S", "C6")] = "=A6-B6"
    book[("S", "C7")] = 7
    book[("S", "D2")] = "=Nowhere!A1+#REF!"
    book[("S", "D3")] = "=SUM(A:A)+INDIRECT(\"A1\")"
    rows = extract(book)
    assert rows
    for row in rows.values():
        assert isinstance(row, FeatureRow)
        assert len(row.values) == len(FEATURE_NAMES)
        assert all(math.isfinite(v) and -1.0 <= v <= 1.0 for v in row.values)
        assert row.dependents >= 0


def test_clean_copies_have_no_findings():
    rows = extract(sales())
    assert set(rows) == {("S", f"C{r}") for r in range(2, 11)}
    assert findings(rows) == {}
    for row in rows.values():
        assert row.supported and row.kind == "formula" and row.axis == "column"
        assert row.get("mode_match") == 1.0
        assert row.get("sign_flip") == row.get("ref_moved") == row.get("shape_distance") == 0.0
    assert [k for k, row in rows.items() if row.get("bottom_edge")] == [("S", "C10")]


def test_silent_sign_flip_in_weight_update():
    book = training_grid()
    clean = extract(book)
    assert findings(clean) == {}
    book[("Training", "V9")] = book[("Training", "V9")].replace("=V8+", "=V8-")
    rows = extract(book)
    row = rows[("Training", "V9")]
    assert row.get("sign_flip") == 1.0
    assert row.get("mode_match") == -1.0
    assert row.expected == "=V8+Labels!$B$15*((K$4=$D9)-K9)*($B9=V$4)"
    assert row.reasons[0].startswith("expected =V8+Labels!$B$15")
    assert "sign '+' became '-'" in row.reasons
    # Only the edited cell carries evidence; its downstream updates stay clean.
    assert set(findings(rows)) == {("Training", "V9")}
    assert row.dependents == 4  # V10..V13


def test_target_is_masked_from_its_own_neighbourhood():
    book = training_grid()
    before = extract(book)[("Training", "V9")]
    book[("Training", "V9")] = book[("Training", "V9")].replace("=V8+", "=V8-")
    after = extract(book)[("Training", "V9")]
    for name in ("axis", "consensus", "coverage", "both_sides", "other_consensus", "mode_freq"):
        assert before.get(name) == after.get(name), name


def test_reference_shift():
    book = sales()
    book[("S", "C7")] = "=A6*B7"
    row = extract(book)[("S", "C7")]
    assert row.get("ref_moved") == 0.5
    assert row.get("shift_along") < 0 and row.get("shift_across") == 0
    assert row.get("sign_flip") == 0.0
    assert "A6 instead of A7" in row.reasons


def test_operand_swap_and_operator_change():
    book = sales()
    book[("S", "C5")] = "=B5*A5"
    book[("S", "C8")] = "=A8/B8"
    rows = extract(book)
    assert rows[("S", "C5")].get("operand_swap") == 1.0
    assert "operands swapped" in rows[("S", "C5")].reasons
    assert rows[("S", "C8")].get("op_changes") > 0
    assert "operator '*' became '/'" in rows[("S", "C8")].reasons


def test_hardcoded_value_between_copies():
    book = sales()
    book[("S", "C6")] = 54.0
    rows = extract(book)
    row = rows[("S", "C6")]
    assert row.kind == "number" and row.supported
    assert row.get("is_number") == 1.0 and row.get("is_formula") == 0.0
    assert row.get("mode_match") == -1.0 and row.get("both_sides") == 1.0
    assert row.expected == "=A6*B6"
    assert row.reasons[0].startswith("number 54.0 instead of formula =A6*B6")
    # Plain inputs are not candidates.
    assert ("S", "A6") not in rows and ("S", "B6") not in rows


def test_deleted_formula_becomes_blank_candidate():
    book = sales()
    del book[("S", "C5")]
    row = extract(book)[("S", "C5")]
    assert row.kind == "blank" and row.get("is_blank") == 1.0
    assert row.reasons[0].startswith("blank instead of formula =A5*B5")


def test_alternating_inputs_and_formulas_are_not_holes():
    book = {}
    for r in range(2, 8):
        for c in "ACE":
            book[("S", f"{c}{r}")] = r
        for c, prev in (("B", "A"), ("D", "C"), ("F", "E")):
            book[("S", f"{c}{r}")] = f"={prev}{r}*2"
    rows = extract(book)
    assert all(row.kind == "formula" for row in rows.values())
    assert findings(rows) == {}


def totals(short=False):
    book = {("T", "A1"): "Item", ("T", "A10"): "Total"}
    for c in "BCD":
        book[("T", f"{c}1")] = f"Q{'BCD'.index(c) + 1}"
        for r in range(2, 10):
            book[("T", f"{c}{r}")] = r * 10
        book[("T", f"{c}10")] = f"=SUM({c}2:{c}9)"
    if short:
        book[("T", "C10")] = "=SUM(C2:C8)"
    return book


def test_legitimate_totals_row():
    rows = extract(totals())
    assert findings(rows) == {}
    row = rows[("T", "C10")]
    assert row.axis == "row" and row.get("mode_match") == 1.0
    assert row.get("aggregate") == 1.0 and row.get("agg_covers_block") == 1.0
    assert row.get("total_label") == 1.0 and row.get("bottom_edge") == 1.0


def test_short_sum_range():
    row = extract(totals(short=True))[("T", "C10")]
    assert row.expected == "=SUM(C2:C9)"
    assert row.get("range_size_delta") < 0
    assert row.get("agg_covers_block") == 0.0 and row.get("agg_skipped") > 0
    assert "range C2:C8 (7 cells) instead of C2:C9 (8)" in row.reasons
    assert "C2:C8 stops before C9, next to the total" in row.reasons


def test_single_total_below_formula_column_is_legitimate():
    book = sales()
    book[("S", "A11")] = "Total"
    book[("S", "C11")] = "=SUM(C2:C10)"
    rows = extract(book)
    assert findings(rows) == {}
    row = rows[("S", "C11")]
    assert row.get("run_boundary") == 1.0 and row.get("agg_covers_block") == 1.0
    book[("S", "C11")] = "=SUM(C2:C9)"
    assert "C2:C9 stops before C10, next to the total" in extract(book)[("S", "C11")].reasons


def test_running_balance_first_row_is_legitimate():
    book = {("L", "A1"): "Flow", ("L", "B1"): "Balance"}
    for r in range(2, 10):
        book[("L", f"A{r}")] = r
        book[("L", f"B{r}")] = "=A2" if r == 2 else f"=B{r - 1}+A{r}"
    rows = extract(book)
    first = rows[("L", "B2")]
    assert first.get("run_boundary") == 1.0
    assert first.get("expected_hits_empty") >= 0.5
    assert findings(rows) == {}
    assert first.dependents == 7


def test_anchor_lost():
    book = {("S", "F1"): 0.2, ("S", "E1"): "Rate"}
    for r in range(2, 10):
        book[("S", f"A{r}")] = r
        book[("S", f"B{r}")] = f"=A{r}*$F$1"
    rows = extract(book)
    assert findings(rows) == {}
    book[("S", "B6")] = "=A6*F5"
    row = extract(book)[("S", "B6")]
    assert row.get("anchor_change") == 0.5 and row.get("ref_moved") == 0.5
    assert "F5 instead of $F$1" in row.reasons


def summary(target=None):
    book = {("Data", "A1"): "Value", ("Data2", "A1"): "Old"}
    for r in range(2, 10):
        book[("Data", f"A{r}")] = r
        book[("Data2", f"A{r}")] = -r
        book[("Summary", f"B{r}")] = f"=Data!A{r}*2"
    if target:
        book[("Summary", "B5")] = target
    return book


def test_cross_sheet_mismatch():
    assert findings(extract(summary())) == {}
    row = extract(summary("=Data2!A5*2"))[("Summary", "B5")]
    assert row.get("sheet_change") == 1.0 and row.get("cross_sheet") == 1.0
    assert "sheet Data2 instead of Data" in row.reasons


def test_missing_sheet_and_error_reference():
    rows = extract(summary("=Gone!A5*2"))
    assert rows[("Summary", "B5")].get("bad_ref") == 1.0
    assert "refers to missing sheet Gone" in rows[("Summary", "B5")].reasons
    rows = extract(summary("=#REF!*2"))
    assert "contains #REF!" in rows[("Summary", "B5")].reasons


def test_cross_sheet_dependents_and_case_insensitive_sheets():
    book = summary()
    book[("Summary", "C2")] = "=SUM(b2:b9)"
    book[("Other", "A1")] = "=summary!C2+DATA!A2"
    rows = extract(book)
    assert rows[("Summary", "B2")].dependents == 2  # Summary!C2, Other!A1
    assert rows[("Other", "A1")].precedents == 2
    assert rows[("Other", "A1")].get("bad_ref") == 0.0


def test_unsupported_formulas_are_kept():
    book = sales()
    book[("S", "D2")] = "=Rate*C2"
    book[("S", "D3")] = "=SUM(INDIRECT(\"C\"&ROW()))"
    book[("S", "D4")] = "=SUM(C2:C4"
    book[("S", "D5")] = "=[1]Prices!A1"
    rows = extract(book)
    for addr in ("D2", "D3", "D4", "D5"):
        row = rows[("S", addr)]
        assert not row.supported and row.get("unsupported") == 1.0
        assert any(reason.startswith("unsupported: ") for reason in row.reasons)
    assert rows[("S", "D3")].get("dynamic_ref") == 1.0


def test_self_reference():
    book = sales()
    book[("S", "C4")] = "=A4*B4+C4"
    assert "refers to itself (circular)" in extract(book)[("S", "C4")].reasons


def test_horizontal_copies():
    book = {("H", "A1"): "Year", ("H", "A2"): "Revenue", ("H", "A3"): "Growth"}
    for k, c in enumerate("BCDEFG"):
        book[("H", f"{c}1")] = 2020 + k
        book[("H", f"{c}2")] = 100 + k
    for prev, c in zip("BCDEF", "CDEFG"):
        book[("H", f"{c}3")] = f"={c}2/{prev}2-1"
    assert findings(extract(book)) == {}
    book[("H", "E3")] = "=E2/C2-1"
    row = extract(book)[("H", "E3")]
    assert row.axis == "row" and row.get("axis") == 1.0
    assert row.get("shift_along") < 0
    assert "C2 instead of D2" in row.reasons


def test_extract_is_pure_and_deterministic():
    book = totals(short=True)
    snapshot = copy.deepcopy(book)
    first, second = extract(book), extract(book)
    assert book == snapshot
    assert first == second
    assert extract({}) == {}


@pytest.mark.parametrize(
    "text, sheet, area, flags",
    [
        ("A1", None, 1, (False, False, False, False)),
        ("$B$2:C4", None, 6, (True, True, False, False)),
        ("'My ''Q'' Sheet'!A:B", "My 'Q' Sheet", 2 * 1_048_576, (True, False, True, False)),
        ("Data!3:4", "Data", 2 * 16_384, (False, True, False, True)),
    ],
)
def test_parse_ref(text, sheet, area, flags):
    ref, problem = parse_ref(text)
    assert problem == ""
    assert (ref.sheet, ref.area, ref.flags) == (sheet, area, flags)


def test_templates_are_copy_invariant():
    a = parse("=SUM(A1:A3)*$B$1+'X Y'!C2", 4, 1)
    b = parse(translate(a.text, "A4", "D9"), 9, 4)
    assert a.supported and b.supported
    assert a.template == b.template
    assert parse("=a1 + b1", 1, 3).template == parse("=A1+B1", 1, 3).template
    assert parse("=A1+B1", 1, 3).template != parse("=A1-B1", 1, 3).template
    for bad in ("=Sheet1:Sheet3!A1", "=Table1[Col]", "=A1:A3 A2:B2"):
        assert not parse(bad, 5, 5).supported


def test_large_ranges_share_one_node_in_dependency_counts():
    book = {}
    for r in range(2, 42):
        book[("S", f"A{r}")] = r
        book[("S", f"B{r}")] = f"=A{r}/SUM($A$2:$A$41)"
    book[("S", "C2")] = "=SUM(B2:B41)"
    rows = extract(book)
    assert rows[("S", "B5")].dependents == 1  # C2
    assert rows[("S", "B5")].precedents == 41  # A5 plus the 40-cell range
    assert rows[("S", "C2")].precedents == 40
    assert findings(rows) == {}
