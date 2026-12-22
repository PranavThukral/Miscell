import math

import pytest

from miscell import operator_features as of
from miscell.formulas import address

FLIP = {"+": "-", "-": "*", "*": "/", "/": "+"}


def value(obs, name):
    return obs.values[of.NAMES.index(name)]


def sales_book(op="-"):
    """Two years of sales per item, their change and the change as a share."""
    book = {
        ("Sales", "A1"): "Item",
        ("Sales", "B1"): "Sales 2024",
        ("Sales", "C1"): "Sales 2023",
        ("Sales", "D1"): "Change",
        ("Sales", "E1"): "Change %",
        ("Sales", "A6"): "Total",
    }
    for r in range(2, 6):
        book["Sales", f"A{r}"] = f"Item {r}"
        book["Sales", f"B{r}"] = 100 * r
        book["Sales", f"C{r}"] = 90 * r
        book["Sales", f"D{r}"] = f"=B{r}{op}C{r}"
        book["Sales", f"E{r}"] = f"=IF(C{r}=0,0,D{r}/C{r})"
    book["Sales", "D6"] = "=SUM(D2:D5)"
    return book


def flip_run(book, keys):
    out = dict(book)
    for key in keys:
        obs = of.extract(book)[key]
        out[key] = obs.suggest(FLIP[of.OPS[obs.label]])
    return out


def test_schema():
    assert len(of.NAMES) == 128 and len(set(of.NAMES)) == 128
    assert of.OPS == ("+", "-", "*", "/")


def test_long_instruction_does_not_hide_heading():
    book = sales_book()
    book["Sales", "D2"] = "Please use this column to record the difference for each item"
    assert of.extract(book)["Sales", "D3"].heading == "Change"


def test_collection_distinguishes_singletons_pairs_and_reviewable_runs(monkeypatch):
    from miscell import operator_study

    book = sales_book()
    book["Sales", "D8"] = "=B8-C8"
    book["Sales", "D9"] = "=B9-C9"
    book["Sales", "D12"] = "=B12-C12"
    monkeypatch.setattr(operator_study.bulk, "load_book", lambda *_: book)
    result = operator_study._observe((None, {"actual_layout": "cafe"}, "train"))
    assert result["observations"] == 7
    assert result["grouped"] == 6
    assert result["runs"] == 1 and result["run_cells"] == 4


def test_eligible_formulas_and_labels():
    book = {
        ("S", "A1"): "=B1+C1",
        ("S", "A2"): "= $B$2 * 'My sheet'!C2 ",
        ("S", "A3"): "=+B3/C3",
        ("S", "A4"): "=(B4-C4)",
        ("S", "A5"): "=B5-C5-D5",
        ("S", "A6"): "=SUM(B6:C6)",
        ("S", "A7"): "=-B7+C7",
        ("S", "A8"): "=B8*2",
        ("S", "A9"): "=(B9-C9",
        ("S", "A10"): "B10-C10",
        ("S", "A11"): "=Data!b11/data!C11",
        ("My sheet", "C2"): 4,
    }
    obs = of.extract(book)
    assert list(obs) == [("S", "A1"), ("S", "A2"), ("S", "A3"), ("S", "A4"), ("S", "A11")]
    assert [o.label for o in obs.values()] == [0, 2, 3, 1, 3]
    for o in obs.values():
        assert len(o.values) == 128
        assert all(type(x) is float and -1 <= x <= 1 and math.isfinite(x) for x in o.values)


def test_suggest_replaces_only_the_operator():
    book = {("S", "A2"): "= $B$2 * 'A-B sheet'!C2 ", ("S", "A3"): "=+B3+C3"}
    obs = of.extract(book)
    assert obs["S", "A2"].suggest("/") == "= $B$2 / 'A-B sheet'!C2 "
    assert obs["S", "A3"].suggest("-") == "=+B3-C3"
    assert obs["S", "A3"].suggest("+") == "=+B3+C3"
    with pytest.raises(ValueError):
        obs["S", "A3"].suggest("^")


def test_sorted_by_sheet_then_row_and_column():
    book = {("B", "A1"): "=C1+D1", ("A", "B10"): "=C10+D10", ("A", "C2"): "=A2+B2",
            ("A", "AA2"): "=A2+B2", ("A", "B2"): "=C2+D2"}  # fmt: skip
    assert list(of.extract(book)) == [("A", "B2"), ("A", "C2"), ("A", "AA2"), ("A", "B10"),
                                      ("B", "A1")]  # fmt: skip


def test_column_runs_split_at_gaps_and_changed_operands():
    book = {("S", f"D{r}"): f"=B{r}-C{r}" for r in (2, 3, 6, 7)}
    book["S", "D4"] = "=B4*C4"
    book["S", "D5"] = "=SUM(B5:C5)"
    book["S", "D8"] = "=B8-A8"
    obs = of.extract(book)
    groups = {k[1]: o.group for k, o in obs.items()}
    assert groups["D2"] == groups["D3"] == groups["D4"]
    assert groups["D6"] == groups["D7"] != groups["D2"]
    assert len({groups["D6"], groups["D8"], groups["D2"]}) == 3
    assert value(obs["S", "D2"], "run_vertical") == 1.0
    single = obs["S", "D8"]
    assert value(single, "run_vertical") == value(single, "run_horizontal") == 0.0
    assert single.group[1] == "cell"


def test_row_runs_and_blocks_follow_the_longer_direction():
    book = {("S", address(r, c)): f"={address(r - 1, c)}+{address(r, c - 1)}"
            for r in (5, 6) for c in range(2, 14)}  # fmt: skip
    book["S", "A5"] = "Revenue"
    book["S", "A6"] = "Cost"
    obs = of.extract(book)
    assert len({o.group for o in obs.values()}) == 2
    first = obs["S", "C5"]
    assert value(first, "run_horizontal") == 1.0
    assert first.heading == "Revenue" and obs["S", "M6"].heading == "Cost"


def test_flipping_a_run_keeps_inputs_and_group():
    book = sales_book("-")
    run = [("Sales", f"D{r}") for r in range(2, 6)]
    before = of.extract(book)
    for flipped in (flip_run(book, run), flip_run(flip_run(book, run), run)):
        after = of.extract(flipped)
        assert list(after) == list(before)
        for key in before:
            assert after[key].values == before[key].values
            assert after[key].group == before[key].group
            assert after[key].heading == before[key].heading
        assert [after[k].label for k in run] != [before[k].label for k in run]


def test_flipping_only_one_copy_keeps_inputs():
    book = sales_book("+")
    before = of.extract(book)
    book["Sales", "D3"] = "=B3-C3"
    after = of.extract(book)
    assert {k: o.values for k, o in after.items()} == {k: o.values for k, o in before.items()}
    assert after["Sales", "D3"].group == before["Sales", "D3"].group


def test_headings_and_semantic_inputs():
    obs = of.extract(sales_book())
    d2 = obs["Sales", "D2"]
    assert d2.heading == "Change"
    assert value(d2, "target_difference") == 1.0
    assert value(d2, "a_period") == value(d2, "b_period") == 1.0
    assert value(d2, "ab_same_measure_other_time") == 1.0
    assert value(d2, "ab_time_order") == 1.0
    assert value(d2, "dependent_shares_operand") == 1.0
    assert value(d2, "dependent_ratio_heading") == 1.0
    assert value(d2, "run_then_aggregate") == 1.0
    assert value(d2, "operands_precede") == 1.0
    assert value(d2, "b_adjacent") == 1.0 and value(d2, "a_adjacent") == 0.0


def test_anchors_constants_and_cross_sheets():
    book = {
        ("Rates", "A1"): "Tax rate",
        ("Rates", "B1"): 0.2,
        ("Orders", "A1"): "Price",
        ("Orders", "B1"): "Tax",
        ("Orders", "C1"): "Cost per unit",
        ("Orders", "D1"): "Units",
        ("Orders", "A2"): 50,
        ("Orders", "B2"): "=A2*Rates!$B$1",
        ("Orders", "C2"): "=A2/D2",
        ("Orders", "D2"): 4,
    }
    obs = of.extract(book)
    tax = obs["Orders", "B2"]
    assert value(tax, "b_cross_sheet") == 1.0 and value(tax, "a_cross_sheet") == 0.0
    assert value(tax, "b_row_anchor") == value(tax, "b_col_anchor") == 1.0
    assert value(tax, "b_rate") == 1.0 and value(tax, "b_unit_interval") == 1.0
    assert value(tax, "a_rate") == 1.0 and value(tax, "target_amount") == 1.0
    unit = obs["Orders", "C2"]
    assert value(unit, "target_per") == 1.0 and value(unit, "per_names_b") == 1.0
    assert value(unit, "b_quantity") == 1.0


def test_year_headers_dates_and_label_fallback():
    book = {("S", "A1"): "Region", ("S", "B1"): 2023, ("S", "C1"): 2024, ("S", "D1"): "Growth"}
    for r in (2, 3):
        book["S", f"A{r}"] = f"Region {r}"
        book["S", f"B{r}"] = 10.5 * r
        book["S", f"C{r}"] = 12.5 * r
        book["S", f"D{r}"] = f"=C{r}/B{r}"
    book["T", "A1"] = "Started"
    book["T", "B1"] = "4-Nov-2024"
    book["T", "C1"] = "Rate @"
    book["T", "D1"] = 0.25
    book["T", "E1"] = "=B1+D1"
    obs = of.extract(book)
    growth = obs["S", "D2"]
    assert value(growth, "a_period") == value(growth, "b_period") == 1.0
    assert value(growth, "ab_time_order") == 1.0
    assert value(growth, "ab_same_measure_other_time") == 1.0
    assert value(growth, "a_special_constant") == 0.0
    started = obs["T", "E1"]
    assert value(started, "a_date_or_time") == 1.0 and value(started, "b_date_or_time") == 0.0
    assert value(started, "b_rate") == 1.0  # no heading above D1, so the label to its left
    assert value(started, "b_unit_interval") == 1.0


def test_lone_numbers_are_not_headings():
    book = {("S", "B1"): 2023, ("S", "B2"): 5, ("S", "C2"): "=A2*B2", ("S", "A2"): 7}
    obs = of.extract(book)
    assert value(obs["S", "C2"], "b_has_heading") == 0.0


def test_no_formula_text_or_results_leak_into_inputs():
    """Inputs ignore other formulas' operators and any cached result next to them."""
    base = sales_book("-")
    other = dict(base)
    for r in range(2, 6):
        other["Sales", f"E{r}"] = f"=IF(C{r}=0,0,D{r}*C{r})"
    one, two = of.extract(base), of.extract(other)
    assert {k: o.values for k, o in one.items()} == {k: o.values for k, o in two.items()}


def test_books_without_eligible_formulas():
    assert of.extract({}) == {}
    assert of.extract({("S", "A1"): "Total", ("S", "B1"): "=SUM(C1:D1)", ("S", "C1"): 3}) == {}
