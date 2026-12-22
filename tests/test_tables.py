import math
import random
import time

import pytest

from miscell import features, tables
from miscell.formulas import address


def signal(out, key, name):
    hit = out.get(key)
    return hit[0][tables.NAMES.index(name)] if hit else 0.0


def evidence(out, key):
    return " | ".join(out[key][1]) if key in out else ""


def numbers(book):
    return [k for k, v in book.items() if type(v) in (int, float)]


def vital(n=14):
    """Births and deaths per year, with natural increase and a birth rate typed in."""
    rng = random.Random(3)
    book = {
        ("V", "A1"): "Population",
        ("V", "B1"): "Births",
        ("V", "C1"): "Deaths",
        ("V", "D1"): "Increase",
        ("V", "E1"): "Birth rate",
    }
    for r in range(2, n + 2):
        pop, births, deaths = (
            rng.randint(40_000_000, 60_000_000),
            rng.randint(1_000_000, 2_000_000),
            rng.randint(800_000, 1_000_000),
        )
        book["V", f"A{r}"] = pop
        book["V", f"B{r}"] = births
        book["V", f"C{r}"] = deaths
        book["V", f"D{r}"] = births - deaths
        book["V", f"E{r}"] = round(1000 * births / pop, 1)  # rounded like a printed rate
    return book


def test_names_are_a_bounded_table_schema():
    assert 8 <= len(tables.NAMES) <= 16
    assert len(set(tables.NAMES)) == len(tables.NAMES)
    assert all(name.startswith("table_") for name in tables.NAMES)


def test_difference_repeated_down_rows_marks_the_result_column():
    book = vital()
    out = tables.signals(book, numbers(book))
    assert signal(out, ("V", "D5"), "table_relation_add") == 1.0
    assert "B5 - C5, as in 13 of 13 other rows" in evidence(out, ("V", "D5"))
    # Births = deaths + increase also holds, but births come before both parts.
    assert signal(out, ("V", "B5"), "table_relation_add") == 0.0
    assert signal(out, ("V", "B5"), "table_relation_total") > 0.9


def test_rounded_rate_per_thousand_is_a_repeated_ratio():
    book = vital()
    out = tables.signals(book, numbers(book))
    assert signal(out, ("V", "E7"), "table_relation_mul") == 1.0
    assert "1000 * B7 / A7" in evidence(out, ("V", "E7"))


def test_percent_of_a_whole_on_the_same_row_is_a_share():
    book = {}
    for r in range(1, 9):
        part, whole = 137 * r + 11, 997 * r + 53
        book["P", f"A{r}"], book["P", f"B{r}"] = part, whole
        book["P", f"C{r}"] = round(100 * part / whole, 2)
    out = tables.signals(book, numbers(book))
    assert signal(out, ("P", "C4"), "table_share") > 0.9
    assert "100 * A4 / B4" in evidence(out, ("P", "C4"))


def test_fixed_divisor_from_a_stored_total_is_a_share_of_it():
    values = [1234.5, 2210.25, 987.75, 3310.0, 1520.5, 2768.0]
    total = sum(values)
    book = {("F", f"B{r}"): x for r, x in enumerate(values, 2)}
    book["F", "B8"] = total
    for r, x in enumerate(values, 2):
        book["F", f"C{r}"] = x / total
    out = tables.signals(book, numbers(book))
    assert signal(out, ("F", "C3"), "table_relation_scale") > 0.8
    assert signal(out, ("F", "C3"), "table_share") > 0.8
    assert f"share of {total:g}" in evidence(out, ("F", "C3"))


def test_column_total_across_blank_rows():
    parts = {2: 120.5, 3: 98.25, 4: 310.0, 6: 45.75, 7: 210.0, 8: 66.5}  # row 5 is blank
    book = {("S", "A1"): "Item", **{("S", f"B{r}"): x for r, x in parts.items()}}
    book["S", "B9"] = sum(parts.values())
    out = tables.signals(book, numbers(book))
    assert signal(out, ("S", "B9"), "table_sum_col") == 1.0
    assert "totals B2:B9 in its column" in evidence(out, ("S", "B9"))


def test_formula_values_are_never_assumed():
    book = {("S", "B2"): 10, ("S", "B3"): 20, ("S", "B4"): "=2+3", ("S", "B5"): 40, ("S", "B6"): 75}
    out = tables.signals(book, numbers(book))
    # 75 = 10 + 20 + 5 + 40 only if the formula were evaluated.
    assert signal(out, ("S", "B6"), "table_sum_col") == 0.0


def test_row_total_left_of_its_parts():
    book = {
        ("R", "A2"): "Restructuring",
        ("R", "B2"): -396.0,
        ("R", "C2"): -120.0,
        ("R", "E2"): -200.0,
        ("R", "F2"): -76.0,
    }
    out = tables.signals(book, numbers(book))
    assert signal(out, ("R", "B2"), "table_sum_row") > 0.7
    assert "B2:F2" in evidence(out, ("R", "B2"))


def test_total_row_beside_a_sum_formula_is_confirmed_against_its_own_block():
    book = {}
    data = {"C": [281, 230, 2296, 1230], "D": [128, 0, 2868, 1365], "E": [87, 250, 2009, 1369]}
    for col, xs in data.items():
        for r, x in enumerate(xs, 2):
            book["B", f"{col}{r}"] = x
    book["B", "A6"] = "Total"
    book["B", "C6"] = "=SUM(C2:C5)"
    book["B", "D6"] = sum(data["D"])
    book["B", "E3"] = "=0+250"  # a formula in the block: E6 cannot be confirmed
    book["B", "E6"] = sum(data["E"])
    out = tables.signals(book, numbers(book))
    assert signal(out, ("B", "D6"), "table_peer_aggregate") == 1.0
    assert "D2:D5, which C6 on the same line totals" in evidence(out, ("B", "D6"))
    assert 0 < signal(out, ("B", "E6"), "table_peer_aggregate") < 1.0
    assert signal(out, ("B", "D2"), "table_peer_aggregate") == 0.0


def test_value_matching_what_a_copied_reference_would_read():
    book = {("Q", f"{c}12"): x for c, x in zip("BCDE", (7.5, 32.6, 22.6, 18.4))}
    book["Q", "B30"] = 7.5
    book["Q", "C30"] = "=+C12"
    book["Q", "D30"] = "=D12"
    book["Q", "E30"] = 19.0  # a stale or different number
    out = tables.signals(book, numbers(book))
    assert signal(out, ("Q", "B30"), "table_peer_copy") == 1.0
    assert "equals B12, which C30" in evidence(out, ("Q", "B30"))
    assert signal(out, ("Q", "E30"), "table_peer_copy") == 0.0


def test_number_inside_a_formula_column_with_matching_inputs():
    book = {}
    for r in range(2, 11):
        book["C", f"A{r}"] = 3 * r + 0.25
        book["C", f"B{r}"] = 17 * r + 0.5
        book["C", f"C{r}"] = f"=A{r}*B{r}"
    book["C", "C7"] = (3 * 7 + 0.25) * (17 * 7 + 0.5)
    out = tables.signals(book, numbers(book))
    assert signal(out, ("C", "C7"), "table_formula_col") == 1.0
    assert "5 of the 5 cells before it in its column are formulas" in evidence(out, ("C", "C7"))
    assert signal(out, ("C", "C7"), "table_relation_mul") == 0.9
    assert "8 formulas in its column read the same cells" in evidence(out, ("C", "C7"))
    assert signal(out, ("C", "A7"), "table_formula_col") == 0.0


def test_run_of_one_detailed_number_copied_along_a_row():
    book = {("L", f"{c}5"): 53.087340688150626 for c in "DEFGHI"}
    book.update({("L", f"{c}6"): 1 for c in "DEFGHI"})
    out = tables.signals(book, numbers(book))
    assert signal(out, ("L", "D5"), "table_repeat_run") == 0.0
    assert signal(out, ("L", "F5"), "table_repeat_run") == 1.0
    assert "repeats D5 (6 copies in a run)" in evidence(out, ("L", "F5"))
    assert 0 < signal(out, ("L", "F6"), "table_repeat_run") < 0.5


def test_copies_and_totals_of_other_areas():
    detail = [1520.25, 2210.5, 987.75, 3310.0]
    book = {("Detail", f"B{r}"): x for r, x in enumerate(detail, 2)}
    book["Summary", "C4"] = sum(detail)
    book["Summary", "C5"] = 2210.5
    book["Summary", "C6"] = 2003  # a year label is not a copied result
    book["Detail", "F9"] = 2003
    out = tables.signals(book, numbers(book))
    assert signal(out, ("Summary", "C4"), "table_total_elsewhere") == 1.0
    assert "total of B2:B5 on Detail" in evidence(out, ("Summary", "C4"))
    assert signal(out, ("Summary", "C5"), "table_copy_elsewhere") == 1.0
    assert "Detail!B3" in evidence(out, ("Summary", "C5"))
    assert signal(out, ("Summary", "C6"), "table_copy_elsewhere") == 0.0
    # A block's own total is not evidence of a copy from elsewhere.
    assert signal(out, ("Detail", "B2"), "table_total_elsewhere") == 0.0


def test_random_inputs_stay_quiet():
    rng = random.Random(11)
    book = {
        ("D", address(r, c)): rng.randint(1000, 99999) for r in range(1, 41) for c in range(1, 9)
    }
    out = tables.signals(book, list(book))
    strong = sum(1 for values, _ in out.values() if max(values) >= 0.5)
    assert strong <= len(book) * 0.02


def test_contract_on_odd_keys_and_values():
    book = vital(6)
    book.update(
        {
            ("V", "F2"): "=B2+1",
            ("V", "G2"): True,
            ("V", "H2"): "note",
            ("V", "I2"): 10**400,
            ("V", "J2"): 1e308,
            ("V", "K2"): -1e308,
        }
    )
    keys = (k for k in [*book, ("V", "Z99"), ("Missing", "A1"), ("V", "ZZZZ0"), ("V", None)])
    out = tables.signals(book, keys)
    assert set(out) <= {k for k in book if type(book[k]) in (int, float)} - {("V", "I2")}
    for values, reasons in out.values():
        assert len(values) == len(tables.NAMES)
        assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in values)
        assert all(isinstance(r, str) and r for r in reasons)
    assert tables.signals({}, [("V", "A1")]) == {}
    assert tables.signals(book, []) == {}


def test_result_does_not_depend_on_requested_keys():
    book = vital()
    full = tables.signals(book, numbers(book))
    assert tables.signals(book, [("V", "D9"), ("V", "E9")]) == {
        k: full[k] for k in [("V", "D9"), ("V", "E9")] if k in full
    }
    assert tables.signals(book, [("v", "D9")]) == {}  # sheet names are exact keys


def test_does_not_run_cell_feature_extraction(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tables must not call features.extract")

    monkeypatch.setattr(features, "extract", refuse)
    book = vital()
    assert tables.signals(book, numbers(book))


@pytest.mark.parametrize("shape", ["narrow", "wide", "column"])
def test_work_stays_bounded(shape):
    rng = random.Random(5)
    if shape == "narrow":
        cells = [(r, c) for r in range(1, 6001) for c in range(1, 4)]
    elif shape == "wide":
        cells = [(r, c) for r in range(1, 91) for c in range(1, 201)]
    else:
        cells = [(r, 1) for r in range(1, 18001)]
    book = {
        ("S", address(r, c)): rng.choice([rng.randint(0, 60), round(rng.random() * 999, 2)])
        for r, c in cells
    }
    start = time.perf_counter()
    tables.signals(book, list(book))
    assert time.perf_counter() - start < 30
