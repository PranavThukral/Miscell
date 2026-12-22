import math
import os
import random
import subprocess
import sys
import time

import pytest

from miscell import exceptions, features, formula_patterns, numeric_patterns, structure, tables
from miscell.formulas import address


def signal(out, key, name):
    hit = out.get(key)
    return hit[0][exceptions.NAMES.index(name)] if hit else 0.0


def evidence(out, key):
    return " | ".join(out[key][1]) if key in out else ""


def everything(book):
    return exceptions.signals(book, list(book))


def test_names_are_a_bounded_exception_schema():
    assert 6 <= len(exceptions.NAMES) <= 12
    assert len(set(exceptions.NAMES)) == len(exceptions.NAMES)
    assert all(name.startswith("exception_") for name in exceptions.NAMES)
    others = (tables, structure, formula_patterns, numeric_patterns)
    assert not set(exceptions.NAMES).intersection(n for m in others for n in m.NAMES)


def test_running_calculations_and_their_starting_values():
    book = {("R", "A1"): "Year", ("R", "B1"): "Count", ("R", "C1"): "Balance", ("R", "D1"): "Paid"}
    book["R", "A2"] = 2005
    book["R", "B2"], book["R", "B3"] = 3, 4
    book["R", "C2"] = 100
    for r in range(3, 8):
        book["R", f"A{r}"] = f"=A{r - 1}+1"
        book["R", f"C{r}"] = f"=C{r - 1}+D{r}"
        book["R", f"D{r}"] = 10 * r
    for r in range(4, 8):
        book["R", f"B{r}"] = f"=B{r - 1}+1"
    book["R", "C5"] = 250  # typed into the running balance
    out = everything(book)
    assert signal(out, ("R", "A2"), "exception_running_seed") == 1.0
    assert "starting value" in evidence(out, ("R", "A2"))
    assert signal(out, ("R", "C2"), "exception_running_seed") == 0.5  # C3 and one copy
    # B4 onwards build on B3, but B2 already held a value it could have started from.
    assert signal(out, ("R", "B3"), "exception_running_seed") == -1.0
    assert "a value sits before it" in evidence(out, ("R", "B3"))
    assert signal(out, ("R", "C5"), "exception_running_seed") == -1.0
    assert "breaks a run of copied formulas" in evidence(out, ("R", "C5"))


def projection():
    """Two years of actuals typed in, three projected years calculated, on five rows."""
    book = {("H", "A1"): "Item"}
    for c, year in zip("BCDEF", range(2001, 2006)):
        book["H", f"{c}1"] = str(year)
    for r in range(2, 7):
        book["H", f"A{r}"] = f"Line {r}"
        book["H", f"B{r}"] = 100 * r + 7
        book["H", f"C{r}"] = 110 * r + 3
        for prev, c in zip("CDE", "DEF"):
            book["H", f"{c}{r}"] = f"={prev}{r}*1.05"
    return book


def test_actuals_typed_before_the_projected_years():
    book = projection()
    book["H", "E4"] = 999  # typed into a projected year
    out = everything(book)
    assert signal(out, ("H", "B3"), "exception_history_split") == 1.0
    assert "where its row switches to formulas" in evidence(out, ("H", "B3"))
    assert signal(out, ("H", "E4"), "exception_history_split") == -1.0
    assert "typed between formulas" in evidence(out, ("H", "E4"))


def test_rate_used_as_a_factor_and_a_subtotal_added_like_formulas():
    book = {("P", "B1"): "Rate", ("P", "C1"): 0.07}
    for r in range(2, 7):
        book["P", f"B{r}"] = 1000 + 37 * r
        book["P", f"C{r}"] = f"=B{r}*$C$1"
    for name in ("North", "South", "West"):
        book[name, "B9"] = 1234
    book.update(
        {
            ("S", "A2"): "North",
            ("S", "B2"): "=North!B9",
            ("S", "A3"): "South",
            ("S", "B3"): "=South!B9",
            ("S", "A4"): "East",
            ("S", "B4"): 4120,
            ("S", "A5"): "West",
            ("S", "B5"): "=West!B9",
            ("S", "A6"): "Total",
            ("S", "B6"): "=B2+B3+B4+B5",
        }
    )
    out = everything(book)
    assert signal(out, ("P", "C1"), "exception_read_as_input") == 1.0
    assert "5 formulas use this typed number as a factor" in evidence(out, ("P", "C1"))
    assert signal(out, ("S", "B4"), "exception_read_as_input") == -1.0
    assert signal(out, ("S", "B4"), "exception_total_entry") == -1.0
    assert "B6 adds it alongside 3 formulas" in evidence(out, ("S", "B4"))


def test_entry_a_subtotal_adds_with_other_typed_entries():
    book = {("T", "D1"): "Act."}
    for top in (2, 6, 10):
        book["T", f"D{top}"] = f"=D{top + 1}+D{top + 2}+D{top + 3}"
        for r, x in zip(range(top + 1, top + 4), (2, 6.5, 3)):
            book["T", f"D{r}"] = x + top
    out = everything(book)
    assert signal(out, ("T", "D8"), "exception_total_entry") == 1.0
    assert "D6 adds it with 2 other typed entries" in evidence(out, ("T", "D8"))


def test_label_cue_only_for_cells_that_stand_out():
    book = {("L", "B1"): "Budget", ("L", "C1"): "% change"}
    for r in range(2, 8):
        book["L", f"A{r}"] = 500 + r
        book["L", f"B{r}"] = f"=A{r}*1.1"
        book["L", f"C{r}"] = f"=B{r}/A{r}-1"
    book["L", "B4"] = 560
    book["L", "C5"] = 0.1
    out = everything(book)
    assert signal(out, ("L", "C5"), "exception_derived_label") == 1.0
    assert "labelled '%', like a calculation" in evidence(out, ("L", "C5"))
    assert signal(out, ("L", "B4"), "exception_derived_label") == 0.0
    # Typed figures in a column of typed figures are not exceptions at all.
    assert ("L", "A4") not in out


def test_same_result_under_any_hash_seed():
    # Two formula shapes tie around B4, its own among them; the outcome must not
    # follow the order of a set of strings.
    script = (
        "from miscell import exceptions\n"
        "book = {('Q', f'A{r}'): r * 7 for r in range(2, 8)}\n"
        "book.update({('Q', f'B{r}'): f'=A{r}*2' for r in (2, 3, 4)})\n"
        "book.update({('Q', f'B{r}'): f'=A{r}+1' for r in (5, 6)})\n"
        "book[('Q', 'B1')] = '% change'\n"
        "print(sorted(exceptions.signals(book, list(book)).items()))\n"
    )
    runs = set()
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
        )
        runs.add(done.stdout)
    assert len(runs) == 1


def test_totals_side_by_side_and_their_range_edges():
    book = {("E", "A1"): "Region", ("E", "B1"): "Q1", ("E", "C1"): "Q2", ("E", "D1"): "Q3"}
    for r in range(2, 5):
        book["E", f"A{r}"] = f"Area {r}"
        book["E", f"B{r}"] = 40 * r + 1
        book["E", f"D{r}"] = 30 * r + 7
        if r > 2:
            book["E", f"C{r}"] = 50 * r + 3
    book.update(
        {
            ("E", "A5"): "Total",
            ("E", "B5"): "=SUM(B2:B4)",
            ("E", "C5"): "=SUM(C2:C4)",  # C2 is empty, but row 2 holds figures
            ("E", "D5"): "=SUM(D1:D4)",  # takes in the heading row
            ("E", "E5"): "=SUM(E3:E4)",
            ("E", "E3"): 5,
            ("E", "E4"): 6,
        }
    )
    out = everything(book)
    assert signal(out, ("E", "C5"), "exception_total_edges") == 1.0
    assert "holds figures elsewhere" in evidence(out, ("E", "C5"))
    assert signal(out, ("E", "D5"), "exception_total_edges") == -1.0
    assert "takes in D1" in evidence(out, ("E", "D5"))
    assert signal(out, ("E", "B5"), "exception_total_edges") == 0.0
    # B5 and C5 agree with each other; D5 and E5 each cover their own span.
    assert signal(out, ("E", "B5"), "exception_total_peers") == pytest.approx(-1 / 3)
    assert signal(out, ("E", "E5"), "exception_total_peers") == -1.0
    assert "3 of 3 totals in its row cover a different span" in evidence(out, ("E", "E5"))


def test_contract_on_odd_keys_and_values():
    book = projection()
    book.update(
        {
            ("H", "G2"): True,
            ("H", "H2"): "   ",
            ("H", "I2"): float("nan"),
            ("H", "J2"): 10**400,
            ("H", "K2"): "=#REF!+1",
            ("H", "L2"): "=SUM(",
        }
    )
    keys = [*book, ("H", "Z99"), ("Missing", "A1"), ("H", "ZZZZ0"), ("H", None)]
    out = exceptions.signals(book, iter(keys))
    assert set(out) <= set(book)
    for values, reasons in out.values():
        assert len(values) == len(exceptions.NAMES)
        assert all(math.isfinite(v) and -1.0 <= v <= 1.0 for v in values)
        assert any(values)
        assert all(isinstance(r, str) and r for r in reasons)
    assert exceptions.signals({}, [("H", "A1")]) == {}
    assert exceptions.signals(book, []) == {}


def test_result_does_not_depend_on_requested_keys():
    book = projection()
    book["H", "E4"] = 999
    full = everything(book)
    some = [("H", "B3"), ("H", "E4"), ("H", "D5")]
    assert exceptions.signals(book, some) == {k: full[k] for k in some if k in full}
    assert exceptions.signals(book, [("h", "B3")]) == {}  # sheet names are exact keys


def test_does_not_run_cell_feature_extraction(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("exceptions must not call features.extract")

    monkeypatch.setattr(features, "extract", refuse)
    assert everything(projection())


def test_plain_data_stays_quiet():
    rng = random.Random(11)
    book = {
        ("D", address(r, c)): rng.randint(1000, 99999) for r in range(1, 41) for c in range(1, 9)
    }
    assert everything(book) == {}


@pytest.mark.parametrize("shape", ["narrow", "wide", "column", "sparse"])
def test_work_stays_bounded(shape):
    rng = random.Random(5)
    if shape == "narrow":
        cells = [(r, c) for r in range(1, 6001) for c in range(1, 4)]
    elif shape == "wide":
        cells = [(r, c) for r in range(1, 91) for c in range(1, 201)]
    elif shape == "column":
        cells = [(r, 1) for r in range(1, 18001)]
    else:
        cells = [(rng.randint(1, 1_000_000), rng.randint(1, 16_000)) for _ in range(20000)]
    book = {}
    for r, c in cells:
        roll = rng.random()
        if roll < 0.5:
            book["S", address(r, c)] = rng.choice(
                [rng.randint(0, 60), round(rng.random() * 999, 2)]
            )
        elif roll < 0.8 and r > 1:
            book["S", address(r, c)] = f"={address(r - 1, c)}*1.05+{address(r, max(1, c - 1))}"
        elif r > 10:
            book["S", address(r, c)] = f"=SUM({address(r - 10, c)}:{address(r - 1, c)})"
        else:
            book["S", address(r, c)] = "label"
    start = time.perf_counter()
    exceptions.signals(book, list(book))
    assert time.perf_counter() - start < 30
