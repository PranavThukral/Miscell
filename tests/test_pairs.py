import copy
import math
import random

import pytest

from miscell import pairs
from miscell.corpus import demo_books
from miscell.features import EXPAND_LIMIT, EXTENDED_NAMES

FAULTS = set(pairs.WEIGHTS)
IS_NUMBER = EXTENDED_NAMES.index("is_number")
IS_FORMULA = EXTENDED_NAMES.index("is_formula")


def sales(n=12, sheet="S"):
    """Qty and Price inputs, Amount = Qty * Price * $F$1 down column C, total below."""
    book = {(sheet, "A1"): "Qty", (sheet, "B1"): "Price", (sheet, "C1"): "Amount"}
    book[(sheet, "E1")] = "Rate"
    book[(sheet, "F1")] = 1.2
    for r in range(2, n + 1):
        book[(sheet, f"A{r}")] = r
        book[(sheet, f"B{r}")] = 1.5 * r
        book[(sheet, f"C{r}")] = f"=A{r}*B{r}*$F$1"
    book[(sheet, f"B{n + 1}")] = "Total"
    book[(sheet, f"C{n + 1}")] = f"=SUM(C2:C{n})"
    return book


def ledger(rows, sheet="Data"):
    """A wide multi-sheet book, large enough to be extracted from patches."""
    rng = random.Random(0)
    book = {("Rates", "A1"): "Tax", ("Rates", "B1"): 0.2}
    for r in range(2, rows + 2):
        for col in "ABCD":
            book[(sheet, f"{col}{r}")] = round(rng.uniform(1, 100), 2)
        book[(sheet, f"E{r}")] = f"=A{r}*B{r}"
        book[(sheet, f"F{r}")] = f"=E{r}-C{r}+D{r}"
        book[(sheet, f"G{r}")] = f"=F{r}*Rates!$B$1"
        book[(sheet, f"H{r}")] = f"=H{r - 1}+G{r}" if r > 2 else f"=G{r}"
        book[(sheet, f"I{r}")] = f"=G{r}/SUM($G$2:$G${rows + 1})"
    for col in "ABCDEFG":
        book[(sheet, f"{col}{rows + 2}")] = f"=SUM({col}2:{col}{rows + 1})"
    book[("Summary", "A1")] = f"=Data!G{rows + 2}"
    return book


def check_rows(rows):
    assert rows
    for i, (kind, values, target) in enumerate(rows):
        assert len(values) == len(EXTENDED_NAMES)
        assert all(math.isfinite(v) and -1.0 <= v <= 1.0 for v in values)
        assert target in (0, 1)
        assert (kind in FAULTS) if target else kind == "control"
        if target:
            # Each positive is followed by the same cell in the original book.
            assert rows[i + 1][0] == "control" and rows[i + 1][1] != values
    assert 1 <= sum(t for _, _, t in rows) <= pairs.SITES


def test_pairs_have_controls_and_bounded_values():
    for seed in range(6):
        check_rows(pairs.examples(sales(), seed))


@pytest.mark.parametrize("small", [pairs.SMALL, 0])
def test_deterministic_and_leaves_book_unchanged(monkeypatch, small):
    monkeypatch.setattr(pairs, "SMALL", small)
    book = sales()
    before = copy.deepcopy(book)
    first = pairs.examples(book, 3)
    assert book == before
    assert pairs.examples(dict(reversed(list(book.items()))), 3) == first
    assert len({tuple(pairs.examples(book, s)) for s in range(8)}) > 1


def test_single_formula_still_yields_a_pair():
    book = {("S", "A1"): 2, ("S", "A2"): 3.5, ("S", "A3"): "=A1+A2"}
    for seed in range(4):
        rows = pairs.examples(book, seed)
        check_rows(rows)
        assert rows[0][2] == 1


def test_books_without_usable_formulas_return_nothing():
    assert pairs.examples({}, 1) == []
    assert pairs.examples({("S", "A1"): 1, ("S", "A2"): "label"}, 1) == []
    broken = {
        ("S", "A1"): 1,
        ("S", "B1"): '=INDIRECT("A1")',
        ("S", "B2"): "=[1]Other!A1",
        ("S", "B3"): "=#REF!+A1",
        ("S", "B4"): "=Missing!A1",
        ("S", "B5"): "=B5+A1",
        ("S", "B6"): "=#UNSUPPORTED!",
    }
    assert pairs.examples(broken, 1) == []


def test_controls_include_a_neighbouring_copy_and_a_literal_input():
    kinds = set()
    for seed in range(6):
        rows = pairs.examples(sales(), seed)
        controls = [v for k, v, t in rows if not t]
        kinds |= {
            ("formula" if v[IS_FORMULA] else "number" if v[IS_NUMBER] else "") for v in controls
        }
    assert {"formula", "number"} <= kinds


def test_hardcodes_paste_sums_of_literal_numbers():
    book = {("T", "A1"): "Item"}
    for j, col in enumerate("BCDEFG"):
        book[("T", f"{col}1")] = f"Q{j + 1}"
        for r in range(2, 7):
            book[("T", f"{col}{r}")] = (r * 7 + j * 3) % 11 + 0.25
        book[("T", f"{col}7")] = f"=SUM({col}2:{col}6)"
    equals_sum = EXTENDED_NAMES.index("number_equals_sum")
    pasted = [
        v[equals_sum]
        for seed in range(40)
        for k, v, t in pairs.examples(book, seed)
        if t and k == "hardcode"
    ]
    assert pasted and 1.0 in pasted


def test_corruptions_cover_main_kinds():
    found = set()
    for seed in range(3):
        for book in demo_books(seed).values():
            found |= {k for k, _, t in pairs.examples(book, seed) if t}
    assert {"hardcode", "reference", "range", "operator", "anchor"} <= found


def test_rewrites_shift_references_ranges_and_dropped_anchors():
    index = pairs._Book(sales())
    site = index._site(("S", "C6"), random.Random(0))
    assert site.vertical is True and set(site.hard) <= {
        ("S", "C5"),
        ("S", "C7"),
        ("S", "A6"),
        ("S", "B6"),
    }
    texts = {k: {f() for _, f in v} for k, v in index._options(site).items()}
    assert "=A5*B6*$F$1" in texts["reference"]
    assert "=A6*B6/$F$1" in texts["operator"]
    # Copied from C2 without the row $, the rate reference would have drifted four rows.
    assert texts["anchor"] == {"=A6*B6*$F5"}
    total = index._site(("S", "C13"), random.Random(0))
    ranges = {f() for _, f in index._options(total)["range"]}
    assert {"=SUM(C2:C11)", "=SUM(C3:C12)"} <= ranges
    assert "=SUM(C2:C13)" not in ranges  # would include the total itself


@pytest.mark.parametrize("seed", [1, 2])
def test_patches_match_whole_book_features(monkeypatch, seed):
    # Only features documented as approximate may differ on these books.
    allowed = {"dependents", "template_freq", "mode_freq", "bottom_edge"}
    for book in demo_books(seed).values():
        monkeypatch.setattr(pairs, "SMALL", 10**9)
        whole = pairs.examples(book, seed)
        monkeypatch.setattr(pairs, "SMALL", 0)
        patched = pairs.examples(book, seed)
        assert [(k, t) for k, _, t in whole] == [(k, t) for k, _, t in patched]
        for (_, a, _), (_, b, _) in zip(whole, patched):
            assert {n for n, x, y in zip(EXTENDED_NAMES, a, b) if x != y} <= allowed


def test_large_books_are_extracted_from_bounded_patches(monkeypatch):
    seen = []
    extract = pairs.extract

    def spy(sub, **kwargs):
        seen.append(len(sub))
        return extract(sub, **kwargs)

    monkeypatch.setattr(pairs, "extract", spy)
    for rows in (3000, 8000):
        book = ledger(rows)
        seen.clear()
        found = pairs.examples(book, 5)
        check_rows(found)
        assert sum(t for _, _, t in found) == pairs.SITES
        # Ranges up to EXPAND_LIMIT cells are copied whole; nothing else scales with the book.
        assert seen and max(seen) < EXPAND_LIMIT + 1000 < len(book) / 5
