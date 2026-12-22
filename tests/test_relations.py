import math
import random
import time

import pytest

from miscell import augmented, relations
from miscell.formulas import address, parse


def signal(out, key, name):
    hit = out.get(key)
    return hit[0][relations.NAMES.index(name)] if hit else 0.0


def evidence(out, key):
    return " | ".join(out[key][1]) if key in out else ""


def numbers(book):
    return [k for k, v in book.items() if type(v) in (int, float)]


def ledger(n=12):
    """Income less costs in column D: formulas in two rows, results typed in elsewhere."""
    rng = random.Random(7)
    book = {("L", "A1"): "Item", ("L", "B1"): "Income", ("L", "C1"): "Costs", ("L", "D1"): "Net"}
    for r in range(2, n + 2):
        income, costs = rng.randint(10_000, 90_000), rng.randint(1_000, 9_000)
        book["L", f"A{r}"] = f"Line {r}"
        book["L", f"B{r}"] = income
        book["L", f"C{r}"] = costs
        book["L", f"D{r}"] = f"=B{r}-C{r}" if r in (2, 3) else income - costs
    return book


def test_names_are_a_small_new_schema():
    assert 1 <= len(relations.NAMES) <= 12
    assert len(set(relations.NAMES)) == len(relations.NAMES)
    assert all(name.startswith("relation_") for name in relations.NAMES)
    assert not set(relations.NAMES) & set(augmented.names(augmented.PATTERNS))


def test_zero_and_passed_through_results_of_a_formula_column():
    book = ledger()
    book["L", "B8"], book["L", "C8"], book["L", "D8"] = 4_000, 4_000, 0
    book["L", "B9"], book["L", "C9"], book["L", "D9"] = 52_000, 0, 52_000
    out = relations.signals(book, numbers(book))
    for cell in ("D8", "D9"):
        assert signal(out, ("L", cell), "relation_quiet_member") > 0.5
        assert "D3 and 1 like it in its column" in evidence(out, ("L", cell))
    # A full match is numeric_patterns' evidence; here it only counts towards the vote.
    assert signal(out, ("L", "D6"), "relation_quiet_member") == 0.0
    # The operands are ordinary inputs, not results.
    assert signal(out, ("L", "B8"), "relation_quiet_member") == 0.0


def test_line_vote_covers_every_typed_number_in_a_computed_column():
    book = ledger()
    book["L", "D7"] = 12_345  # an override: the formula would not give this
    out = relations.signals(book, numbers(book))
    vote = signal(out, ("L", "D5"), "relation_line_vote")
    assert vote > 0.8
    assert signal(out, ("L", "D7"), "relation_line_vote") == vote
    assert "9 of 10 fixed numbers in its column" in evidence(out, ("L", "D5"))
    assert signal(out, ("L", "D7"), "relation_quiet_member") == 0.0
    assert signal(out, ("L", "B5"), "relation_line_vote") == 0.0


def test_one_or_two_matches_cast_no_vote():
    book = ledger(4)
    for r in (4, 5):
        book["L", f"D{r}"] += 1
    out = relations.signals(book, numbers(book))
    assert signal(out, ("L", "D4"), "relation_line_vote") == 0.0


def test_stacked_block_with_the_same_labels():
    book = {
        ("B", "A1"): "2003",
        ("B", "A2"): "Revenue",
        ("B", "B2"): 120,
        ("B", "A3"): "Write-offs",
        ("B", "B3"): 35,
        ("B", "A4"): "Net revenue",
        ("B", "B4"): "=B2-B3",
        ("B", "A6"): "2002",
        ("B", "A7"): "Revenue",
        ("B", "B7"): 98,
        ("B", "A8"): "Write-offs",
        ("B", "B8"): 0,
        ("B", "A9"): "Net revenue",
        ("B", "B9"): 98,
    }
    out = relations.signals(book, numbers(book))
    assert signal(out, ("B", "B9"), "relation_quiet_member") == 0.6
    assert "B4, also labelled 'net revenue'" in evidence(out, ("B", "B9"))
    # The same layout with a different label stays quiet.
    book["B", "A9"] = "Other"
    out = relations.signals(book, numbers(book))
    assert signal(out, ("B", "B9"), "relation_quiet_member") == 0.0


def test_counters_and_links_set_no_pattern():
    book = {}
    for r in range(2, 12):
        book["C", f"A{r}"] = f"=1+A{r - 1}" if r > 2 else 1
        book["C", f"B{r}"] = 30 + r  # consecutive ids happen to equal a copied counter
        book["C", f"C{r}"] = f"=B{r}"
        book["C", f"D{r}"] = 30 + r
    out = relations.signals(book, numbers(book))
    assert all(max(values) == 0.0 for values, _ in out.values())


def test_copies_never_follow_formula_chains_or_other_sheets():
    book = ledger()
    book["L", "C8"] = "=C7*2"  # D8's operand is itself a formula
    book["L", "D8"] = 0
    book["M", "B3"] = 5
    book["L", "E2"], book["L", "E3"] = "=M!B3*B2", "=M!B3*B3"
    book["L", "E4"] = 0
    book["L", "F2"], book["L", "F3"] = "=ROUND(B2,0)", "=ROUND(B3,0)"
    book["L", "F4"] = 0
    out = relations.signals(book, numbers(book))
    for cell in ("D8", "E4", "F4"):
        assert signal(out, ("L", cell), "relation_quiet_member") == 0.0


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("=-B1^2", 4.0),  # negation binds tighter than ^
        ("=B1^B2^2", 64.0),  # left to right, as in Excel
        ("=B1+B2*B3", 2 + 3 * 5),
        ("=(B1+B2)*B3", 25.0),
        ("=SUM(B1:B3,B2*2)-50%", 10 + 6 - 0.5),
        ("=B1/(B2-3)", None),
        ("=SUM(B1:B4)", 10.0),  # SUM skips the label in B4
        ("=B4+1", None),  # arithmetic on text fails
        ("=MAX(B1:B3)", None),
        ("=B1+", None),
    ],
)
def test_arithmetic_subset(formula, expected):
    sheet = relations._Sheet({(1, 2): 2, (2, 2): 3, (3, 2): 5, (4, 2): "note"})
    found = relations._evaluate(sheet, parse(formula, 9, 9), 0, 0, (9, 9))
    if expected is None:
        assert found is None
    else:
        assert found[0] == pytest.approx(expected)


def test_random_inputs_stay_quiet():
    rng = random.Random(11)
    book = {("D", address(r, c)): rng.randint(0, 3) for r in range(1, 41) for c in range(1, 9)}
    for r in range(1, 41, 7):
        book["D", address(r, 9)] = f"=A{r}-B{r}"
    out = relations.signals(book, list(book))
    strong = sum(1 for values, _ in out.values() if max(values) >= 0.5)
    assert strong <= len(book) * 0.02


def test_contract_on_odd_keys_and_values():
    book = ledger(6)
    book.update(
        {
            ("L", "F2"): "=B2+1",
            ("L", "G2"): True,
            ("L", "H2"): "note",
            ("L", "I2"): 10**400,
            ("L", "J2"): 1e308,
            ("L", "K2"): "=J2*1e308",
            ("L", "K3"): 1e308,
            ("L", "K4"): "=J4*1e308",
            ("L", "J4"): 1e308,
        }
    )
    keys = [*book, ("L", "Z99"), ("Missing", "A1"), ("L", "ZZZZ0"), ("L", None), None, "A1"]
    out = relations.signals(book, iter(keys))
    assert set(out) <= set(numbers(book)) - {("L", "I2")}
    for values, reasons in out.values():
        assert len(values) == len(relations.NAMES)
        assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in values)
        assert all(isinstance(r, str) and r for r in reasons)
    assert relations.signals({}, [("L", "D5")]) == {}
    assert relations.signals(book, []) == {}


def test_result_does_not_depend_on_requested_keys():
    book = ledger()
    book["L", "B8"], book["L", "C8"], book["L", "D8"] = 4_000, 4_000, 0
    full = relations.signals(book, numbers(book))
    picked = [("L", "D8"), ("L", "D5")]
    assert relations.signals(book, picked) == {k: full[k] for k in picked if k in full}
    assert relations.signals(book, [("l", "D8")]) == {}  # sheet names are exact keys


def test_only_lines_through_requested_cells_are_parsed(monkeypatch):
    book = ledger()
    book["L", "B8"], book["L", "C8"], book["L", "D8"] = 4_000, 4_000, 0
    for r in range(2, 14):
        book["L", f"G{r}"] = f"=B{r}*2"  # a formula column no request passes through
        book["Other", f"A{r}"] = f"=B{r}+1"  # a sheet with no requested cell
    seen = []
    real = relations.parse

    def spy(text, row, col):
        seen.append((row, col, text))
        return real(text, row, col)

    monkeypatch.setattr(relations, "parse", spy)
    out = relations.signals(book, [("L", "D8")])
    assert signal(out, ("L", "D8"), "relation_quiet_member") > 0.5
    assert seen and all(col == 4 or row == 8 for row, col, _ in seen)
    assert not any(text.startswith("=B") and text.endswith("+1") for *_, text in seen)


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
    # Every line also holds repeated formulas and labels that repeat thousands of times.
    for r, c in cells[::7]:
        book["S", address(r, c)] = f"=SUM({address(r, 1)}:{address(r, 3)})" if c > 3 else "Total"
    start = time.perf_counter()
    relations.signals(book, numbers(book))
    assert time.perf_counter() - start < 30


def test_long_computed_column_with_one_repeated_label_stays_bounded():
    book = {}
    for r in range(1, 20_001):
        book["T", f"A{r}"] = "Total"  # the same row label on every row
        book["T", f"B{r}"] = r % 97
        book["T", f"C{r}"] = r % 89
        book["T", f"D{r}"] = f"=B{r}+C{r}" if r % 2 else (r % 97) + (r % 89)
    start = time.perf_counter()
    out = relations.signals(book, numbers(book))
    assert time.perf_counter() - start < 30
    assert signal(out, ("T", "D2"), "relation_line_vote") > 0.8
