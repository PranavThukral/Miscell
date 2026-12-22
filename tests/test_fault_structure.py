from types import SimpleNamespace

from miscell import block_faults, corpus
from tools import masked_operator, repair_coverage


def sheet():
    return {
        ("Data", f"{c}{i}"): x
        for i in range(1, 8)
        for c, x in (("A", i + 2), ("B", i), ("C", f"=A{i}-B{i}"))
    }


def test_consistent_errors_have_no_visible_template_to_copy():
    good = sheet()
    keys = [("Data", f"C{i}") for i in range(1, 8)]
    book = dict(good)
    for key in keys:
        book[key] = good[key].replace("-", "+")
    item = SimpleNamespace(
        book=book,
        errors=dict.fromkeys(keys, "formula"),
        fixes={k: good[k] for k in keys},
        corrected=None,
    )
    counts = repair_coverage.diagnose(item)
    assert counts["agrees"] == counts["changed_to_supported_formula"] == 7
    assert counts["donor_in_book"] == counts["local_prediction_matches"] == 0
    book["Other", "E3"] = "=C3-D3"
    counts = repair_coverage.diagnose(item)
    assert counts["donor_in_book"] == counts["unmarked_donor"] == 7
    assert not counts["donor_on_sheet"]


def test_single_fault_has_a_local_candidate_and_aligned_correction():
    good = sheet()
    k = "Data", "C4"
    item = SimpleNamespace(
        book={**good, k: "=A4+B4"},
        errors={k: "formula"},
        corrected={("Data", "F5"): "=D5-E5"},
        incidents=[SimpleNamespace(cells=[k], fixed=[("Data", "F5")])],
    )
    counts = repair_coverage.diagnose(item)
    assert counts["differs"] == counts["local_prediction_matches"] == 1
    assert counts["donor_on_sheet"] == 1


def test_block_generator_respects_exceptions_and_does_not_touch_source():
    good = sheet()
    k = "Data", "C4"
    single = {**good, k: "=A4+B4"}
    case = SimpleNamespace(
        clean=good, book=single, target=k, checks={("Data", "C7")}, exceptions={("Data", "C2")}
    )
    block = block_faults.expand(case)
    assert block.keys == tuple(("Data", f"C{i}") for i in range(3, 7))
    assert block.book[k] == single[k]
    assert {i for i in block.book if good[i] != block.book[i]} == set(block.keys)
    assert good == sheet() and single["Data", "C3"] == "=A3-B3"
    case.book = dict(single)
    case.book[k] = 12
    assert block_faults.expand(case) is None


def test_block_exercises_are_reproducible_computable_and_not_repeated():
    a = list(block_faults.generate(attempts=24))
    b = list(block_faults.generate(attempts=24))
    assert a and [v.book for v in a] == [v.book for v in b]
    assert len({frozenset(v.book.items()) for v in a}) == len(a)
    for v in a:
        assert len(v.keys) >= 3
        assert len({block_faults._shape(v.book, k) for k in v.keys}) == 1
        assert all(corpus.evaluate(v.book, k) is not None for k in v.keys)


def test_operator_heading_is_independent_of_fill_length_and_formula_contents():
    book = sheet()
    book["Data", "C1"] = "Net Change 2026"
    book["Data", "C8"] = "=SUM(C2:C7)"
    obs, n, missing = masked_operator.observations(book)
    assert obs == [(("change", "net"), "-")] and n == 6 and not missing
    book["Data", "C5"] = "=A5+B5"
    obs, _, _ = masked_operator.observations(book)
    assert len(obs) == 2 and not masked_operator.votes(obs)


def test_masked_operator_excludes_entire_held_layout_and_abstains_on_conflicts():
    m = [(("difference",), "-")]
    p = [(("total",), "+")]
    assert masked_operator.trial([m] * 3)["counts"]["answered"] == 0
    out = masked_operator.trial([m] * 4 + [p] * 4 + [[(("total", "difference"), "*")]])
    assert out["counts"]["answered"] == out["counts"]["correct"] == 8
    assert out["counts"]["prior_correct"] == 0
    assert not out["by_op"]["*"]["answered"]
