import json
import os

import numpy as np
import pytest
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from miscell import augmented, engine, formula_patterns, improve, numeric_patterns, pipeline
from miscell.xlsx import read_book


def test_extended_schema_preserves_parent_and_matches_excel(tmp_path):
    schema = augmented.names(augmented.PATTERNS)
    assert schema[:89] == augmented.names(augmented.TABLE)
    assert len(schema) > 89
    params = json.loads((engine.ASSETS / "patterns.json").read_text())
    assert params == dict(features=list(schema), hidden=32, batch=32)
    wb = load_workbook(engine.ASSETS / "patterns.xlsx", read_only=True)
    try:
        assert tuple(c.value for c in wb["Batch"][4][3:]) == schema
        last = get_column_letter(len(schema) + 3)
        assert f"Batch!C5:{last}5" in wb["Forward"]["C5"].value
        assert f"Batch!{last}5:{last}36" in wb["Next"].cell(36, len(schema) + 2).value
    finally:
        wb.close()
    checkpoint = tmp_path / "model.json"
    net = engine.initial(len(schema), 32, np.random.default_rng(20))
    engine.dump(checkpoint, net.export(schema, 0.8))
    assert pipeline.load_auditor(checkpoint)[2] == augmented.PATTERNS
    sample = read_book(engine.ASSETS / "Campus.xlsx")
    base = augmented.extract(sample, extended=augmented.TABLE)
    full = augmented.extract(sample, extended=augmented.PATTERNS)
    assert base.keys() == full.keys()
    assert all(r.values[:89] == base[k].values for k, r in full.items())
    assert np.isfinite([r.values for r in full.values()]).all()
    for key in (("Orders", "G11"), ("Orders", "E14")):
        assert augmented.extract(sample, keys=[key], extended=augmented.PATTERNS)[key] == full[key]


def test_total_range_missing_a_row_has_evidence():
    book = {("S", f"{c}{r}"): r for c in "ABC" for r in range(1, 4)}
    book.update({("S", c + "4"): f"=SUM({c}1:{c}3)" for c in "ABC"})
    book["S", "A4"] = "=SUM(A1:A2)"
    key = ("S", "A4")
    result = formula_patterns.signals(book, book)
    values, evidence = result[key]
    assert max(values) > 0 and evidence
    assert result[key] == formula_patterns.signals(book, [key])[key]
    assert result[key] == formula_patterns.signals(dict(reversed(book.items())), [key])[key]


def test_sparse_totals_do_not_expand_million_row_ranges(monkeypatch):
    book = {("S", "A1"): "=SUM(A2:A1048576)", ("S", "A2"): 10}
    monkeypatch.setattr(formula_patterns, "_fit", lambda *_: pytest.fail("expanded sparse range"))
    assert not formula_patterns.signals(book, book)


def test_arithmetic_subset_agrees_with_desktop_excel_examples():
    book = {
        ("S", "A1"): 2,
        ("S", "A2"): 5,
        ("S", "A3"): "=SUBTOTAL(9,A1:A2)",
        ("S", "A4"): "=SUBTOTAL(9,A1:A3)",
        ("S", "A5"): "=TRUNC(1234.56)",
        ("S", "A6"): "=SUM(A1:A3)",
        ("S", "A7"): "=SUBTOTAL(109,A1:A3)",
        ("S", "A8"): "=TRUNC(-12.34,1)",
    }
    ev = numeric_patterns._Index(book).ev
    assert [ev.value(("S", i, 1)) for i in range(3, 9)] == [
        7,
        7,
        1234,
        14,
        numeric_patterns._Fail,
        -12.3,
    ]


def test_repeated_results_bound_search_and_reuse_pass_through_check():
    book = {("S", "A1"): 100, ("S", "B1"): 23}
    for r in range(1, 301):
        book["S", f"C{r}"] = "=$A$1+$B$1"
        book["S", f"D{r}"] = 123
    ix = numeric_patterns._Index(book)
    results = numeric_patterns._Results(ix)
    nearby = ("S", 150, 3)
    matches = results.find(123, ("S", 150, 4))
    assert len(matches) <= 64 and nearby in matches
    assert not results.passes(nearby)
    budget = ix.ev.budget
    assert not results.passes(nearby)
    assert ix.ev.budget == budget
    key = ("S", "D150")
    single = numeric_patterns.signals(book, [key])[key]
    assert single == numeric_patterns.signals(dict(reversed(book.items())), book)[key]
    assert any("C150" in note for note in single[1])


@pytest.mark.skipif(os.environ.get("MISCELL_TEST_EXCEL") != "1", reason="desktop Excel")
def test_pattern_template_updates_new_weights(tmp_path):
    schema = augmented.names(augmented.PATTERNS)
    rng = np.random.default_rng(42)
    x = rng.uniform(-1, 1, size=(64, len(schema)))
    target = (x[:, -1] > 0).astype(float)
    old, _, _ = pipeline.load_auditor(engine.ASSETS / "context-model.json")
    net = improve.continue_training.widen(old, len(schema))
    trained, log = engine.train(
        x, target, schema, tmp_path / "Miscell.xlsx", epochs=2, seed=12, rate=0.01, start_from=net
    )
    assert np.any(trained.w[:, -1] != 0)
    assert max(log["max_abs_difference"].values()) < 1e-8
