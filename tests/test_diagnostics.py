import json
from types import SimpleNamespace

import numpy as np
import pytest
from openpyxl import load_workbook

import miscell
from miscell import augmented, diagnostics, engine, pipeline
from miscell.continue_training import widen
from miscell.features import EXTENDED_NAMES
from miscell.xlsx import read_book


def test_accuracy_and_interchangeable_vectors():
    # One positive is inseparable from a control, one is uncovered.
    block = SimpleNamespace(
        item=SimpleNamespace(errors={1, 2, 3}),
        x=np.array([[0], [1], [1], [2]]),
        y=np.array([1.0, 1.0, 0.0, 0.0]),
    )
    d = diagnostics.collisions([block])
    assert d["ambiguous_labels"] == 1 and d["minimum_wrong"] == 2
    # Relaxed oracle can buy 1/8 of the mixed bucket (one TP and one FP).
    assert d["optimistic_recall_at_90_precision"] == pytest.approx(1.125 / 3)
    t = diagnostics.at_precision([block], [np.array([0.95, 0.91, 0.91, 0.3])])
    assert t["tp"] == 1 and t["fp"] == 0 and t["recall"] == 1 / 3
    assert diagnostics.at_precision([block], [np.full(4, 0.5)]) is None
    m = diagnostics.quality(
        dict(scored=4, labels=3, covered=2, fp=1, fn=2, precision=0.5, recall=1 / 3)
    )
    assert m["accuracy"] == m["never_flag_accuracy"] == 0.4
    assert m["universe"] == 5 and not m["meets_goal"]


def test_wider_network_preserves_original_function_and_parameters():
    rng = np.random.default_rng(13)
    old = engine.initial(63, 32, rng)
    width = len(augmented.names(augmented.TABLE))
    wide = widen(old, width)
    x = rng.normal(size=(12, width))
    np.testing.assert_allclose(old.forward(x[:, :63])[2], wide.forward(x)[2], atol=1e-12)
    assert wide.w.shape == (32, width + 1)
    assert not np.shares_memory(old.v, wide.v)
    with pytest.raises(ValueError):
        widen(old, 20)


def test_table_workbook_uses_the_saved_feature_order(tmp_path):
    names = augmented.names(augmented.TABLE)
    assert names[: len(EXTENDED_NAMES)] == EXTENDED_NAMES
    assert len(names) == len(set(names)) == 89
    schema = json.loads((engine.ASSETS / "table.json").read_text())
    assert schema == dict(features=list(names), hidden=32, batch=32)
    workbook = load_workbook(engine.ASSETS / "table.xlsx")
    try:
        assert tuple(c.value for c in workbook["Batch"][4][3:]) == names
        assert "Batch!C5:CN5" in workbook["Forward"]["C5"].value
        assert "Batch!CN5:CN36" in workbook["Next"]["CM36"].value
    finally:
        workbook.close()
    network = engine.initial(len(names), 32, np.random.default_rng(1))
    path = tmp_path / "model.json"
    engine.dump(path, network.export(names, 0.8))
    loaded, cut, mode = pipeline.load_auditor(path)
    assert mode == augmented.TABLE and cut == 0.8
    np.testing.assert_array_equal(network.w, loaded.w)
    engine.dump(path, network.export(names[::-1], 0.8))
    with pytest.raises(ValueError, match="schema"):
        pipeline.load_auditor(path)


def test_training_and_auditing_see_the_same_table_context():
    book = read_book(engine.ASSETS / "Campus.xlsx")
    previous = augmented.extract(book, extended=True)
    full = augmented.extract(book, extended=augmented.TABLE)
    assert full.keys() == previous.keys()
    assert all(r.values[:63] == previous[k].values for k, r in full.items())
    for address in ("E14", "G11", "D9"):
        key = ("Orders", address)
        single = augmented.extract(book, keys={key}, extended=augmented.TABLE)
        assert single == {key: full[key]}


def test_whole_table_context_joins_by_cell_and_rejects_bad_signals(monkeypatch):
    key = ("S", "B1")
    b = {("S", "A1"): 2, key: "=A1*3"}
    tables = SimpleNamespace(NAMES=("table_test",), signals=lambda *_: {key: ((0.25,), ("test",))})
    structure = SimpleNamespace(NAMES=("structure_test",), signals=lambda *_: {})
    monkeypatch.setattr(miscell, "tables", tables, raising=False)
    monkeypatch.setattr(miscell, "structure", structure, raising=False)
    base = augmented.extract(b, extended=True)
    wide = augmented.extract(b, extended=augmented.TABLE)
    assert wide[key].values == base[key].values + (0.25, 0.0)
    assert wide[key].reasons[-1] == "test"
    assert wide["S", "A1"].values[-2:] == (0.0, 0.0)
    assert len(wide[key].values) == len(augmented.names(augmented.TABLE))
    tables.signals = lambda *_: {key: ((float("nan"),), ())}
    with pytest.raises(ValueError, match="Invalid table"):
        augmented.extract(b, extended=augmented.TABLE)
