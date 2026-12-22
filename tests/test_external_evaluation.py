import json
from types import SimpleNamespace

import pytest

from miscell import pretrain
from tools.evaluate_external import _score, check_external, measure, siblings_for, summarize


def test_all_targets_count_and_unannotated_cells_are_not_labeled_false():
    item = SimpleNamespace(
        group="g",
        errors={"a": "formula", "b": "blank", "c": "formula"},
        incidents=[
            SimpleNamespace(cells=["a", "c"], fixed=["d", "e"]),
            SimpleNamespace(cells=["b"], fixed=[]),
        ],
    )
    scores = {"a": 0.9, "b": None, "c": 0.5, **{str(i): 0.5 for i in range(5)}}
    row = measure(item, scores, 0.8, {"d": 0.02, "e": None})
    m = summarize([row, row])
    assert m["groups"] == 1 and m["labels"] == 6 and m["covered"] == 4
    assert m["hits"] == m["top5"] == 2
    assert m["recall"] == pytest.approx(1 / 3)
    assert m["incident_recall"] == 0.5 and "precision" not in m
    assert m["aligned"] == 4 and m["paired_scored"] == m["paired_fault_only"] == 2


def test_exclusion_checks_both_versions_and_the_entire_source(tmp_path, monkeypatch):
    audit = tmp_path / "audit.json"
    report = dict(
        inputs=dict(manifest_sha256="abc"), info1=dict(rows=[dict(role="faulty", layout="m")])
    )
    report["enron-errors"] = dict(
        rows=[dict(role="faulty", layout="a"), dict(role="corrected", layout="b")]
    )
    audit.write_text(json.dumps(report))
    rows = [
        dict(source=s, layout=k, actual_layout=k)
        for s, k in [("enron/z", "z"), ("fuse/a", "a"), ("sheetpedia/fuse/b", "b"), ("fuse/x", "x")]
    ]
    inputs = dict(books=rows, manifest_sha256="abc")
    filtered = pretrain.external_exclusions(inputs, audit, set())
    assert filtered["books"] == rows[-1:]
    with pytest.raises(ValueError, match="share"):
        pretrain.external_exclusions(inputs, audit, {"b"})
    monkeypatch.setattr("tools.evaluate_external.corpus.fingerprint", lambda name: name)
    items = [SimpleNamespace(book="a", corrected="b")]
    check_external(items, filtered, set())
    with pytest.raises(ValueError, match="External layout"):
        check_external(items, filtered, {"b"})
    with pytest.raises(ValueError, match="Enron"):
        check_external(items, inputs, set())


def test_inferred_fixes_use_complete_other_workbooks_from_same_student(monkeypatch):
    item = SimpleNamespace(
        group="a",
        book={"C": 12, "D": 10},
        errors={"C": "missing"},
        fixes={"C": "=D+1"},
        attrs={"versions": ["before", "after"]},
        incidents=[],
        corrected=None,
    )
    after = SimpleNamespace(group="a", book={"C": "=D+1", "D": 11}, errors={})
    pair = siblings_for(item, {"before": item, "after": after})
    assert pair == [(after.book, ["C"])]
    monkeypatch.setattr(
        "tools.evaluate_external.contrast.extract",
        lambda b, extended: {"C": SimpleNamespace(values=(b["D"],))},
    )
    monkeypatch.setattr(
        "tools.evaluate_external.pipeline.predict",
        lambda x, n: {"C": 0.9 if x["C"].values == (10,) else 0.25},
    )
    result, direct = _score((item, None, 0.75, None, item, pair))
    assert result[1]["paired_fault_only"] == result[1]["paired_score_fell"] == 1
    assert direct[1]["hits"] == 1 and result[1]["paired_identical_inputs"] == 0
    after.group = "other student"
    with pytest.raises(ValueError, match="Different student"):
        siblings_for(item, {"after": after, "before": item})
