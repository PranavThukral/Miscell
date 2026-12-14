import json
from types import SimpleNamespace

import pytest

from cellf import pretrain
from tools.evaluate_external import check_external, measure, summarize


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
