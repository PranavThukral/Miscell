import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from miscell import pretrain
from tools import evaluate_operator_pair as pair


def _book(name, sheets, errors, serious=()):
    book = {(s, "A1"): f"secret {name}" for s in sheets}
    return SimpleNamespace(
        name=name, book=book, sheets=set(sheets), errors=errors, serious=set(serious)
    )


@pytest.mark.parametrize("top", [0.8, 0.95])
def test_live_coverage_filters_sheets_and_counts_below_cut(top):
    item = _book(
        "b", ["S"], {("S", "C1"): "formula", ("S", "C3"): "formula", ("S", "C7"): "missing"}
    )
    for sheet in ("S", "Other"):
        for i in range(1, 4):
            item.book[sheet, f"C{i}"] = f"=A{i}+B{i}"
    item.book["S", "C6"] = "=A6+B6"
    net = SimpleNamespace(forward=lambda x: (x, x, np.tile([1 - top, top, 0.0, 0.0], (len(x), 1))))
    flags, counts = pair._operator(item, {("S", "C1")}, net, 0.9, None, item.sheets)
    assert len(flags) == (3 if top >= 0.9 else 0)
    assert counts["scope_formulas"] == 4
    assert counts["scope_runs"] == 1 and counts["scope_cells"] == 3
    assert counts["scope_labeled_formulas"] == counts["scope_labeled_in_run"] == 2
    assert counts["scope_labeled_missed_by_base_in_run"] == 1
    assert counts["scope_labeled_disagree"] == 2
    assert counts["scope_labeled_disagree_below_cut"] == (2 if top < 0.9 else 0)


def test_union_counts_base_operator_and_increment_on_annotated_cells():
    errors = {("S", "A1"): "formula", ("S", "A2"): "formula", ("S", "A3"): "missing"}
    base = {("S", "A1"), ("S", "B1")}
    extra = {("S", "A1"), ("S", "A2"), ("S", "B2")}
    c = pair.pair_counts(errors, base, extra, serious={("S", "A2")})
    m = pair.summarize([("g", c)], precision=True, kinds=pair.ZHANG_KINDS)
    assert (m["base"]["tp"], m["base"]["fp"], m["base"]["fn"]) == (1, 1, 2)
    assert (m["operator"]["tp"], m["operator"]["fp"]) == (2, 1)
    assert (m["union"]["tp"], m["union"]["fp"], m["union"]["fn"]) == (2, 2, 1)
    assert m["union"]["precision"] == 0.5 and m["base"]["precision"] == 0.5
    assert m["union"]["recall"] == pytest.approx(2 / 3)
    assert m["by_kind"]["formula"] == dict(labels=2, base=1, operator=2, union=2)
    assert m["by_kind"]["serious"] == dict(labels=1, base=0, operator=1, union=1)
    assert m["by_kind"]["missing"]["union"] == 0
    inc = m["increment"]
    assert (inc["overlap_flags"], inc["operator_only_flags"], inc["operator_only_hits"]) == (
        1,
        2,
        1,
    )
    assert inc["operator_only_hit_rate"] == 0.5
    assert inc["books_with_added_hits"] == inc["books_with_added_false"] == 1
    r = m["regression"]
    assert r["base_hits_lost"] == 0 and r["added_flags"] == 2 and r["added_unconfirmed_flags"] == 1
    assert r["precision_change"] == 0 and not r["precision_fell"] and not r["f1_fell"]
    assert set(m["bootstrap_95"]) == {"base", "union"}


def test_false_operator_flags_are_reported_as_a_precision_regression():
    errors = {("S", "A1"): "formula"}
    c = pair.pair_counts(errors, {("S", "A1")}, {("S", "C1"), ("S", "C2")})
    m = pair.summarize([("g", c)], precision=True, kinds=pair.ZHANG_KINDS)
    assert m["base"]["precision"] == 1 and m["union"]["precision"] == pytest.approx(1 / 3)
    assert m["regression"]["precision_fell"] and m["regression"]["f1_fell"]
    assert m["regression"]["precision_change"] == pytest.approx(-2 / 3)
    assert m["increment"]["operator_only_hits"] == 0


def test_external_reports_recall_only_and_counts_new_incidents():
    errors = {"a": "formula", "b": "value", "c": "formula"}
    incidents = [["a"], ["b", "c"]]
    first = pair.pair_counts(errors, {"a", "x"}, {"c", "y", "z"}, incidents=incidents)
    second = pair.pair_counts({"d": "formula"}, set(), set(), incidents=[["d"]])
    m = pair.summarize([("g1", first), ("g1", second)], precision=False)
    assert m["groups"] == 1 and m["books"] == 2 and m["labels"] == 4 and m["incidents"] == 3
    for name in pair.VARIANTS:
        assert "precision" not in m[name] and "f1" not in m[name]
    assert m["base"]["incidents_hit"] == 1 and m["union"]["incidents_hit"] == 2
    assert m["union"]["incident_recall"] == pytest.approx(2 / 3)
    assert m["union"]["unlisted_flags"] == 3
    assert m["increment"]["operator_only_incidents"] == 1
    assert m["by_kind"] == dict(
        formula=dict(labels=3, base=1, operator=1, union=2),
        value=dict(labels=1, base=0, operator=0, union=0),
    )
    assert "bootstrap_95" not in m and "precision_change" not in m["regression"]


def test_lost_base_hit_is_an_error_and_empty_labels_are_rejected():
    c = Counter(base_hits_lost=1)
    with pytest.raises(ValueError, match="lost"):
        pair.regression(c, precision=False)
    with pytest.raises(ValueError, match="No labeled"):
        pair.summarize([("g", pair.pair_counts({}, set(), set()))], precision=False)


def test_zhang_job_keeps_frozen_base_scores_and_drops_operator_flags_on_other_sheets():
    item = _book("b", ["Labeled"], {("Labeled", "A2"): "formula"})
    item.book.update({("Other", "A1"): 1})
    b = SimpleNamespace(
        item=item,
        layout="layout",
        keys=[("Labeled", "A1"), ("Labeled", "A2")],
        unsupported={("Labeled", "A9")},
    )
    seen = []

    def review(book, net, cut):
        seen.append((book, net, cut))
        return {("Labeled", "A2"): {}, ("Labeled", "A5"): {}, ("Other", "A1"): {}}

    layout, c = pair._zhang((b, np.array([0.9, 0.2]), 0.5, "net", 0.7, review))
    assert layout == "layout" and seen == [(item.book, "net", 0.7)]
    assert (c["base_hits"], c["base_false"], c["operator_flags"], c["union_hits"]) == (0, 1, 2, 1)
    assert c["operator_flags_on_unscored"] == 1 and c["scored"] == 2 and c["unsupported"] == 1


def test_external_job_flags_whole_book_at_the_frozen_cut(monkeypatch):
    item = SimpleNamespace(
        group="student",
        book={"k": 1},
        errors={"a": "formula", "b": "formula"},
        incidents=[SimpleNamespace(cells=["a"]), SimpleNamespace(cells=["b"])],
    )
    monkeypatch.setattr(pair.contrast, "extract", lambda book, extended: {"rows": extended})
    monkeypatch.setattr(
        pair.pipeline, "predict", lambda rows, net: {"a": 0.6, "b": 0.4, "x": None, "y": 0.5}
    )
    group, c = pair._external((item, "net", 0.5, "mode", "op", 0.9, lambda *a: {"b": {}}))
    assert group == "student" and c["scored"] == 3
    assert (c["base_flags"], c["base_hits"], c["union_hits"], c["union_incidents_hit"]) == (
        2,
        1,
        2,
        2,
    )
    assert c["operator_only_incidents"] == 1


def test_locked_test_layouts_must_be_absent_from_training(monkeypatch):
    monkeypatch.setattr(pair.corpus, "fingerprint", lambda book: book["layout"])
    batch = [SimpleNamespace(item=SimpleNamespace(book={"layout": "t1"}))]
    clean = dict(books=[dict(layout="p", actual_layout="q")])
    pair.check_zhang(batch, clean, {"t1": []})
    for row in (dict(layout="t1", actual_layout="q"), dict(layout="p", actual_layout="t1")):
        with pytest.raises(ValueError, match="locked test"):
            pair.check_zhang(batch, dict(books=[row]), {"t1": []})
    monkeypatch.setattr(pair.corpus, "fingerprint", lambda book: "q")
    with pytest.raises(ValueError, match="locked test"):
        pair.check_zhang(batch, clean, {"other": []})


def test_base_must_reproduce_the_archived_scores():
    record = dict(
        benchmark=dict(threshold=0.5, tp=3, fp=1, fn=2),
        external={"info1": dict(hits=1, labels=9, incidents_hit=1, flags=4)},
    )
    arch = dict(runs=dict(x=dict(model_sha256="h", **record)))
    assert pair.recorded_run(arch, "h") is not None and pair.recorded_run(arch, "z") is None
    zhang = dict(base=dict(tp=3, fp=1, fn=2))
    ext = {"info1": dict(labels=9, base=dict(hits=1, incidents_hit=1, flags=4))}
    assert pair.reproduction(record, 0.5, zhang, ext) is True
    assert pair.reproduction(None, 0.5, zhang, ext) is None
    ext["info1"]["base"]["flags"] = 5
    with pytest.raises(ValueError, match="reproduce"):
        pair.reproduction(record, 0.5, zhang, ext)
    with pytest.raises(ValueError, match="reproduce"):
        pair.reproduction(record, 0.4, zhang, {})


def test_operator_frozen_record_pins_weights_cutoff_and_data(tmp_path):
    model = tmp_path / "model.json"
    model.write_text("{}")
    assert pair.frozen_operator(model, 0.8, "p") is None
    sha = pretrain.digest(model)
    frozen = tmp_path / "frozen.json"
    for record, ok in (
        (dict(model_sha256=sha, threshold=0.8, provenance_sha256="p"), True),
        (dict(model_sha256="other"), False),
        (dict(model_sha256=sha, threshold=0.7), False),
        (dict(provenance_sha256="q"), False),
    ):
        frozen.write_text(json.dumps(record))
        if ok:
            assert pair.frozen_operator(model, 0.8, "p") == pretrain.digest(frozen)
        else:
            with pytest.raises(ValueError):
                pair.frozen_operator(model, 0.8, "p")


def test_missing_operator_checkpoint_gives_the_exact_invocation(tmp_path):
    out = tmp_path / "pair.json"
    with pytest.raises(FileNotFoundError, match="evaluate_operator_pair --out"):
        pair.run(out, operator=tmp_path / "none.json")
    out.write_text("{}")
    with pytest.raises(FileExistsError):
        pair.run(out, operator=tmp_path / "none.json")


def test_cli_defaults(monkeypatch):
    calls = []
    monkeypatch.setattr(pair, "run", lambda out, **kw: calls.append((out, kw)))
    pair.main(["--out", "x.json"])
    out, kw = calls[0]
    assert out.as_posix() == "x.json"
    assert kw["base"].as_posix() == "checkpoints/clean-101/model.json"
    assert kw["operator"].as_posix() == "checkpoints/operator/model.json"


def test_full_run_saves_aggregates_and_hashes_only(tmp_path, monkeypatch):
    files = {}
    for name in ("base.json", "op.json", "leak.json", "prov.json", "opprov.json"):
        files[name] = tmp_path / name
        files[name].write_text(name)
    leak = pretrain.digest(files["leak.json"])
    for name in ("prov.json", "opprov.json"):
        files[name].write_text(
            json.dumps(
                dict(
                    books=[dict(layout="train", actual_layout="train", source="fuse/x")],
                    external_exclusions=dict(leakage_sha256=leak, layouts=["ext"]),
                )
            )
        )
    research, external = tmp_path / "research", tmp_path / "external"
    research.mkdir()
    external.mkdir()
    (external / "leakage.json").write_bytes(files["leak.json"].read_bytes())
    arch = tmp_path / "arch.json"
    arch.write_text(json.dumps(dict(runs={})))

    zhang = _book("Zhang secret", ["Sheet"], {("Sheet", "B2"): "formula"})
    zhang.book[("Sheet", "B2")] = "=secret*2"
    ext = SimpleNamespace(
        group="Student secret",
        book={("Sheet", "C3"): "=secret+1"},
        corrected=None,
        errors={("Sheet", "C3"): "formula"},
        incidents=[SimpleNamespace(cells=[("Sheet", "C3")])],
    )
    prepared = SimpleNamespace(
        item=zhang, layout="L", keys=[("Sheet", "B1"), ("Sheet", "B2")], unsupported=set()
    )

    class Net:
        def forward(self, x):
            return None, None, np.full(len(x), 0.9)

    monkeypatch.setattr(pair.pipeline, "load_auditor", lambda path: (Net(), 0.5, "mode"))
    monkeypatch.setattr(pair.scale, "locked_split", lambda r: ({"test": {"L": []}}, {"L"}, "s"))
    monkeypatch.setattr(pair, "read_labeled", lambda r: {"Zhang secret": zhang})
    monkeypatch.setattr(pair.benchmark, "prepare", lambda books, groups, extended: [prepared])
    monkeypatch.setattr(pair.benchmark, "score", lambda batch, net: [np.array([0.9, 0.1])])
    monkeypatch.setattr(pair.corpus, "fingerprint", lambda book: "ext")
    monkeypatch.setattr(
        "tools.external_labels.read_external", lambda name, folder: {"Student secret": ext}
    )
    monkeypatch.setattr(pair.contrast, "extract", lambda book, extended: book)
    monkeypatch.setattr(pair.pipeline, "predict", lambda rows, net: dict.fromkeys(rows, 0.1))

    def review(book, net, cut):
        assert (net, cut) == ("op-net", 0.8)
        return {k: {"evidence": "secret"} for k in book if k[1] in ("B2", "C3")}

    result = pair.run(
        tmp_path / "pair.json",
        base=files["base.json"],
        operator=files["op.json"],
        research=research,
        external=external,
        provenance=files["prov.json"],
        operator_provenance=files["opprov.json"],
        architecture=arch,
        workers=1,
        load_operator=lambda path: ("op-net", 0.8),
        review=review,
    )
    saved = (tmp_path / "pair.json").read_text()
    assert json.loads(saved) == json.loads(json.dumps(result))
    assert "secret" not in saved and "Sheet" not in saved and "C3" not in saved
    assert result["base"]["model_sha256"] == pretrain.digest(files["base.json"])
    assert result["operator"]["model_sha256"] == pretrain.digest(files["op.json"])
    assert result["base_reproduces_archive"] is None
    assert result["zhang_test"]["base"]["tp"] == 0 and result["zhang_test"]["union"]["tp"] == 1
    for name in pair.EXTERNAL:
        row = result["external"][name]
        assert row["base"]["hits"] == 0 and row["union"]["hits"] == 1
        assert row["increment"]["operator_only_incidents"] == 1

    leaky = json.loads(files["opprov.json"].read_text())
    leaky["books"].append(dict(layout="L", actual_layout="L", source="fuse/y"))
    files["opprov.json"].write_text(json.dumps(leaky))
    with pytest.raises(ValueError, match="locked test"):
        pair.run(
            tmp_path / "again.json",
            base=files["base.json"],
            operator=files["op.json"],
            research=research,
            external=external,
            provenance=files["prov.json"],
            operator_provenance=files["opprov.json"],
            architecture=arch,
            workers=1,
            load_operator=lambda path: ("op-net", 0.8),
            review=review,
        )
