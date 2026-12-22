from hashlib import sha256
from pathlib import Path

import pytest

from miscell import engine
from tools import select_checkpoint as selection
from tools.compare_scale import _lineage


def trial(tp=10, fp=1, other_hits=4):
    return selection.summarize(
        dict(
            threshold=0.9,
            tp=tp,
            fp=fp,
            fn=30 - tp,
            precision=tp / (tp + fp),
            recall=tp / 30,
            f1=2 * tp / (30 + tp + fp),
            labels=30,
            formula_hits=4,
            missing_hits=tp - 4,
            serious_hits=3,
            by_book={
                "small": dict(labels=10, tp=other_hits),
                "big": dict(labels=20, tp=tp - other_hits),
            },
        )
    )


def test_decision_requires_improvement_outside_the_largest_book():
    baseline = trial()
    assert selection.objections(baseline, trial(13, 1, 6)) == []
    assert selection.objections(baseline, trial(13)) == ["other_hits did not improve"]
    for key in ("serious_hits", "formula_hits", "missing_hits"):
        assert selection.objections(baseline, dict(trial(13, 1, 6), **{key: 1})) == [
            key + " decreased"
        ]
    assert "precision below 90%" in selection.objections(baseline, trial(13, 2, 6))
    with pytest.raises(ValueError, match="validation sets"):
        selection.objections(baseline, dict(trial(), labels=100))


def test_no_improvement_skips_test_scoring(tmp_path, monkeypatch):
    groups = {"train": {}, "validation": {}, "test": {}}
    monkeypatch.setattr(selection.scale, "locked_split", lambda _: (groups, set(), "sha"))
    monkeypatch.setattr(selection, "read_labeled", lambda _: {})
    monkeypatch.setattr(selection.pipeline, "groups", lambda *_: groups)
    monkeypatch.setattr(selection, "verify_provenance", lambda *a, **k: {})
    prior = {"validation": trial()}
    engine.dump(tmp_path / "frozen.json", prior)

    def reject(books, split, reference, candidates):
        assert split is groups["validation"]
        return dict(reference=prior, selected=None, candidates=[])

    monkeypatch.setattr(selection, "select", reject)
    monkeypatch.setattr(selection.benchmark, "prepare", lambda *a: pytest.fail("test scoring"))
    dest = tmp_path / "rejected"
    selection.run(tmp_path, [Path("candidate")], tmp_path, dest)
    assert [p.name for p in dest.iterdir()] == ["decision.json"]
    with pytest.raises(FileExistsError):
        selection.run(tmp_path, [], tmp_path, dest)


def test_two_warm_starts_and_their_export_reach_the_same_training_job(tmp_path):
    groups = {"train": {"t": ["a"]}, "validation": {"v": ["b"]}}

    def save(name, value, **fields):
        run = tmp_path / name
        run.mkdir()
        (run / "model.json").write_bytes(value)
        engine.dump(run / "provenance.json", {})
        digest = sha256(value).hexdigest()
        engine.dump(run / "frozen.json", dict(model_sha256=digest, **fields))
        return run, digest

    training, root_hash = save("root", b"initial")
    engine.dump(training / "training.json", {"updates": 15})
    parent, parent_hash = save("parent", b"table", parent_sha256=root_hash)
    last, _ = save("candidate", b"improved", parent_sha256=parent_hash)
    selected, _ = save("winner", b"improved", folder=str(last), reference_sha256=parent_hash)
    for run, source in ((parent, training), (last, parent)):
        engine.dump(
            run / "continuation.json", dict(parent=str(source), training_groups=groups["train"])
        )
    assert _lineage(selected, groups, {}, allow_code_change=False) == ({"updates": 15}, [], [])
    with pytest.raises(ValueError, match="development groups"):
        _lineage(selected, dict(groups, train={}), {}, allow_code_change=False)
    (training / "model.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        _lineage(selected, groups, {}, allow_code_change=False)


def test_selection_rejects_unfrozen_and_stale_validation_data(tmp_path, monkeypatch):
    (tmp_path / "model.json").write_bytes(b"frozen")
    with pytest.raises(FileNotFoundError):
        selection.select({}, {}, tmp_path, [])
    engine.dump(
        tmp_path / "frozen.json",
        dict(model_sha256=sha256(b"frozen").hexdigest(), threshold=0.7, validation={"tp": 20}),
    )
    monkeypatch.setattr(selection, "verify_workbook", lambda _: None)
    monkeypatch.setattr(selection.pipeline, "load_auditor", lambda _: (None, 0.7, True))
    monkeypatch.setattr(selection.benchmark, "prepare", lambda *a, **k: [])
    monkeypatch.setattr(selection.benchmark, "report", lambda *a: {})
    monkeypatch.setattr(selection, "summarize", lambda _: {"tp": 19})
    with pytest.raises(ValueError, match="validation"):
        selection.select({}, {}, tmp_path, [])
