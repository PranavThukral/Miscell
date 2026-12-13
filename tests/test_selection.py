from pathlib import Path

import pytest

from cellf import engine
from tools import select_checkpoint as selection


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
