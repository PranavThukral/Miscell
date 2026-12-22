"""Offline checks on the peer-study protocol and packaged Excel run."""

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from miscell import cohort, engine, pretrain
from tools import cohort_training
from tools import study_cohort as study


def test_unlisted_is_separate_from_author_and_block_recall():
    c = Counter()
    c.update(
        study.counts(
            range(100), [SimpleNamespace(cells=[0, 1]), SimpleNamespace(cells=[99])], {0, 1, 300}
        )
    )
    c.update(study.counts([2], [SimpleNamespace(cells=[2])], {2}))
    s = study.summary(c)
    assert s["cell_recall"] == 3 / 101
    assert s["author_recall"] == 0.51
    assert s["blocks_hit"] == 2 and s["blocks"] == 3
    assert s["confirmed_fraction"] == 0.75 and s["unlisted"] == 1
    assert study.summary(Counter())["confirmed_fraction"] is None


def test_resampling_preserves_clusters_and_unflagged_draws():
    args = [(100, 100, 125, 1), (1, 0, 0, 0)]
    d = study.author_intervals(args, draws=500)
    assert d == study.author_intervals(args, draws=500)
    assert d["confirmed_fraction"] == [0.8, 0.8]
    assert d["cell_recall"] == [0, 1] and d["author_recall_gain"] == [0, 1]
    assert 0 < d["draws_with_flags"] < d["draws"]
    assert study.author_intervals([(1, 0, 0, 0)])["confirmed_fraction"] is None


def test_two_models_are_pinned_separately_before_reading_any_data(tmp_path, monkeypatch):
    base = tmp_path / "model.json"
    base.write_bytes(b"baseline\r\n")
    monkeypatch.setattr(study, "BASE", base)
    package = tmp_path / "candidate"
    package.mkdir()
    for name in ("model.json", "training.json", "Miscell.xlsx"):
        (package / name).write_bytes(name.encode())
    sig = study.hashes(package)
    assert sig["clean-101/model.json"] != sig["cohort/model.json"]
    (package / "frozen.json").write_text(json.dumps({"sha256": sig}))
    base.write_bytes(b"baseline\n")
    assert study.hashes(package) == sig
    base.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed after selection"):
        study.run(package, tmp_path / "result.json", confirm=True)
    base.write_bytes(b"baseline\n")
    (package / "model.json").write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed after selection"):
        study.run(package, tmp_path / "result.json", confirm=True)


def test_packaged_weights_are_exactly_the_excel_weights():
    folder = study.PACKAGE
    net, cut = engine.Network.load(folder / "model.json", cohort.FEATURES)
    log = json.loads((folder / "training.json").read_bytes())
    assert log["workbook_sha256"] == pretrain.digest(folder / "Miscell.xlsx")
    assert net.w.shape == (12, 21) and net.v.shape == (13,) and cut == 0.5
    saved = engine.saved_weights(folder / "Miscell.xlsx", net)
    np.testing.assert_array_equal(net.w, saved.w)
    np.testing.assert_array_equal(net.v, saved.v)
    assert log["training"]["parameters"] == net.w.size + net.v.size == 265


def test_reports_use_the_same_frozen_models_and_preserve_full_denominators():
    folder = study.PACKAGE
    frozen = json.loads((folder / "frozen.json").read_bytes())
    stamp = study.hashes(folder)
    for key in (
        "clean-101/model.json",
        "cohort/model.json",
        "cohort/Miscell.xlsx",
        "cohort/training.json",
    ):
        assert stamp[key] == frozen["sha256"][key]
    for stage, labels in (("development", 791), ("confirmation", 4201)):
        result = json.loads((folder / (stage + ".json")).read_bytes())
        assert result["term"] == frozen[stage]
        assert result["sha256"] == frozen["sha256"]
        assert result["threshold"] == frozen["threshold"]
        r = result["results"]
        for method in ("base", "peer", "gate_without_network", "ungated_network", "union"):
            counts = r[method]
            assert counts["books"] == 40 and counts["labels"] == labels
            assert counts["flags"] == counts["hits"] + counts["unlisted"]
            assert counts["cell_recall"] == counts["hits"] / labels
        assert r["passes_criteria"] == (
            r["peer"]["cell_recall"] >= 0.50
            and r["author_recall_gain"] >= 0.10
            and r["peer"]["confirmed_fraction"] >= 0.50
        )


def test_holdout_matches_offsets_and_irrelevant_columns():
    for seed in range(94000, 94020):
        _, clean, changed, mark, _ = cohort_training.example(seed, holdout=True)
        assert clean.index == changed.index
        altered = {k for k in clean.book if clean.book[k] != changed.book[k]}
        assert altered == set(changed.columns[mark].keys)


def test_extra_columns_do_not_make_clean_siblings_look_corrupt():
    net, cut = engine.Network.load(study.PACKAGE / "model.json", cohort.FEATURES)
    for seed in (94016, 94023, 94047, 94080):
        peers, clean, _, _, _ = cohort_training.example(seed, holdout=True)
        results = cohort.assess(clean, peers, net, cut)
        assert results and all(why is None for _, _, why in results.values())
