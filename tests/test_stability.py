import json
import os

import numpy as np
import pytest

from miscell import benchmark, bulk, engine, pairs, pretrain, scale, stability
from miscell.benchmark_data import Labeled
from miscell.features import FEATURE_NAMES


def _cache(folder):
    (folder / "rows").mkdir()
    manifest = folder / "manifest.jsonl"
    row = dict(id="first", layout="2b", cells=6, formulas=3)
    manifest.write_text(json.dumps(row) + "\n")
    np.savez(
        folder / "rows/first.npz",
        x=np.ones((5, 63)),
        y=np.array([0, 1, 1, 0, 0], np.int8),
        layout="2b",
        kind=np.array(["control", "range", "operator", "control", "control"]),
        available=[3, 2],
    )
    engine.dump(
        folder / "provenance.json",
        dict(
            manifest=str(manifest),
            manifest_sha256=pretrain.digest(manifest),
            locked_split_sha256="split",
            code=scale._code(bulk.load_book, pairs.examples),
            reserved_challenge=True,
            strong_source={"hidden": []},
            bulk_books_used=1,
            target=1,
            books=[dict(row, actual_layout="2b", controls=2, faults=1)],
        ),
    )


def test_pretrain_only_reconstructs_bulk_rows(tmp_path):
    _cache(tmp_path)
    x, y, info = pretrain.training_rows(tmp_path, "split", {"3b"})
    assert y.tolist() == [0, 0, 1] and x.shape == (3, 63)
    assert info["annotated_rows"] == 0 and "strong_source" not in info
    with pytest.raises(ValueError, match="excluded"):
        pretrain.training_rows(tmp_path, "split", {"2b"})
    with pytest.raises(ValueError, match="exclusions"):
        pretrain.training_rows(tmp_path, "different", set())
    (tmp_path / "manifest.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="Manifest"):
        pretrain.training_rows(tmp_path, "split", set())


@pytest.mark.skipif(os.environ.get("MISCELL_TEST_EXCEL") != "1", reason="desktop Excel")
def test_training_count_does_not_overflow_byte_labels(tmp_path):
    y = np.repeat(np.array([0, 1], dtype=np.int8), 256)
    x = np.random.default_rng(31).normal(0, 0.2, (len(y), len(FEATURE_NAMES)))
    _, log = engine.train(x, y, FEATURE_NAMES, tmp_path / "Miscell.xlsx", epochs=1)
    assert log["positives"] == 256


def test_average_precision_includes_missed_labels_and_groups_ties():
    a = np.array([0.9, 0.7, 0.7])
    assert stability.average_precision(np.array([1, 0, 1]), a, 4) == pytest.approx((1 + 2 / 3) / 4)
    assert stability.average_precision(np.array([1, 1, 0]), a, 4) == pytest.approx((1 + 2 / 3) / 4)
    assert stability.average_precision(np.array([]), np.array([]), 2) == 0


def _batch():
    books = []
    for i in range(11):
        keys = [("S", f"C{j}") for j in range(1, 21)]
        y = np.arange(20) % 3 == 1
        x = np.column_stack([y.astype(float), np.arange(20) / 20])
        item = Labeled(
            str(i), {}, {"S"}, {key: "formula" for j, key in enumerate(keys) if y[j]}, set()
        )
        books.append(benchmark.Prepared(item, str(i // 2), keys, set(), x, y.astype(float)))
    return books


def test_all_books_share_their_layout_split_and_the_parent_is_unchanged():
    batch = _batch()
    initial = engine.initial(2, 32, np.random.default_rng(2))
    weights = initial.w.copy()
    replay = np.empty((0, 2)), np.empty(0)
    spec = stability.Recipe("trial", "mix", epochs=1, cap=5, refinement=1)
    for a, b, c in benchmark.folds(batch):
        assert a and b and c
        assert {v.layout for v in a}.isdisjoint(v.layout for v in b + c)
        assert {v.layout for v in b}.isdisjoint(v.layout for v in c)
    r = stability.cross_validate(batch, replay, initial, spec, 4)
    assert r == stability.cross_validate(batch, replay, initial, spec, 4)
    assert sorted(layout for fold in r["folds"] for layout in fold["test_layouts"]) == list(
        "012345"
    )
    assert r["metrics"]["labels"] == 77
    np.testing.assert_array_equal(initial.w, weights)
