import json
import os

import numpy as np
import pytest

from miscell import benchmark, engine, feedback, scale
from miscell.benchmark_data import Labeled
from miscell.features import EXTENDED_NAMES


def fixture(layout):
    keys = [("Sheet", "A1"), ("Sheet", "A2"), ("Sheet", "A3")]
    item = Labeled(layout, {}, {"Sheet"}, {keys[1]: "formula"}, set())
    x = np.zeros((3, len(EXTENDED_NAMES)))
    x[:, 0] = [0, 1, 0]
    return benchmark.Prepared(item, layout, keys, set(), x, np.array([0.0, 1.0, 0.0]))


def model(direction):
    w = np.zeros((32, len(EXTENDED_NAMES) + 1))
    v = np.zeros(33)
    w[0, 1] = 1
    v[1] = direction
    return engine.Network(w, v)


def test_sampling_uses_real_labels_and_caps_each_book():
    train = fixture("train")
    # The inverted classifier gets every training label wrong at 0.5.
    x, y, m = feedback.mine(
        [train], (train.x, train.y), model(-1), 0.5, seed=2, cap=1, replay_per_class=1
    )
    assert m["prioritized_unmatched"] == m["prioritized_misses"] == 1
    assert m["replay_rows"] == 2 and m["annotated_rows"] == 2
    assert np.array_equal(x[:, 0], y)
    assert set(y) == {0, 1}


def test_feedback_rollback_and_patience(tmp_path, monkeypatch):
    train = fixture("train")
    val = fixture("validation")
    initial = model(0)
    log = {"updates": 3, "seconds": 1.0}
    parents = []

    def fit(x, y, features, destination, *, start_from, **kw):
        parents.append(start_from.v[1])
        assert np.array_equal(x[:, 0], y)
        direction = 1 if len(parents) == 1 else -1
        destination.write_bytes(str(direction).encode())
        return model(direction), log

    monkeypatch.setattr(engine, "train", fit)
    (tmp_path / "Miscell.xlsx").write_bytes(b"0")
    args = dict(rounds=10, patience=2, floors=dict(precision=0.8, recall=0.2), seed=17)
    with pytest.raises(ValueError, match="layout"):
        feedback.refine(tmp_path, initial, log, [train], [train], (train.x, train.y), **args)
    net, report = feedback.refine(
        tmp_path, initial, log, [train], [val], (train.x, train.y), **args
    )
    assert parents == [0, 1, 1]
    assert len(report["rounds"]) == 4 and report["chosen_round"] == 2
    assert report["total_updates"] == 12
    assert net.v[1] == 1 and initial.v[1] == 0
    assert (tmp_path / "Miscell.xlsx").read_bytes() == b"1"
    assert json.loads((tmp_path / "feedback.json").read_text()) == report


def test_extra_exercises_are_fresh_and_labeled():
    x, y, summary = scale.synthetic_training(42)
    assert x.shape == (len(y), len(EXTENDED_NAMES)) and np.isfinite(x).all()
    assert y.sum() == 42 and summary["silent"] > 0 and len(summary["by_family"]) == 7
    assert sum(summary["by_kind"].values()) == 42
    assert 84 <= len(x) <= 168


@pytest.mark.skipif(os.environ.get("MISCELL_TEST_EXCEL") != "1", reason="desktop Excel")
def test_excel_warm_start(tmp_path):
    x, y, _ = scale.synthetic_training(20)
    prior = engine.initial(len(EXTENDED_NAMES), 32, np.random.default_rng(2))
    expected = engine.Network(prior.w.copy(), prior.v.copy())
    original = prior.w.copy()
    rng = np.random.default_rng(19)
    batches = engine.make_batches(x, y, 32, rng)
    for i in rng.permutation(len(batches)):
        expected.step(*batches[i], 0.06)
    result, _ = engine.train(
        x, y, EXTENDED_NAMES, tmp_path / "warm.xlsx", seed=19, epochs=1, rate=0.06, start_from=prior
    )
    assert np.array_equal(prior.w, original)
    np.testing.assert_allclose(result.w, expected.w, atol=1e-10)
    np.testing.assert_allclose(result.v, expected.v, atol=1e-10)
