import json
import os
from hashlib import sha256

import numpy as np
import pytest

from miscell import benchmark, engine, improve
from miscell.augmented import TABLE, names
from miscell.benchmark_data import Labeled
from miscell.features import EXTENDED_NAMES

SCHEMA = ("signal", "context", "noise", "flag")


def prepared(name, layout, x, kinds):
    keys = [("S", f"A{i}") for i in range(1, len(kinds) + 1)]
    errors = {k: kind for k, kind in zip(keys, kinds, strict=True) if kind}
    item = Labeled(name, {}, {"S"}, errors, set())
    y = np.array([bool(kind) for kind in kinds], float)
    return benchmark.Prepared(item, layout, keys, set(), np.asarray(x, float), y)


def split(name, layout, easy, hard, confusers, controls):
    """Easy labels show the signal. Hard labels show only context. One confuser per book."""
    rows, kinds = [], []
    for i in range(easy):
        rows.append([1, 1, 0.1 * (i % 3), 1])
        kinds.append("formula" if i % 2 else "missing")
    for i in range(hard):
        rows.append([0, 1, 0.1 * (i % 3), 1])
        kinds.append("missing" if i % 2 else "formula")
    rows += [[1, 0, 0.2, 0]] * confusers + [[0, 0, 0.1 * (i % 3), 0] for i in range(controls)]
    kinds += [""] * (confusers + controls)
    return prepared(name, layout, rows, kinds)


def network(column=0):
    """Score one input column. The signal ties confusers with easy labels."""
    w = np.zeros((32, len(SCHEMA) + 1))
    v = np.zeros(33)
    w[0, column + 1], v[1], v[0] = 2.0, 2.0, -1.0
    return engine.Network(w, v)


def development():
    train = [split(f"t{i}", f"train-{i}", 12, 8, 1, 60) for i in range(3)]
    val = [split(f"v{i}", f"val-{i}", 10, 4, 1, 50) for i in range(3)]
    replay = (np.array([[1, 1, 0, 1], [0, 0, 0, 0]] * 8, float), np.tile([1.0, 0.0], 8))
    return train, val, replay


def test_rehearsal_repeats_the_engine_schedule_without_mutating_the_start():
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, size=(90, len(SCHEMA)))
    y = (x[:, 0] > 0.4).astype(float)
    start = network()
    before = start.w.copy()
    fit, log = improve.rehearse(start, x, y, seed=11, epochs=3, rate=0.2)
    expected = engine.Network(start.w.copy(), start.v.copy())
    rng = np.random.default_rng(11)
    batches = engine.make_batches(x, y, 32, rng)
    for order in [rng.permutation(len(batches)) for _ in range(3)]:
        for i in order:
            expected.step(*batches[i], 0.2)
    assert np.array_equal(start.w, before)
    assert np.array_equal(fit.w, expected.w) and np.array_equal(fit.v, expected.v)
    assert log["updates"] == 3 * len(batches) and len(log["loss"]) == 3


def test_operating_point_breaks_down_types_and_layouts():
    val = [split("a", "one", 2, 2, 0, 3), split("b", "two", 1, 1, 1, 2)]
    scores = [np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.1, 0.1]), np.array([0.95, 0.2, 0.7, 0.1, 0.1])]
    point = improve.operating(val, scores)
    assert point["threshold"] == 0.8 and (point["tp"], point["fp"]) == (3, 0)
    assert point["formula_hits"] == 1 and point["missing_hits"] == 2
    assert point["by_layout"] == {"one": [2, 4], "two": [1, 2]}
    assert point["layouts_hit"] == 2 and point["layout_recall"] == 0.5
    scores[1][2] = 0.99  # the confuser now outranks every label
    assert improve.operating(val, scores) is None
    looser = improve.operating(val, scores, goal=0.75)
    assert (looser["tp"], looser["fp"], looser["threshold"]) == (6, 1, 0.2)
    assert improve.operating(val, [np.zeros(7) + 0.5, np.zeros(5) + 0.5]) is None


def test_guards_reject_type_losses_lost_layouts_and_single_layout_gains():
    inc = dict(
        tp=11,
        formula_hits=5,
        missing_hits=6,
        layouts_hit=3,
        layout_recall=0.5,
        by_layout={"a": [5, 10], "b": [5, 10], "c": [1, 2]},
    )
    floors = dict(formula=5, missing=6)
    good = dict(inc, tp=15, formula_hits=7, missing_hits=8, layout_recall=0.63)
    good["by_layout"] = {"a": [7, 10], "b": [7, 10], "c": [1, 2]}
    assert improve.objections(good, inc, floors, 2) == []
    assert improve.objections(None, inc, floors, 2) == ["precision"]
    traded = dict(good, formula_hits=4, missing_hits=11)
    assert improve.objections(traded, inc, floors, 2) == ["formula"]
    assert improve.objections(traded, inc, dict(formula=3, missing=6), 2) == []
    one = dict(good, by_layout={"a": [9, 10], "b": [5, 10], "c": [1, 2]})
    assert improve.objections(one, inc, floors, 2) == ["gain"]
    lost = dict(good, tp=16, layouts_hit=2, by_layout={"a": [8, 10], "b": [8, 10], "c": [0, 2]})
    assert improve.objections(lost, inc, floors, 2) == ["layouts"]
    assert improve.objections(dict(good, layout_recall=0.49), inc, floors, 2) == ["layouts"]


def test_strategies_draw_labeled_training_rows_deterministically():
    train, _, replay = development()
    p = improve.pool(train, network(), replay)
    assert 0 < p.cut < 1
    for name in improve.SAMPLERS:
        x, y, stats = improve.assemble(p, dict(sampler=name), 5)
        again = improve.assemble(p, dict(sampler=name), 5)
        assert np.array_equal(x, again[0]) and np.array_equal(y, again[1])
        annotated = x[: stats["annotated"]]
        # Labels come from the annotations: every positive here has context and a flag.
        assert np.array_equal(annotated[:, 3], y[: stats["annotated"]]), name
        assert stats["replay"] == len(y) - stats["annotated"]
        assert set(np.unique(y)) == {0.0, 1.0}
    x, y, kind = improve._rows(p, improve.topneg(p, np.random.default_rng(1)))
    bx, by = improve.balance(x, y, kind, np.random.default_rng(1))
    extra = len(by) - len(y)
    counts = [np.sum(kind == k) for k in improve.TYPES]
    assert extra == max(counts) - min(counts) and np.all(by[len(y) :] == 1)
    noisy, _ = improve.regularize(x, y, np.random.default_rng(2), noise=0.3, drop=0.5)
    assert len(noisy) == 3 * len(x)
    assert np.array_equal(noisy[len(x) : 2 * len(x), [0, 1, 3]], x[:, [0, 1, 3]])
    assert not np.array_equal(noisy[len(x) : 2 * len(x), 2], x[:, 2])


def test_search_trains_only_on_training_rows_and_stops_without_validated_gain():
    train, val, replay = development()
    seen = []
    real = improve.assemble

    def spy(p, spec, seed):
        seen.append(sum(map(len, p.y)))
        return real(p, spec, seed)

    specs = [dict(sampler="topneg", rate=0.3, epochs=6), dict(sampler="hard", rate=0.3, epochs=6)]
    try:
        improve.assemble = spy
        path, history = improve.search(network(), train, val, replay, specs=specs, seeds=2)
    finally:
        improve.assemble = real
    assert set(seen) == {sum(len(b.y) for b in train)}
    assert path and history[-1]["decision"].startswith("stop")
    first = history[0]
    assert first["decision"] == "accept" and len(first["candidates"]) == 2
    assert path[0]["validation"]["tp"] > first["incumbent"]["tp"]
    assert all(len(c["validation"]) == 2 for c in first["candidates"])
    with pytest.raises(ValueError, match="layout"):
        improve.search(network(), train, train, replay, specs=specs)


def test_optimize_reproduces_each_round_in_excel_and_freezes_validation(tmp_path, monkeypatch):
    train, val, replay = development()
    parents = []

    def excel(x, y, features, destination, *, seed, epochs, rate, start_from):
        assert tuple(features) == SCHEMA
        parents.append(start_from)
        net, log = improve.rehearse(start_from, x, y, seed=seed, epochs=epochs, rate=rate)
        net.w[0, 0] += 1e-9
        destination.write_bytes(b"workbook")
        return net, dict(log, seconds=0.1)

    monkeypatch.setattr(engine, "train", excel)
    specs = [dict(sampler="topneg", rate=0.3, epochs=6)]
    result = improve.optimize(
        tmp_path, network(), SCHEMA, train, val, replay, dict(parent="p"), specs=specs, seeds=2
    )
    assert result["improved"]
    net, cut = engine.Network.load(tmp_path / "model.json", SCHEMA)
    frozen = json.loads((tmp_path / "frozen.json").read_text())
    assert frozen["model_sha256"] == sha256((tmp_path / "model.json").read_bytes()).hexdigest()
    assert frozen["threshold"] == cut == result["parity"][-1]["validation"]["threshold"]
    assert frozen["final"]["tp"] > frozen["start"]["tp"]
    assert frozen["held_out_threshold"]["final"]["tp"] <= frozen["final"]["tp"]
    assert parents[0] is not None and len(parents) == len(result["parity"])
    for p in result["parity"]:
        assert p["same_validation_decisions"] and 0 < p["max_abs_difference_from_rehearsal"] < 1e-6
        name = tmp_path / "rounds" / f"round-{p['round']:02}"
        assert name.with_suffix(".xlsx").read_bytes() == b"workbook"
        rows = np.load(name.with_suffix(".npz"))
        assert set(np.unique(rows["y"])) == {0.0, 1.0}
    assert (tmp_path / "Miscell.xlsx").read_bytes() == b"workbook"
    search = json.loads((tmp_path / "search.json").read_text())
    assert search["strategies"] == specs and search["rounds"][0]["decision"] == "accept"

    def drift(x, y, features, destination, *, start_from, **kw):
        net, log = excel(x, y, features, destination, start_from=start_from, **kw)
        net.w[0, 0] += 1e-3
        return net, log

    monkeypatch.setattr(engine, "train", drift)
    out = tmp_path / "drift"
    out.mkdir()
    with pytest.raises(ArithmeticError, match="rehearsal"):
        improve.optimize(out, network(), SCHEMA, train, val, replay, {}, specs=specs, seeds=1)


@pytest.mark.parametrize("changed", ["x", "y"])
def test_replay_rejects_changed_training_data_even_if_weights_are_intact(tmp_path, changed):
    from tools.replay_improvement import replay_round

    train, _, replay = development()
    start = network()
    spec = dict(sampler="topneg", noise=0.05, rate=0.02, epochs=2)
    step = dict(spec=spec, seed=7)
    x, y, _ = improve.assemble(improve.pool(train, start, replay), spec, 7)
    archive = tmp_path / "round.npz"
    np.savez(archive, x=x, y=y)
    _, log = replay_round(train, start, replay, step, archive)
    assert log["updates"] > 0
    rows = dict(x=x, y=y)
    rows[changed].flat[0] += 1
    np.savez(archive, **rows)
    with pytest.raises(ValueError, match="training data"):
        replay_round(train, start, replay, step, archive)


def test_excel_rounds_chain_from_the_previous_excel_checkpoint(tmp_path, monkeypatch):
    train, val, replay = development()
    path, net = [], network()
    for r, rate in ((1, 0.05), (2, 0.1)):
        x, y, _ = improve.assemble(improve.pool(train, net, replay), dict(sampler="topneg"), r)
        spec = dict(sampler="topneg", rate=rate, epochs=2)
        net, _ = improve.rehearse(net, x, y, seed=r, epochs=2, rate=rate)
        validation = improve.operating(val, benchmark.score(val, net))
        path.append(dict(round=r, spec=spec, seed=r, x=x, y=y, net=net, validation=validation))
    calls = []

    def excel(x, y, features, destination, *, seed, epochs, rate, start_from):
        fit, log = improve.rehearse(start_from, x, y, seed=seed, epochs=epochs, rate=rate)
        fit.v[0] += 1e-9
        calls.append((start_from, fit))
        destination.write_bytes(b"workbook")
        return fit, log

    monkeypatch.setattr(engine, "train", excel)
    start = network()
    final, parity = improve.reproduce(start, path, SCHEMA, val, tmp_path / "rounds")
    assert calls[0][0] is start and calls[1][0] is calls[0][1] and final is calls[1][1]
    assert [p["round"] for p in parity] == [1, 2]
    assert all(0 < p["max_abs_difference_from_rehearsal"] < 1e-6 for p in parity)
    saved = json.loads((tmp_path / "rounds" / "round-02.json").read_text())
    assert saved["threshold"] == parity[1]["validation"]["threshold"]


def test_no_validation_gain_leaves_excel_untouched(tmp_path, monkeypatch):
    train, val, replay = development()
    monkeypatch.setattr(engine, "train", lambda *a, **k: pytest.fail("Excel ran"))
    specs = [dict(sampler="hard", rate=0.001, epochs=1)]
    # The flag column equals the label, so validation recall is already complete.
    perfect = network(column=3)
    result = improve.optimize(tmp_path, perfect, SCHEMA, train, val, replay, {}, specs=specs)
    assert result == dict(improved=False)
    assert not (tmp_path / "rounds").exists() and not (tmp_path / "model.json").exists()
    search = json.loads((tmp_path / "search.json").read_text())
    assert search["rounds"][0]["decision"].startswith("stop")


def test_wider_schema_starts_from_the_frozen_parent(tmp_path):
    parent = engine.initial(len(EXTENDED_NAMES), 32, np.random.default_rng(4))
    engine.dump(tmp_path / "model.json", parent.export(EXTENDED_NAMES, 0.7))
    digest = sha256((tmp_path / "model.json").read_bytes()).hexdigest()
    engine.dump(tmp_path / "frozen.json", dict(model_sha256=digest, validation={}))
    wide = names(TABLE)
    old, start, cut, _, parent_sha = improve.start_network(tmp_path, wide)
    assert cut == 0.7 and parent_sha == digest
    assert start.w.shape == (32, len(wide) + 1) and not start.w[:, len(EXTENDED_NAMES) + 1 :].any()
    x = np.random.default_rng(5).uniform(-1, 1, size=(20, len(wide)))
    batch = [prepared("v", "val", x, [""] * 19 + ["formula"])]
    parent_scores = [old.forward(x[:, : len(EXTENDED_NAMES)].copy())[2]]
    expected = improve.scale._brief(benchmark.report(batch, parent_scores, cut))
    improve.check_start(old, start, cut, dict(validation=expected), batch)
    with pytest.raises(ValueError, match="reproduces"):
        improve.check_start(old, start, cut, dict(validation=dict(expected, tp=99)), batch)
    with pytest.raises(ValueError, match="changed input"):
        improve.start_network(tmp_path, wide[1:])
    engine.dump(tmp_path / "frozen.json", dict(model_sha256="0" * 64))
    with pytest.raises(ValueError, match="frozen"):
        improve.start_network(tmp_path, wide)


def test_command_accepts_a_wider_schema_and_rejects_bad_limits(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(improve, "run", lambda *a, **k: calls.append((a, k)))
    improve.main(["--extended", "patterns", "--out", str(tmp_path / "wide"), "--rounds", "2"])
    (source, out, _), options = calls[0]
    assert out == tmp_path / "wide" and source.name == "context-final"
    assert options == dict(extended="patterns", rounds=2, seeds=3, min_gain=2, slack=2)
    for bad in (["--rounds", "0"], ["--slack", "-1"], ["--extended", "other"]):
        with pytest.raises(SystemExit):
            improve.main(bad)


@pytest.mark.skipif(os.environ.get("MISCELL_TEST_EXCEL") != "1", reason="desktop Excel")
def test_excel_matches_rehearsal_on_the_table_schema(tmp_path):
    wide = names(TABLE)
    rng = np.random.default_rng(6)
    x = rng.uniform(-1, 1, size=(80, len(wide)))
    y = (x[:, 0] + x[:, -1] > 0).astype(float)
    start = engine.initial(len(wide), 32, rng)
    expected, _ = improve.rehearse(start, x, y, seed=7, epochs=2, rate=0.05)
    result, _ = engine.train(
        x, y, wide, tmp_path / "Miscell.xlsx", seed=7, epochs=2, rate=0.05, start_from=start
    )
    np.testing.assert_allclose(result.w, expected.w, atol=1e-10)
    np.testing.assert_allclose(result.v, expected.v, atol=1e-10)
