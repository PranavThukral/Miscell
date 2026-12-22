import json
import re

import numpy as np
import pytest

from miscell import engine, pipeline, scale
from miscell.benchmark_data import Labeled
from miscell.corpus import demo_books, fingerprint, mutate
from miscell.features import EXTENDED_NAMES

CALLS = []


def test_reserve_groups_and_packaged_benchmark_split(tmp_path):
    split, layouts, _ = scale.locked_split(tmp_path)
    assert len(layouts) == 69 and sum(len(v) for p in split.values() for v in p.values()) == 70
    records = [
        dict(id=str(i), layout=layout, formulas=1, cells=2)
        for i, layout in enumerate(
            ["000000000000000a", "000000000000000a", "000000000000000b", next(iter(layouts))]
        )
    ]
    chosen, skipped = scale.order(records, layouts, reserve=True)
    assert chosen == [records[2]]
    assert skipped == {"benchmark_layout": 1, "challenge_layout": 2}


def test_feasible_threshold_can_differ_from_unconstrained():
    from types import SimpleNamespace

    b = SimpleNamespace(item=SimpleNamespace(errors={"a", "b"}), y=np.array([1.0, 0.0, 1.0]))
    scores = [np.array([0.9, 0.8, 0.7])]
    assert scale.benchmark.threshold([b], scores) == 0.9
    assert scale.validation_cut([b], scores, dict(precision=0.6, recall=1)) == 0.7
    # Infeasible runs still have a diagnostic score, but cannot be selected.
    floors = dict(precision=0.95, recall=1)
    assert scale.validation_cut([b], scores, floors) == 0.9
    assert not scale._passes(dict(precision=1, recall=0.5), floors)


def fake_load(cache, record):
    """Family f gets f + 1 terms per formula, so families have distinct layouts."""
    family, i = map(int, re.findall(r"\d+", record["path"]))
    CALLS.append(record["id"])
    if family == 9:
        raise ValueError("corrupt workbook")
    book = {("S", f"A{r}"): r + i for r in range(1, 6)}
    book.update({("S", f"B{r}"): f"=A{r}" + f"+A{r}" * family for r in range(1, 6)})
    return book


def fake_examples(book, seed):
    rng = np.random.default_rng(seed)
    rows = [("control", tuple(rng.uniform(-1, 1, scale.WIDTH)), 0) for _ in range(20)]
    rows.append(("control", (0.0,) * 5, 0))  # wrong width: dropped
    if book["S", "B1"].count("+") != 8:
        rows += [("operator", tuple(rng.uniform(0, 1, scale.WIDTH)), 1) for _ in range(2)]
    return rows


def manifest(cache, families=11, per=3):
    """Usable: families 0-7. 8 has no faults, 9 fails to load, 10 is a benchmark layout."""
    cache.mkdir()
    lines = []
    for f in range(families):
        for i in range(per):
            r = dict(
                id=f"b{f:02d}x{i}", source="test", path=f"f{f}/b{i}.xlsx", formulas=5, cells=10
            )
            r["layout"] = "broken" if f == 9 else fingerprint(fake_load(cache, r))
            lines.append(json.dumps(r))
    lines.append(lines[0])
    (cache / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {fingerprint(fake_load(cache, dict(id="x", path="f10/b0")))}


def stage(tmp_path, out="run", **kw):
    if not (tmp_path / "cache").exists():
        (tmp_path / "exclude").write_text(manifest(tmp_path / "cache").pop())
    args = dict(target=8, exclude={(tmp_path / "exclude").read_text()})
    args.update(loader=fake_load, maker=fake_examples)
    return scale.prepare(tmp_path / "cache", tmp_path / out, **dict(args, **kw))


def test_prepare_prefers_new_layouts_resumes_and_reports_shortfall(tmp_path):
    plan = stage(tmp_path)
    assert plan["usable"] == 8 and plan["duplicates"] == 1
    assert plan["skipped"] == {"benchmark_layout": 3}
    assert len({r["layout"] for r in plan["selected"]}) == 8
    CALLS.clear()
    assert stage(tmp_path)["selected"] == plan["selected"] and not CALLS
    rows = scale.load_rows(tmp_path / "run" / "rows", plan["selected"][0])
    assert rows.x.shape == (18, len(EXTENDED_NAMES)) and rows.available == [20, 2]
    with pytest.raises(scale.Shortfall, match="rerun"):
        stage(tmp_path, target=30)
    full = json.loads((tmp_path / "run" / "plan.json").read_text())
    assert full["usable"] == 24 and full["unusable"] == {"error": 3, "no_fault": 3}
    assert stage(tmp_path, target=24)["selected"][:8] == plan["selected"]
    with pytest.raises(ValueError, match="different extraction code"):
        stage(tmp_path, maker=scale.rehearse)


def test_parallel_matches_serial(tmp_path):
    serial = stage(tmp_path, target=12)
    parallel = stage(tmp_path, "par", target=12, workers=2)
    assert parallel["selected"] == serial["selected"]
    for r in serial["selected"]:
        a, b = (scale.load_rows(tmp_path / d / "rows", r) for d in ("run", "par"))
        assert np.array_equal(a.x, b.x) and np.array_equal(a.kind, b.kind)


def test_waterfill_and_mixture_keep_every_book_and_the_budget(tmp_path):
    assert scale.waterfill([5, 1, 3, 0], 6, cap=4).tolist() == [3, 1, 2, 0]
    assert scale.waterfill([5, 1], 99, cap=4).tolist() == [4, 1]
    plan = stage(tmp_path, target=20)
    bulk = [scale.load_rows(tmp_path / "run" / "rows", r) for r in plan["selected"]]
    rng = np.random.default_rng(0)
    strong = rng.uniform(-1, 1, (60, scale.WIDTH)), np.r_[np.zeros(50), np.ones(10)]
    x, y, info, take = scale.mixture(strong, bulk, 0.5, 3, updates=60)
    assert info["books_used"] == info["books_with_both"] == 20
    assert info["class_budget"] == 320 and max(np.sum(y == 0), np.sum(y == 1)) <= 320
    assert info["planned_updates"] <= 60 and take.max() <= scale.PER_BOOK
    assert x.shape == (len(y), scale.WIDTH)
    assert abs(info["strong_share"][1] - 0.5) < 0.1


def labeled():
    books = {}
    for name, book in demo_books(17).items():
        m = mutate(book, seed=3)[0]
        label = "missing" if m.kind == "missing" else "formula"
        books[name] = Labeled(name, m.book, {m.key[0]}, {m.key: label}, set())
    return books


def test_end_to_end_freezes_threshold_and_preserves_results(tmp_path, monkeypatch, capsys):
    books = labeled()
    research = tmp_path / "research"
    research.mkdir()
    locked = pipeline.groups({n: b.book for n, b in books.items()}, 17)
    engine.dump(research / "locked-split.json", locked)
    baseline = tmp_path / "baseline.json"
    prior = engine.initial(len(EXTENDED_NAMES), 32, np.random.default_rng(1))
    engine.dump(baseline, prior.export(EXTENDED_NAMES, 0.5))
    manifest(tmp_path / "cache")

    def fake_train(x, y, features, destination, *, seed, epochs, rate):
        net, losses = scale.rehearse(x, y, epochs, seed, rate)
        destination.write_bytes(b"excel")
        return net, dict(engine="test", examples=len(y), loss=losses, seconds=0.0)

    monkeypatch.setattr(scale.benchmark_data, "read_labeled", lambda research: books)
    monkeypatch.setattr(scale.engine, "train", fake_train)
    args = dict(
        research=research,
        baseline=baseline,
        target=8,
        updates=1200,
        loader=fake_load,
        maker=fake_examples,
    )
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="floors"):
        scale.run(tmp_path / "cache", out, min_precision=1.1, **args)
    assert (out / "partial" / "rehearsal.json").exists()
    report = scale.run(tmp_path / "cache", out, min_precision=0, min_recall=0, **args)
    assert not (out / "partial").exists()
    model = json.loads((out / "model.json").read_text())
    frozen = json.loads((out / "frozen.json").read_text())
    assert model["threshold"] == frozen["threshold"] == report["test"]["threshold"]
    assert report["data"]["bulk_books_used"] == 8 and report["data"]["distinct_layouts"] == 8
    assert max(report["training"]["replay"].values()) == 0
    provenance = json.loads((out / "provenance.json").read_text())
    assert len(provenance["books"]) == 8
    assert not {b["actual_layout"] for b in provenance["books"]} & {
        k for p in locked.values() for k in p
    }
    assert provenance["strong_source"]["books"] == locked["train"]
    for name in ("Campus.json", "test-failures.json", "training.json", "Miscell.xlsx"):
        assert (out / name).exists()
    assert json.loads(baseline.read_text())["threshold"] == 0.5
    with pytest.raises(FileExistsError):
        scale.run(tmp_path / "cache", out, **args)
    scale.main(
        ["--cache", str(tmp_path / "cache"), "--out", str(out), "--status"]
        + ["--research", str(research)]
    )
    printed = capsys.readouterr().out
    assert "8/8 selected" in printed and "test " in printed
