import json
import re

import numpy as np
import pytest

from miscell import challenge, engine
from miscell.corpus import fingerprint
from miscell.features import EXTENDED_NAMES, FEATURE_NAMES

USABLE = range(6)
UNRESERVED, TRAINED, TRAINED_ACTUAL, BENCHMARK, FLAKY, LARGE, TRAINED_ID, NO_SITE, TWIN = range(
    6, 15
)


def fake_load(cache, record):
    """Family f gets f extra terms per formula, so families have distinct actual layouts."""
    f, i = map(int, re.findall(r"\d+", record["path"]))
    if f == FLAKY and i < 2:
        raise ValueError("corrupt workbook")
    if f == NO_SITE:
        book = {("S", f"A{r}"): r + i for r in range(1, 6)}
        book["S", "B1"] = "=Nope!A1"
        return book
    k = 0 if f == TWIN else f
    book = {("S", "A1"): "Qty", ("S", "B1"): "Price", ("S", "C1"): "Amount"}
    for r in range(2, 10):
        book["S", f"A{r}"] = r + i
        book["S", f"B{r}"] = 1.5 * r
        book["S", f"C{r}"] = f"=A{r}*B{r}" + f"+A{r}" * k
    book["S", "C10"] = "=SUM(C2:C9)"
    return book


def layout(f):
    return f"{10 * f + (f == UNRESERVED):016x}"


def model(path, seed, names=EXTENDED_NAMES):
    net = engine.initial(len(names), 8, np.random.default_rng(seed))
    engine.dump(path, net.export(names, 0.5))


def fixture(tmp_path, families=15, per=3):
    cache, run, research = tmp_path / "cache", tmp_path / "run", tmp_path / "research"
    for d in (cache, run, research):
        d.mkdir()
    rows = []
    for f in range(families):
        for i in range(per):
            r = dict(id=f"b{f:02d}x{i}", source="test", path=f"f{f}/b{i}.xlsx", layout=layout(f))
            r.update(formulas=9, cells=5000 if f == LARGE else 28)
            rows.append(r)
    rows.sort(key=lambda r: (r["layout"], r["id"]))
    (cache / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    actual = fingerprint(fake_load(cache, dict(path=f"f{TRAINED_ACTUAL}/b0")))
    books = [
        dict(id="t0", layout=layout(TRAINED), actual_layout="ab"),
        dict(id="t1", layout="cd", actual_layout=actual),
        dict(id=f"b{TRAINED_ID:02d}x0", layout="ef", actual_layout="ef"),
    ]
    (run / "provenance.json").write_text(json.dumps(dict(books=books)))
    model(run / "model.json", 1)
    model(tmp_path / "baseline.json", 2, FEATURE_NAMES)
    split = dict(train={layout(BENCHMARK): ["x"]}, validation={}, test={})
    (research / "locked-split.json").write_text(json.dumps(split))
    return cache, run


def challenge_run(tmp_path, out="challenge.json", **kw):
    cache, run = (tmp_path / "cache", tmp_path / "run")
    if not cache.exists():
        fixture(tmp_path)
    args = dict(
        count=50,
        baseline=tmp_path / "baseline.json",
        research=tmp_path / "research",
        out=tmp_path / out,
        loader=fake_load,
    )
    return challenge.run(cache, run, **dict(args, **kw))


def family(case):
    return int(case["id"][1:3])


def test_only_unseen_reserved_layouts_one_book_each(tmp_path):
    r = challenge_run(tmp_path)
    s = r["selection"]
    assert s["reserved_layouts"] == 14
    assert s["layouts_rejected"] == dict(training_layout=1, benchmark_layout=1, no_small_workbook=1)
    assert s["records_skipped"] == dict(
        unreserved_layout=3, rejected_layout=6, training_id=1, size=3
    )
    assert s["eligible_layouts"] == 11 and s["layouts_examined"] == 11
    skips = s["workbook_skips"]
    assert skips["training_actual_layout"] == 3 and skips["no_site"] == 3
    assert skips["layout_unusable"] == 2 and skips["duplicate_actual_layout"] == 1
    assert skips.get("error: ValueError", 0) <= 2
    cases = r["cases"]
    got = {family(c) for c in cases}
    assert got - {0, TWIN} == {*USABLE, FLAKY, TRAINED_ID} - {0} and len(got & {0, TWIN}) == 1
    assert len(cases) == s["cases"] == s["distinct_actual_layouts"] == 8 and s["shortfall"]
    assert len({c["id"] for c in cases}) == len({c["layout"] for c in cases}) == 8
    assert all(challenge.reserved(c["layout"]) for c in cases)
    assert next(c for c in cases if family(c) == FLAKY)["id"].endswith("x2")
    assert next(c for c in cases if family(c) == TRAINED_ID)["id"] != f"b{TRAINED_ID:02d}x0"
    assert r["inputs"]["training_books_in_reserved_layouts"] == 1
    assert r["models"]["run"]["extended"] and not r["models"]["baseline"]["extended"]


def test_output_counts_every_case_and_holds_no_cell_content(tmp_path):
    r = challenge_run(tmp_path)
    text = (tmp_path / "challenge.json").read_text()
    assert json.loads(text)["selection"] == r["selection"]
    for leak in ("Qty", "Nope", "SUM(", "A2*", '"S"'):
        assert leak not in text

    def strings(v):
        if isinstance(v, dict):
            for x in v.values():
                yield from strings(x)
        elif isinstance(v, list):
            for x in v:
                yield from strings(x)
        elif isinstance(v, str):
            yield v

    assert not any(s.startswith("=") for s in strings(r["cases"]))
    for name in ("run", "baseline"):
        m = r["results"][name]
        assert m["cases"] == len(r["cases"])
        assert m["detected"] == sum(c["models"][name]["detected"] for c in r["cases"])
        assert m["top1"] <= m["top5"] <= m["target_scored"] <= m["cases"]
        assert sum(k[name]["cases"] for k in r["by_kind"].values()) == m["cases"]
    assert sum(v for k, v in r["paired"].items() if not k.endswith(("higher", "rank"))) == 8
    assert sum(k["cases"] for k in r["by_kind"].values()) == len(r["cases"])


def test_fault_is_fixed_before_scoring_and_independent_of_workers(tmp_path):
    first = challenge_run(tmp_path)
    model(tmp_path / "run" / "model.json", 99)
    other = challenge_run(tmp_path, "other.json", workers=2)

    def faults(r):
        return [(c["id"], c["address"], c["kind"], c["becomes"]) for c in r["cases"]]

    assert faults(first) == faults(other)
    assert first["cases"][0]["models"]["run"] != other["cases"][0]["models"]["run"]
    model(tmp_path / "run" / "model.json", 1)
    again = challenge_run(tmp_path, "again.json", workers=2)
    for key in ("selection", "results", "paired", "by_kind", "cases"):
        assert again[key] == first[key]
    short = challenge_run(tmp_path, "short.json", count=3)
    assert short["cases"] == first["cases"][:3] and not short["selection"]["shortfall"]
    assert short["selection"]["layouts_examined"] <= first["selection"]["layouts_examined"]


def test_inject_changes_one_formula():
    book = fake_load(None, dict(path="f3/b0"))
    key, kind, value = challenge.inject(book, 7)
    assert book[key].startswith("=") and value != book[key]
    assert challenge.inject(book, 7) == (key, kind, value)
    assert challenge.inject(fake_load(None, dict(path=f"f{NO_SITE}/b0")), 7) is None
    assert challenge.inject({("S", "A1"): 1}, 7) is None


def test_fresh_challenge_excludes_manifest_and_actual_layouts(tmp_path):
    original = challenge_run(tmp_path, count=3)
    prior = tmp_path / "challenge.json"
    fresh = challenge_run(tmp_path, "fresh.json", exclude=prior)
    assert fresh["selection"]["cases"] == 5
    for field in ("layout", "actual_layout", "id"):
        assert {c[field] for c in fresh["cases"]}.isdisjoint(c[field] for c in original["cases"])
    original["inputs"]["manifest_sha256"] = "changed"
    engine.dump(prior, original)
    with pytest.raises(ValueError, match="manifest"):
        challenge_run(tmp_path, "invalid.json", exclude=prior)


def test_rank_counts_ties_against_the_target():
    scores = {"a": 0.9, "b": 0.5, "c": 0.5, "d": None, "e": 0.1}
    assert [challenge.rank(scores, k) for k in "abcde"] == [1, 3, 3, None, 4]
    assert challenge.rank(scores, "z") is None


def test_refuses_existing_output_and_unfrozen_model(tmp_path):
    challenge_run(tmp_path, count=1)
    with pytest.raises(FileExistsError):
        challenge_run(tmp_path, count=1)
    (tmp_path / "run" / "frozen.json").write_text(json.dumps(dict(model_sha256="0" * 64)))
    with pytest.raises(ValueError, match="frozen"):
        challenge_run(tmp_path, "new.json", count=1)
    with pytest.raises(SystemExit):
        challenge.main(["--cache", str(tmp_path / "missing"), "--run", str(tmp_path / "none")])
