"""Synthetic checks of peer comparison: support, duplicates, caches, alignment and attribution."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from miscell import cohort
from miscell.formulas import col_letters
from tools import cohort_training as ct

N = 20
X = np.linspace(0, 1, N)
INPUTS = {"a": X, "b": 1 + X**2, "c": 2 + np.sin(5 * X)}
FORMULAS = {"d": ("a", "c", "*"), "e": ("b", "c", "+"), "f": ("d", "e", "-"), "g": ("f", "b", "*")}
ORDER = ("a", "b", "c", "d", "e", "f", "g")
OPS = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}


class Score:
    """Stands in for the network with one fixed probability."""

    def __init__(self, p=1.0):
        self.p = p

    def forward(self, x):
        return None, None, np.full(len(x), self.p)


def build(
    *,
    sheet="Data",
    row=3,
    col=1,
    ops=None,
    typed=(),
    factor=None,
    inputs=None,
    extra=None,
    order=ORDER,
    numbers=True,
):
    """One table of three inputs and four row-wise formulas. Returns the profile and column ids."""
    ops = {**FORMULAS, **(ops or {})}
    factor = factor or {}
    vals = {k: np.asarray(v, float) for k, v in {**INPUTS, **(inputs or {})}.items()}
    order = list(order)
    if extra is not None:
        pos, data = extra
        vals["z"] = np.asarray(data, float)
        order.insert(pos, "z")
    for k in ORDER:
        if k in ops:
            a, b, op = ops[k]
            vals[k] = OPS[op](vals[a], vals[b]) * factor.get(k, 1.0)
    letter = {k: col_letters(col + i) for i, k in enumerate(order)}
    book, cache = {}, {}
    for k in order:
        for i, v in enumerate(vals[k], row):
            key = (sheet, f"{letter[k]}{i}")
            cache[key] = float(v)
            if k in ops and k not in typed:
                a, b, op = ops[k]
                tail = f"*{factor[k]}" if k in factor else ""
                book[key] = f"=({letter[a]}{i}{op}{letter[b]}{i}){tail}"
            else:
                book[key] = float(v)
    profile = cohort.Profile(book, cache if numbers else {})
    return profile, {k: profile.index.get((sheet, f"{letter[k]}{row}")) for k in order}


def cohort_of(count=4, **kw):
    # Independent authors place the same table at different positions.
    return [build(row=3 + i, col=1 + i, **kw)[0] for i in range(count)]


def named(ids, found):
    names = {v: k for k, v in ids.items()}
    return {names.get(j, j): value for j, value in found.items()}


def flagged(target, ids, peers, p=1.0):
    result = cohort.assess(target, peers, Score(p), 0.5)
    return set(named(ids, {j: why for j, (_, _, why) in result.items() if why}))


def evidence(target, peers):
    return {j: tuple(cohort.vector(x)) for j, x in cohort.describe(target, peers)}


@pytest.fixture(scope="module")
def peers():
    return cohort_of()


# Feature schema


def test_feature_schema_matches_vector_and_stays_in_unit_range(peers):
    assert len(cohort.FEATURES) == 20 and len(set(cohort.FEATURES)) == 20
    rows = []
    for target, _ in (build(), build(ops={"d": ("a", "c", "+")}), build(typed={"e"})):
        rows += list(evidence(target, peers).values())
    for seed in range(94000, 94012):
        group, clean, changed, _, _ = ct.example(seed, holdout=seed % 2 == 0)
        rows += list(evidence(clean, group).values()) + list(evidence(changed, group).values())
    values = np.array(rows)
    assert values.shape[1] == len(cohort.FEATURES)
    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1


def test_saved_model_uses_current_feature_schema():
    path = Path("checkpoints/cohort/model.json")
    if not path.exists():
        pytest.skip("No cohort checkpoint")
    from miscell import engine

    net, cut = engine.Network.load(path, cohort.FEATURES)
    assert net.w.shape[1] == len(cohort.FEATURES) + 1 and 0 <= cut <= 1


# Support, alignment and invariance


def test_clean_target_aligns_with_shifted_peers_without_flags(peers):
    target, ids = build(row=10, col=5)
    result = cohort.assess(target, peers, Score(), 0.5)
    assert set(named(ids, result)) == set(ORDER)
    for x, _, why in result.values():
        assert why is None and x["peers"] == 4 and x["align"] == 4 and x["typical"]


def test_minimum_peer_support(peers):
    target, _ = build(ops={"d": ("a", "c", "+")})
    assert not list(cohort.describe(target, peers[: cohort.MIN_PEERS - 1]))
    assert len(evidence(target, peers[: cohort.MIN_PEERS])) == len(ORDER)


def test_peer_order_does_not_change_evidence(peers):
    target, _ = build(ops={"d": ("a", "c", "+")})
    assert evidence(target, peers) == evidence(target, peers[::-1])
    assert evidence(target, peers) == evidence(target, peers[2:] + peers[:2])


def test_unrelated_books_add_no_support_or_flags(peers):
    # Another task sharing only two generic columns.
    other = dict(
        inputs={"c": 3 + np.cos(4 * X)},
        ops={
            "d": ("a", "b", "-"),
            "e": ("c", "a", "*"),
            "f": ("e", "b", "/"),
            "g": ("d", "c", "+"),
        },
    )
    unrelated = [build(row=5 + i, col=2 + i, **other)[0] for i in range(4)]
    clean, ids = build()
    assert not flagged(clean, ids, unrelated)
    assert evidence(clean, peers + unrelated) == evidence(clean, peers)
    faulty, ids = build(ops={"e": ("b", "c", "-")})
    assert evidence(faulty, peers + unrelated) == evidence(faulty, peers)


def test_inserted_helper_column_raises_no_alarm():
    order = ("a", "d", "e", "f", "g", "b", "c")
    group = cohort_of(order=order)
    for pos in (1, 2, 4):
        target, ids = build(order=order, extra=(pos, np.cos(3 * X) + 5))
        assert not flagged(target, ids, group)


def test_columns_beside_an_inserted_column_align_with_their_own_peer_column():
    order = ("a", "d", "e", "f", "g", "b", "c")
    group = cohort_of(order=order)
    target, ids = build(order=order, extra=(2, np.cos(3 * X) + 5))
    found = named(ids, dict(cohort.describe(target, group)))
    assert all(found[k]["typical"] for k in order)


# Duplicates and same-author copies


def test_duplicate_peers_count_once(peers):
    target, _ = build(ops={"d": ("a", "c", "+")})
    assert not list(cohort.describe(target, [peers[0]] * 3 + [peers[1]]))
    renamed = cohort.Profile(
        {("Other", a): v for (_, a), v in peers[0].book.items()},
        {("Other", a): v for (_, a), v in peers[0].numbers.items()},
    )
    assert renamed.signature == peers[0].signature
    assert not list(cohort.describe(target, [peers[0], renamed, peers[1]]))


def test_copy_of_the_target_is_not_a_peer(peers):
    target, _ = build(ops={"d": ("a", "c", "+")})
    copy = cohort.Profile(dict(target.book), dict(target.numbers))
    assert not list(cohort.describe(target, [copy, *peers[:2]]))
    rows = list(cohort.describe(target, [copy, *peers[:3]]))
    assert rows and all(x["peers"] == 3 for _, x in rows)


def test_rearranged_inputs_are_not_duplicates():
    target, _ = build()
    book = dict(target.book)
    book["Data", "A5"], book["Data", "A6"] = book["Data", "A6"], book["Data", "A5"]
    assert cohort.Profile(book, target.numbers).signature != target.signature


def test_copies_with_different_saved_results_do_not_depend_on_order(peers):
    copy, _ = build(row=30, col=2)
    numbers = {k: v * 1.5 if k[1].startswith("F") else v for k, v in copy.numbers.items()}
    stale = cohort.Profile(copy.book, numbers)
    assert stale.signature == copy.signature
    target, _ = build(ops={"f": ("d", "e", "+")})
    assert evidence(target, peers[:2] + [copy, stale]) == evidence(
        target, peers[:2] + [stale, copy]
    )


# Missing or partial saved results


def test_missing_saved_results_produce_no_comparison(peers):
    target, _ = build(numbers=False)
    assert target.columns == [] and cohort.assess(target, peers, Score(), 0.5) == {}
    blank = cohort_of(numbers=False)
    faulty, _ = build(ops={"d": ("a", "c", "+")})
    assert not list(cohort.describe(faulty, peers[:2] + blank))
    assert all(x["peers"] == 3 for _, x in cohort.describe(faulty, peers[:3] + blank))


def test_gaps_and_unusable_saved_values_break_runs():
    target, ids = build()
    numbers = dict(target.numbers)
    # Row 12 leaves 9 and 10 cells on either side, both short of a run.
    del numbers["Data", "D12"]
    numbers["Data", "E12"] = float("nan")
    numbers["Data", "F12"] = True
    numbers["Data", "G12"] = "#DIV/0!"
    found = cohort.Profile(target.book, numbers)
    columns = {s.col for s in found.columns}
    assert columns == {1, 2, 3}
    assert all(len(s.keys) >= cohort.MIN_ROWS for s in found.columns)


def test_reference_to_a_text_cell_does_not_crash(peers):
    target, ids = build()
    book, numbers = dict(target.book), dict(target.numbers)
    book["Data", "Z1"] = numbers["Data", "Z1"] = "Rate"
    for key, value in target.book.items():
        if key[1].startswith("G"):
            book[key] = value + "+0*$Z$1"
    flagged(cohort.Profile(book, numbers), ids, peers)


# Formula dependencies


def test_sources_follow_runs_constants_names_and_other_sheets():
    book, numbers = {}, {}
    for r in range(2, 16):
        for c, v in (("A", r), ("B", r * r)):
            book["In", f"{c}{r}"] = numbers["In", f"{c}{r}"] = float(v)
        book["Calc", f"C{r}"] = f"=in!A{r}*$F$1+Rate+C{r}*0+SUM(in!B1:B400)"
        numbers["Calc", f"C{r}"] = float(r * 2 + 3)
    book["Calc", "F1"] = numbers["Calc", "F1"] = 2.0
    book["Calc", "G1"] = numbers["Calc", "G1"] = 3.0
    p = cohort.Profile(book, numbers, {"RATE": "Calc!$G$1"})
    j = p.index["Calc", "C2"]
    runs, constants = p.sources(j)
    assert runs == {p.index["In", "A2"]}
    assert constants == {("Calc", "F1"), ("Calc", "G1")}


# Attribution and flagging


def test_wrong_operation_is_flagged_at_its_origin_not_downstream(peers):
    target, ids = build(ops={"d": ("a", "c", "+")})
    assert flagged(target, ids, peers) == {"d"}
    rows = named(ids, dict(cohort.describe(target, peers)))
    assert rows["f"]["rare_shape"] and rows["g"]["rare_shape"]


def test_typed_copy_of_correct_results_is_flagged(peers):
    target, ids = build(typed={"e"})
    assert flagged(target, ids, peers) == {"e"}
    rows = named(ids, dict(cohort.describe(target, peers)))
    assert cohort.rule(rows["e"], 1.0, 0.5) == "typed"
    # Inputs every peer also typed remain silent.
    assert all(cohort.rule(rows[k], 1.0, 0.5) is None for k in "abc")


def test_low_network_score_silences_shape_and_typed_calls(peers):
    for kw, k in ((dict(ops={"d": ("a", "c", "+")}), "d"), (dict(typed={"e"}), "e")):
        target, ids = build(**kw)
        rows = named(ids, dict(cohort.describe(target, peers)))
        assert cohort.rule(rows[k], 1.0, 0.5) and cohort.rule(rows[k], 0.0, 0.5) is None


def test_scale_rule_flags_odd_factor_but_exempts_decimal_units(peers):
    target, ids = build(factor={"g": 1.19})
    rows = named(ids, dict(cohort.describe(target, peers)))
    assert cohort.rule(rows["g"], 0.0, 0.5) == "scale"
    for factor in (100, 0.01):
        target, ids = build(factor={"g": factor})
        rows = named(ids, dict(cohort.describe(target, peers)))
        assert all(cohort.rule(x, 1.0, 0.5) is None for x in rows.values())


def test_equivalent_formula_spelling_is_not_flagged(peers):
    for ops in ({"d": ("c", "a", "*")}, {"e": ("c", "b", "+")}):
        target, ids = build(ops=ops)
        assert not flagged(target, ids, peers)


def test_decimal_unit_change_in_final_column_is_not_flagged(peers):
    target, ids = build(factor={"g": 100})
    assert not flagged(target, ids, peers)


def test_scale_error_is_not_repeated_downstream(peers):
    target, ids = build(factor={"d": 1.19})
    assert flagged(target, ids, peers) == {"d"}


# Generated training data and controls


def test_generator_is_deterministic_per_seed():
    for holdout in (False, True):
        first, second = ct.example(12345, holdout=holdout), ct.example(12345, holdout=holdout)
        assert first[3:] == second[3:]
        for a, b in zip([*first[0], *first[1:3]], [*second[0], *second[1:3]], strict=True):
            assert a.book == b.book and a.numbers == b.numbers
    assert ct.collect(3) == ct.collect(3)


def test_holdout_control_differs_from_its_pair_only_in_the_planted_column():
    for seed in range(94000, 94030):
        _, clean, changed, mark, kind = ct.example(seed, holdout=True)
        assert [c.keys for c in clean.columns] == [c.keys for c in changed.columns]
        diff = {k for k in clean.book if clean.book[k] != changed.book.get(k)}
        assert clean.book.keys() == changed.book.keys()
        assert diff and diff <= set(changed.columns[mark].keys), (seed, kind)


def test_every_planted_column_is_compared_and_labelled_once():
    samples = ct.collect(24)
    for seed in range(12000, 12024):
        rows = [s for s in samples if s[0] == seed]
        assert sum(s[3] for s in rows) == 1
        assert all(s[1] in ("clean", "other") for s in rows if not s[3])
        assert all(s[1] in ct.FAULTS for s in rows if s[3])


def test_training_and_control_seeds_do_not_overlap():
    import inspect

    from tools import study_cohort

    def default(fn, name):
        return inspect.signature(fn).parameters[name].default

    training = range(default(ct.collect, "base"), default(ct.collect, "base") + 4096)
    controls = study_cohort.controls
    held = range(default(controls, "base"), default(controls, "base") + default(controls, "count"))
    assert not set(training) & set(held)


def test_assessment_is_independent_of_string_hashing():
    script = (
        "import hashlib\n"
        "import numpy as np\n"
        "from miscell import cohort\n"
        "from tools import cohort_training as ct\n"
        "class S:\n"
        "    def forward(self, x): return None, None, np.ones(len(x))\n"
        "out = []\n"
        "for seed in range(94000, 94008):\n"
        "    peers, clean, changed, *_ = ct.example(seed, holdout=True)\n"
        "    for t in (clean, changed):\n"
        "        for j, (x, _, r) in sorted(cohort.assess(t, peers, S(), 0.5).items()):\n"
        "            out.append((seed, j, r, cohort.vector(x)))\n"
        "print(hashlib.sha256(repr(out).encode()).hexdigest())\n"
    )
    root = Path(__file__).resolve().parents[1]
    digests = set()
    for seed in ("0", "1", "4242"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(root)}
        run = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            cwd=root,
            check=True,
        )
        digests.add(run.stdout.strip())
    assert len(digests) == 1
