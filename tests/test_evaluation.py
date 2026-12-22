import json

import pytest

from miscell.evaluation import Trial, choose_threshold, evaluate, failures

S = "Train"


def fault(id, target, scores, kind="sign", family="A"):
    return Trial(id, family, kind, (S, target), {(S, a): s for a, s in scores.items()})


def clean(id, scores, family="A"):
    return Trial(id, family, "clean", None, {(S, a): s for a, s in scores.items()})


def test_counts_and_ratios():
    trials = [
        fault("f1", "B2", {"B2": 0.9, "B3": 0.1}),            # TP, rank 1
        fault("f2", "B2", {"B2": 0.6, "B3": 0.8}),            # TP + FP, rank 2
        fault("f3", "B2", {"B2": 0.2, "B3": 0.1}),            # FN
        clean("c1", {"B2": 0.1, "B3": 0.7}),                  # clean alarm
        clean("c2", {"B2": 0.1}),
    ]
    r = evaluate(trials, 0.5)
    c = r["counts"]
    assert (c["tp"], c["fp"], c["fn"]) == (2, 2, 1)
    assert r["precision"] == 0.5
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert r["top1"] == pytest.approx(1 / 3)
    assert r["top5"] == pytest.approx(2 / 3)
    assert r["coverage"] == 1.0
    assert r["clean_false_alarm_rate"] == 0.5
    assert r["abstention_rate"] == pytest.approx(1 / 3)
    assert r["threshold"] == 0.5


def test_threshold_is_inclusive():
    r = evaluate([fault("f", "B2", {"B2": 0.5})], 0.5)
    assert r["counts"]["tp"] == 1


def test_ties_give_fractional_credit():
    scores = {"A1": 0.9, "B2": 0.9, "C3": 0.9, "D4": 0.95}
    r = evaluate([fault("f", "B2", scores)], 0.5)
    # One higher cell, three tied: rank 2-4 uniformly.
    assert r["top1"] == 0.0
    assert r["counts"]["top5_hits"] == 1.0
    r = evaluate([fault("f", "B2", {"A1": 0.9, "B2": 0.9})], 0.5)
    assert r["top1"] == 0.5
    assert r["counts"]["tied_targets"] == 1


def test_top5_tie_straddling_cutoff():
    scores = {f"A{i}": 0.99 for i in range(4)} | {f"B{i}": 0.8 for i in range(4)}
    r = evaluate([fault("f", "B0", scores)], 0.5)
    assert r["top5"] == pytest.approx(0.25)


def test_missing_and_unsupported_targets_are_misses_but_count_in_coverage():
    trials = [
        fault("seen", "B2", {"B2": 0.9}),
        fault("unseen", "B2", {"B3": 0.1}),
        fault("unsupported", "B2", {"B2": None, "B3": 0.9}),
    ]
    r = evaluate(trials, 0.5)
    assert r["coverage"] == pytest.approx(1 / 3)
    assert r["recall"] == pytest.approx(1 / 3)
    assert r["top1"] == pytest.approx(1 / 3)
    assert r["counts"]["fn"] == 2
    assert r["cell_coverage"] == pytest.approx(3 / 4)


def test_undefined_metrics_are_none():
    r = evaluate([clean("c", {"B2": 0.1})], 0.5)
    for key in ("precision", "recall", "f1", "top1", "top5", "coverage"):
        assert r[key] is None
    assert r["clean_false_alarm_rate"] == 0.0
    r = evaluate([], 0.5)
    assert r["clean_false_alarm_rate"] is None
    assert r["by_kind"] == {}


def test_zero_precision_and_recall_gives_zero_f1():
    r = evaluate([fault("f", "B2", {"B2": 0.1, "B3": 0.9})], 0.5)
    assert r["precision"] == 0.0 and r["recall"] == 0.0 and r["f1"] == 0.0


def test_breakdowns_and_json_safety():
    trials = [
        fault("f1", "B2", {"B2": 0.9}, kind="sign", family="L1"),
        fault("f2", "B2", {"B2": 0.1}, kind="reference", family="L2"),
        clean("c1", {"B2": 0.9}, family="L2"),
    ]
    r = evaluate(trials, 0.5)
    assert list(r["by_kind"]) == ["clean", "reference", "sign"]
    assert r["by_kind"]["sign"]["recall"] == 1.0
    assert r["by_kind"]["reference"]["recall"] == 0.0
    assert r["by_kind"]["clean"]["clean_false_alarm_rate"] == 1.0
    assert r["by_family"]["L2"]["counts"]["trials"] == 2
    assert json.loads(json.dumps(r, allow_nan=False)) == r


def test_deterministic_across_input_order():
    trials = [
        fault("f1", "B2", {"B2": 0.9, "B3": 0.9}, family="L1"),
        fault("f2", "B2", {"B2": 0.4}, kind="ref", family="L2"),
        clean("c1", {"B2": 0.7}),
    ]
    assert evaluate(trials, 0.5) == evaluate(list(reversed(trials)), 0.5)
    assert failures(trials, 0.5) == failures(reversed(trials), 0.5)


def test_accepts_iterables():
    gen = (fault(f"f{i}", "B2", {"B2": 0.9}) for i in range(3))
    assert evaluate(gen, 0.5)["recall"] == 1.0


def test_choose_threshold_prefers_precision():
    trials = [
        fault("f1", "B2", {"B2": 0.9, "B3": 0.3}),
        fault("f2", "B2", {"B2": 0.8, "B3": 0.3}),
        fault("f3", "B2", {"B2": 0.4, "B3": 0.5}),
        clean("c1", {"B2": 0.6}),
    ]
    # t=0.8: P=1, R=2/3 beats t=0.4 with more false positives.
    assert choose_threshold(trials) == 0.8


def test_choose_threshold_matches_brute_force():
    import random

    rng = random.Random(7)
    trials = []
    for i in range(40):
        scores = {f"C{j}": round(rng.random(), 2) for j in range(6)}
        if i % 4 == 0:
            trials.append(clean(f"t{i}", scores))
        else:
            scores["C0"] = round(min(1.0, scores["C0"] + 0.3), 2)
            trials.append(fault(f"t{i}", "C0", scores))

    def f_half(t):
        r = evaluate(trials, t)["counts"]
        tp, fp, fn = r["tp"], r["fp"], r["fn"]
        return 1.25 * tp / (1.25 * tp + 0.25 * fn + fp) if tp else 0.0

    chosen = choose_threshold(trials)
    candidates = {s for t in trials for s in t.scores.values()}
    assert f_half(chosen) == pytest.approx(max(f_half(t) for t in candidates))


def test_choose_threshold_without_detectable_targets():
    assert choose_threshold([clean("c", {"B2": 0.4})]) == 1.0
    assert choose_threshold([fault("f", "B2", {"B2": None})]) == 1.0
    assert choose_threshold([]) == 1.0


def test_failures_audit():
    trials = [
        fault("f1", "B2", {"B2": 0.2, "B3": 0.8}),
        fault("f2", "B2", {"B3": 0.1}),
        fault("f3", "B2", {"B2": None}),
        fault("f4", "B2", {"B2": 0.7, "B3": 0.7}),
        fault("f5", "B2", {"B2": 0.9}),
        clean("c1", {"B2": 0.6, "B3": 0.9}),
    ]
    rows = failures(trials, 0.5)
    summary = [(r["trial_id"], r["type"], r["reason"], r["address"]) for r in rows]
    assert summary == [
        ("c1", "false_positive", "clean_alarm", "B3"),
        ("c1", "false_positive", "clean_alarm", "B2"),
        ("f1", "miss", "below_threshold", "B2"),
        ("f1", "false_positive", "non_target", "B3"),
        ("f2", "miss", "unseen", "B2"),
        ("f3", "miss", "unsupported", "B2"),
        ("f4", "outranked", "outranked", "B2"),
        ("f4", "false_positive", "non_target", "B3"),
    ]
    assert rows[2]["rank"] == 2
    assert rows[2]["top_flagged"] == [{"sheet": S, "address": "B3", "score": 0.8}]
    assert rows[4]["score"] is None and rows[4]["rank"] is None
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows


@pytest.mark.parametrize("bad", [
    Trial("x", "A", "clean", (S, "B2"), {}),
    Trial("x", "A", "sign", None, {}),
    Trial("x", "A", "sign", (S, "B2"), {(S, "B2"): 1.5}),
    Trial("x", "A", "sign", (S, "B2"), {(S, "B2"): float("nan")}),
    Trial("x", "A", "sign", (S, "B2"), {"B2": 0.5}),
    Trial("x", "A", "sign", (S, "B2"), {(S, "B2"): True}),
])
def test_rejects_invalid_trials(bad):
    with pytest.raises((ValueError, TypeError)):
        evaluate([bad], 0.5)


def test_rejects_duplicate_ids_and_bad_thresholds():
    t = fault("f", "B2", {"B2": 0.9})
    with pytest.raises(ValueError):
        evaluate([t, t], 0.5)
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            evaluate([t], bad)
    with pytest.raises(ValueError):
        choose_threshold([t], beta=0)
