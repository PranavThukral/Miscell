import json
from pathlib import Path

import numpy as np
import pytest

from miscell import pretrain
from tools import masked_reference as probe


def table(expr, n=5):
    book = {("S", f"{col}1"): col for col in "ABCDE"}
    for row in range(2, n + 2):
        for col in "ABCD":
            book["S", f"{col}{row}"] = row
        book["S", f"E{row}"] = expr.format(row)
    return book


def test_swapping_entire_input_column_keeps_every_candidate_and_feature_identical():
    first, second = (probe.tasks(table(expr), "1")[0][0] for expr in ("=A{0}/D{0}", "=B{0}/D{0}"))
    assert first.correct != second.correct
    assert first.candidates == second.candidates == (-4, -3, -2)
    np.testing.assert_array_equal(first.features, second.features)
    assert probe.credit(first, np.ones(3)) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "formula,reason",
    [
        ("=A{0}/A{0}", "reused_operand"),
        ("=SUM(A{0}:D{0})", "no_operand"),
        ("=S!B{0}*5", "no_operand"),
        ("=A{0}+B{0}+C{0}+D{0}", "no_competitor"),
        ("=Z{0}*3", "answer_outside_candidates"),
    ],
)
def test_exclusions(formula, reason):
    tasks, counts = probe.tasks(table(formula), "1")
    assert not tasks and counts[reason] == 1


def test_no_bridging_short_runs_and_missing_data():
    book = table("=A{0}+B{0}")
    del book["S", "E4"]
    assert not probe.tasks(book, "1")[0]
    book = table("=A{0}+B{0}")
    del book["S", "A4"]
    assert probe.tasks(book, "1")[1]["answer_outside_candidates"] == 1


def test_candidate_sampling_checks_only_three_rows():
    book = table("=A{0}+D{0}", n=7)
    for i in (3, 4, 6, 7):
        del book["S", f"B{i}"]
    assert -3 in probe.tasks(book, "1")[0][0].candidates
    del book["S", "B5"]
    assert -3 not in probe.tasks(book, "1")[0][0].candidates


def test_layout_weight_is_unchanged_by_repeating_its_training_task():
    a, b = (probe.tasks(table(expr), "1")[0][0] for expr in ("=A{0}/D{0}", "=B{0}/D{0}"))
    n = a.features.shape[1]
    np.testing.assert_allclose(probe.fit([[a], [b]], n), probe.fit([[a] * 8, [b]], n), atol=1e-10)


def test_report_pins_the_same_split_and_probe():
    path = Path("checkpoints/operator")
    report = json.loads((path / "masked-reference.json").read_bytes())
    frozen = json.loads((path / "results.json").read_bytes())
    assert report["provenance_sha256"] == frozen["collection"]["provenance_sha256"]
    assert report["source_sha256"] == pretrain.digest(Path(probe.__file__))
    assert set(report["counts"]) == {"train", "validation"}
    for split, counts in report["counts"].items():
        assert counts["layouts"] == frozen["collection"]["splits"][split]["layouts"]
        assert 0 < counts["sampled"] <= counts["eligible"]
