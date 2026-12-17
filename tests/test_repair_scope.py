import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.repair_scope import category, diagnose, tokens


@pytest.mark.parametrize(
    "a,b,kind",
    [
        ("=A1+B1", "=B1+B1", "reference_only"),
        ("=A1+B1", "=A1-B1", "arithmetic_operator_only"),
        ("=A1+5", "=A1+7", "literal_only"),
        ("=A1+5", "=A1+7+8", "other_formula_edit"),
        ("=SUM(A1:B1)", "=MAX(A1:B1)", "function_only"),
        ("=INDIRECT(A1)", "=A1", "unsupported"),
        (10, "=SUM(A1:B1)", "insert_formula"),
        ("=SUM(A1:B1)", None, "remove_formula"),
        (10, 5, "non_formula"),
    ],
)
def test_categories(a, b, kind):
    key = ("S", "C1")
    assert category(tokens(a, key), tokens(b, key)) == kind


def test_possible_repair_counts_require_matching_relative_references():
    keys = [("S", f"C{i}") for i in (1, 2, 3, 8)]
    book = {k: f"=A{i}+B{i}" for i, k in zip((1, 2, 3, 8), keys)}
    item = SimpleNamespace(
        book=book,
        errors=dict.fromkeys(keys),
        corrected=None,
        fixes=dict(zip(keys, ["=A1-B1", "=A2+E2", "=A3-F3", "=A8*B8"])),
    )
    c = diagnose(item)
    assert c["aligned"] == 4 and c["aligned_in_scope"] == 3
    assert c["possible_operator_repair"] == 2 and c["possible_in_scope"] == 1
    assert c["scope_reference_only"] == 1
    item.corrected = {("S", "D2"): "=B2-C2"}
    item.incidents = [SimpleNamespace(cells=[keys[0]], fixed=[("S", "D2")])]
    c = diagnose(item)
    assert c["aligned"] == 1 and c["possible_in_scope"] == 1
    item.incidents.append(SimpleNamespace(cells=[keys[0]], fixed=[("S", "D3")]))
    assert diagnose(item)["aligned"] == 0


def test_external_coverage_matches_paired_run():
    root = Path("checkpoints/operator")
    edits = json.loads((root / "edits.json").read_bytes())
    pair = json.loads((root / "paired.json").read_bytes())
    for name, row in edits["corpora"].items():
        counts = row["cells"]
        other = pair["external"][name]
        assert counts["labels"] == other["labels"]
        assert counts["in_scope"] == other["operator_coverage"]["labeled_in_run"]
        assert sum(v for k, v in counts.items() if k.startswith("edit_")) == counts["aligned"]
        assert counts["possible_in_scope"] <= counts["aligned_in_scope"] <= counts["in_scope"]
    for key in ("labels", "incidents"):
        assert edits["input_sha256"][f"{key}.jsonl"] == pair["source_sha256"][f"external_{key}"]
