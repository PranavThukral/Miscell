import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook

from miscell import benchmark, engine
from miscell.benchmark_data import Labeled, _obtain, addresses, read_labeled
from miscell.features import EXTENDED_NAMES, FEATURE_NAMES, extract
from miscell.pipeline import audit, groups


def test_extended_context_and_backwards_compatibility():
    b = {
        ("S", "A1"): 4,
        ("S", "A2"): 7,
        ("S", "A3"): 11,
        ("S", "B1"): 5,
        ("S", "B2"): 6,
        ("S", "B3"): "=SUM(B1:B2)",
        ("S", "C1"): 2,
        ("S", "C3"): "=SUM(C1:C2)",
    }
    old = extract(b)
    new = extract(b, extended=True)
    assert ("S", "A3") not in old
    for key, row in old.items():
        assert new[key].values[: len(FEATURE_NAMES)] == row.values
    a = new["S", "A3"]
    assert a.get("number_equals_sum") == a.get("neighbor_sum_matches") == 1
    assert any("A1:A2" in reason for reason in a.reasons)
    assert new["S", "C3"].get("subtotal_edge") == 1
    assert new["S", "B3"].get("subtotal_edge") == 0
    assert all(
        len(v.values) == len(EXTENDED_NAMES) and np.max(np.abs(v.values)) <= 1 for v in new.values()
    )
    b["S", "B3"] = "=SUM(B1:B2)*2"
    del b["S", "C3"]
    assert extract(b, extended=True)["S", "A3"].get("neighbor_sum_matches") == 0


def test_ratio_needs_varying_inputs():
    b = {("S", f"{c}{i}"): i * k for i in range(1, 5) for c, k in [("A", 1), ("B", 2)]}
    assert extract(b, extended=True)["S", "B2"].get("number_matches_ratio") == 1
    b["S", "B1"] = 3
    assert extract(b, extended=True)["S", "B2"].get("number_matches_ratio") == 0


def labeled_batch():
    book = {
        ("S", "A1"): 2,
        ("S", "A2"): "=A1+2",
        ("S", "A3"): '=INDIRECT("A1")',
        ("Clean", "A1"): 10,
        ("Unlabeled", "A1"): "=S!A1*3",
    }
    errors = {
        ("S", "A1"): "missing",
        ("S", "A2"): "formula",
        ("S", "A3"): "formula",
        ("S", "D1"): "missing",
    }
    item = Labeled("book", book, {"S", "Clean"}, errors, {("S", "A3")})
    batch = benchmark.prepare({"book": item}, {"family": ["book"]})
    p = np.array([0.8 if k[0] == "S" else 0.6 for k in batch[0].keys])
    return batch, [p]


def test_multi_error_metrics_account_for_unsupported_and_missed_candidates():
    batch, scores = labeled_batch()
    assert len(scores[0]) == 3
    cut = benchmark.threshold(batch, scores)
    assert cut == 0.8
    m = benchmark.report(batch, scores, cut)
    assert (m["tp"], m["fp"], m["fn"], m["covered"]) == (2, 0, 2, 2)
    assert m["precision"] == 1 and m["recall"] == 0.5
    assert m["serious_covered"] == 0 and m["serious_labels"] == 1
    assert m["clean_book_alarm_rate"] is None
    assert m["bootstrap_95"]["recall"] == [0.5, 0.5]
    assert m["clean_sheet_alarm_rate"] == 0
    assert benchmark.report(batch, scores, 0.6)["clean_sheet_alarm_rate"] == 1
    misses = list(benchmark.discrepancies(batch, scores, 0.6))
    assert {d["reason"] for d in misses} == {"unmatched", "unsupported", "not_candidate"}
    json.dumps(m, allow_nan=False)
    with pytest.raises(ValueError):
        benchmark.threshold(batch, [np.zeros(3) + np.nan])


def test_threshold_ties_inclusive():
    batch, scores = labeled_batch()
    scores[0][:] = 0.5
    assert benchmark.threshold(batch, scores) == 0.5
    assert benchmark.report(batch, scores, 0.5)["fp"] == 1
    assert benchmark.report(batch, scores, 0.51)["precision"] is None


def test_parser_guards(tmp_path):
    assert addresses("a1, B20,") == {"A1", "B20"}
    for text in ("A1,A1", "A1:B2", "A0"):
        with pytest.raises(ValueError):
            addresses(text)
    path = tmp_path / "reader"
    with pytest.raises(FileNotFoundError):
        _obtain(path, "", "", False)
    path.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="Checksum"):
        _obtain(path, "", "", False)


def test_folds_keep_related_books_and_thresholds_separate():
    batch, scores = labeled_batch()
    batch = [replace(batch[0], layout=str(i // 2)) for i in range(20)]
    seen = []
    for train, val, check in benchmark.folds(batch):
        t, v, h = [{b.layout for b in part} for part in (train, val, check)]
        assert not (t & v or t & h or v & h)
        assert len(t | v | h) == 10
        seen.extend(b.layout for b in check)
    assert sorted(seen) == sorted(b.layout for b in batch)
    mixed = benchmark.report(batch[:2], scores * 2, [0.6, 0.9])
    assert mixed["threshold"] is None and mixed["tp"] == 2 and mixed["fp"] == 1


def test_template_and_extended_audit(tmp_path):
    schema = json.loads((engine.ASSETS / "extended.json").read_text())
    assert schema["features"] == list(EXTENDED_NAMES)
    template = load_workbook(engine.ASSETS / "extended.xlsx", read_only=True)
    try:
        assert tuple(c.value for c in template["Batch"][4][3:]) == EXTENDED_NAMES
        assert "SUMPRODUCT" in template["Forward"]["C5"].value
    finally:
        template.close()
    net = engine.initial(len(EXTENDED_NAMES), 32, np.random.default_rng(1))
    model = tmp_path / "model.json"
    engine.dump(model, net.export(EXTENDED_NAMES, 1))
    result = audit(engine.ASSETS / "Campus.xlsx", model, tmp_path)
    assert result["scored"] > 0 and not result["findings"]


CACHE = Path("outputs/research")


@pytest.mark.skipif(
    not all((CACHE / p).exists() for p in ["zhang-pinned.zip", "xlsx.mjs"]),
    reason="optional local benchmark cache",
)
def test_pinned_data_split():
    data = read_labeled(CACHE)
    splits = groups({k: b.book for k, b in data.items()}, benchmark.SEED)
    assert [sum(map(len, s.values())) for s in splits.values()] == [41, 15, 14]
    assert [
        sum(len(data[n].errors) for names in s.values() for n in names) for s in splits.values()
    ] == [2233, 441, 1028]
    assert len({layout for s in splits.values() for layout in s}) == sum(map(len, splits.values()))
