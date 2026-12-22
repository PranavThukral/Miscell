import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from miscell import operator_study as study
from miscell import operators, pretrain
from tools import replay_operator_excel as replay
from tools.evaluate_operator_pair import frozen_operator

PACKAGE = Path("checkpoints/operator")


def test_exact_feature_source_across_checkouts():
    for content in (b"a\nb\n", b"a\r\nb\r\n"):
        digest = hashlib.sha256(content).hexdigest()
        assert study.matching_source(b"a\nb\n", digest)
        assert study.matching_source(b"a\r\nb\r\n", digest)
        assert not study.matching_source(b"a\nc\n", digest)


def test_packaged_evaluation_verifies_the_record():
    record = json.loads((PACKAGE / "results.json").read_bytes())
    prov = record["collection"]["provenance_sha256"]
    cutoff = record["frozen"]["threshold"]
    model = PACKAGE / "model.json"
    assert frozen_operator(model, cutoff, prov) == pretrain.digest(PACKAGE / "results.json")
    with pytest.raises(ValueError):
        frozen_operator(model, cutoff, "wrong")
    with pytest.raises(ValueError):
        frozen_operator(model, cutoff - 0.01, prov)
    record["workbook_sha256"] = "different"
    with pytest.raises(ValueError):
        study.verify_package(PACKAGE, record, prov, cutoff)


def test_desktop_replay_matches_frozen_network_and_record():
    folder = PACKAGE / "excel"
    record = json.loads((folder / "replay.json").read_bytes())
    original = json.loads((PACKAGE / "results.json").read_bytes())
    assert record["reference_sha256"] == pretrain.digest(PACKAGE / "model.json")
    assert record["excel_model_sha256"] == pretrain.digest(folder / "model.json")
    assert record["excel_workbook_sha256"] == pretrain.digest(folder / "Miscell.xlsx")
    assert record["training"]["engine"] == "Excel"
    assert record["training"]["updates"] == original["training"]["updates"]
    assert record["data_sha256"] == original["frozen"]["data_sha256"]
    previous, cut = operators.load(PACKAGE / "model.json")
    current, cutoff = operators.load(folder / "model.json")
    saved, _, _ = operators.read_workbook(folder / "Miscell.xlsx")
    assert cut == cutoff == record["threshold"]
    for field in ("w", "v"):
        a, b = getattr(previous, field), getattr(current, field)
        np.testing.assert_array_equal(b, getattr(saved, field))
        assert np.max(np.abs(a - b)) == record["max_weight_difference"][field] < 1e-9
    for split in ("validation", "test"):
        assert record[split]["changed_decisions"] == 0
        assert record[split]["max_probability_difference"] < 1e-9
        assert record[split]["runs"] == original["collection"]["splits"][split]["runs"]


def test_replay_rejects_cutoff_crossing_even_with_tiny_drift(monkeypatch):
    model = SimpleNamespace(w=np.zeros(1), v=np.zeros(1))
    other = SimpleNamespace(w=np.zeros(1), v=np.zeros(1))

    def probabilities(net, data, split):
        top = 0.93 - (1e-12 if net is other and split == "test" else 0.0)
        return np.array([[top, 1 - top, 0.0, 0.0]])

    monkeypatch.setattr(study, "run_probabilities", probabilities)
    assert replay.compare(model, model, 0.93, {})["test"]["changed_decisions"] == 0
    with pytest.raises(ArithmeticError, match="test"):
        replay.compare(model, other, 0.93, {})
