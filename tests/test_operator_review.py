import http.client
import json
import sys
import threading
import types
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pytest

from miscell import cli, engine, pipeline, web
from miscell.features import FEATURE_NAMES
from miscell.formulas import split_address
from miscell.operator_review import review
from miscell.xlsx import read_book

CAMPUS = engine.ASSETS / "Campus.xlsx"
OPS = ("+", "-", "*", "/")


@dataclass
class Observation:
    values: tuple
    label: int
    group: object
    heading: str = ""

    def suggest(self, op):
        return f"=A1{op}B1"


class Net:
    """Returns a fixed probability row per first input, so tests choose each cell's vote."""

    def __init__(self, table):
        self.table = table

    def forward(self, x):
        p = np.array([self.table[int(v[0])] for v in x], dtype=float)
        return x, x, p


def fake_features(monkeypatch, extract):
    module = types.ModuleType("miscell.operator_features")
    module.OPS, module.NAMES, module.extract = OPS, [f"f{i}" for i in range(128)], extract
    monkeypatch.setitem(sys.modules, "miscell.operator_features", module)


def run(observations, table, cut=0.6, monkeypatch=None):
    fake_features(monkeypatch, lambda book: observations)
    return review({}, Net(table), cut)


def vector(kind):
    return (kind,) + (0.0,) * 127


SURE_TIMES = {0: [0.05, 0.05, 0.85, 0.05]}


def test_flags_whole_uniform_run(monkeypatch):
    rows = {("S", f"C{i}"): Observation(vector(0), 0, "run", "Area") for i in range(2, 5)}
    flags = run(rows, SURE_TIMES, monkeypatch=monkeypatch)
    assert sorted(flags) == sorted(rows)
    f = flags[("S", "C2")]
    assert (f["observed_operator"], f["proposed_operator"]) == ("+", "*")
    assert f["proposed_formula"] == "=A1*B1" and f["run"] == 3
    assert f["score"] == pytest.approx(0.85)
    assert "Area" in f["reason"] and "+" in f["reason"] and "*" in f["reason"]


@pytest.mark.parametrize(
    "rows, table",
    [
        # Two copies are too few.
        ({("S", f"C{i}"): Observation(vector(0), 0, "run") for i in (2, 3)}, SURE_TIMES),
        # Mixed observed operators are not a uniform run.
        (
            {("S", f"C{i}"): Observation(vector(0), i % 2, "run") for i in range(2, 6)},
            SURE_TIMES,
        ),
        # The network agrees with the workbook.
        ({("S", f"C{i}"): Observation(vector(0), 2, "run") for i in range(2, 5)}, SURE_TIMES),
        # Below the cut.
        (
            {("S", f"C{i}"): Observation(vector(0), 0, "run") for i in range(2, 5)},
            {0: [0.3, 0.1, 0.5, 0.1]},
        ),
        # No run id.
        ({("S", f"C{i}"): Observation(vector(0), 0, None) for i in range(2, 5)}, SURE_TIMES),
    ],
)
def test_abstains(monkeypatch, rows, table):
    assert run(rows, table, monkeypatch=monkeypatch) == {}


def test_averages_probabilities_across_run(monkeypatch):
    table = {0: [0.0, 0.0, 1.0, 0.0], 1: [1.0, 0.0, 0.0, 0.0]}
    rows = {
        ("S", "C2"): Observation(vector(0), 0, "run"),
        ("S", "C3"): Observation(vector(1), 0, "run"),
        ("S", "C4"): Observation(vector(1), 0, "run"),
    }
    # One confident member is outvoted by the rest of the run.
    assert run(rows, table, monkeypatch=monkeypatch) == {}
    rows[("S", "C3")] = Observation(vector(0), 0, "run")
    flags = run(rows, table, monkeypatch=monkeypatch)
    assert len(flags) == 3 and flags[("S", "C4")]["score"] == pytest.approx(2 / 3)


def campus_runs(book):
    """Pretend every formula column with three or more cells is one '+' run."""
    columns = defaultdict(list)
    for key, value in book.items():
        if isinstance(value, str) and value.startswith("="):
            columns[(key[0], split_address(key[1])[1])].append(key)
    rows = {}
    for group, keys in columns.items():
        if len(keys) >= 3:
            for key in keys:
                rows[key] = Observation(vector(0), 0, group, "Heading")
    assert rows
    return rows


@pytest.fixture
def models(tmp_path, monkeypatch):
    # The base network scores every cell 0.5. A cut above that flags nothing on its own.
    net = engine.Network(np.zeros((1, len(FEATURE_NAMES) + 1)), np.zeros(2))
    base = tmp_path / "model.json"
    engine.dump(base, net.export(FEATURE_NAMES, 0.75))
    operator = tmp_path / "operator.json"
    operator.write_text("{}", encoding="utf-8")
    fake_features(monkeypatch, campus_runs)
    module = types.ModuleType("miscell.operators")
    module.load = lambda path: (Net(SURE_TIMES), 0.6)
    monkeypatch.setitem(sys.modules, "miscell.operators", module)
    return base, operator


def test_audit_adds_separate_operator_findings_and_highlights_union(tmp_path, models, monkeypatch):
    base, operator = models
    plain = pipeline.audit(CAMPUS, base, tmp_path / "plain")
    assert "operator" not in plain
    marked = []
    real = pipeline.highlight
    monkeypatch.setattr(pipeline, "highlight", lambda s, d, k: (marked.append(k), real(s, d, k)))
    result = pipeline.audit(CAMPUS, base, tmp_path / "both", operator)
    assert result["findings"] == plain["findings"]
    found = result["operator"]["findings"]
    assert found and result["operator"]["threshold"] == 0.6
    for f in found:
        assert f["proposed_operator"] == "*" and f["proposed_formula"] == "=A1*B1"
        assert f["base_score"] == pytest.approx(0.5) or f["base_score"] is None
        assert f["base_flagged"] is False
    keys = {(f["sheet"], f["address"]) for f in found}
    base_keys = {(f["sheet"], f["address"]) for f in plain["findings"]}
    assert set(marked[0]) == keys | base_keys
    copy = tmp_path / "both" / "Campus.review.xlsx"
    assert read_book(copy) == read_book(CAMPUS)
    saved = json.loads((tmp_path / "both" / "Campus.json").read_text(encoding="utf-8"))
    assert len(saved["operator"]["findings"]) == len(found)


def test_cli_passes_operator_model(tmp_path, models, monkeypatch, capsys):
    base, operator = models
    out = tmp_path / "cli"
    args = ["miscell", "audit", str(CAMPUS), "--model", str(base), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args + ["--operator-model", str(operator)])
    cli.main()
    printed = capsys.readouterr().out
    assert "Operator network" in printed and "+ -> *" in printed
    assert "operator" in json.loads((out / "Campus.json").read_text(encoding="utf-8"))


def test_web_returns_operator_findings(models):
    base, operator = models
    server = web.make_server(base, port=0, operator_model=operator)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        origin = f"http://127.0.0.1:{port}"
        c.request("POST", "/audit/sample", b"", {"Origin": origin, "Host": f"127.0.0.1:{port}"})
        r = c.getresponse()
        status, body = r.status, r.read()
        c.close()
    finally:
        server.shutdown()
        server.server_close()
    assert status == 200
    result = json.loads(body)
    assert result["operator"]["findings"] and result["review"]
    # The page must present these as suggestions, apart from the cell scores.
    page = (web.WEB / "app.js").read_text(encoding="utf-8")
    assert '"Suggested"' in page and "Sign score" in page
