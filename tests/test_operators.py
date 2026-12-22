import importlib.util
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from miscell import operator_study, operators, pipeline, pretrain
from miscell.operator_features import NAMES, extract
from miscell.operator_review import review

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints/operator"


def random_net(seed=0):
    rng = np.random.default_rng(seed)
    net = operators.initial(128, 32, rng)
    net.w[:, 0] = rng.normal(0, 0.1, 32)
    net.v[:] = rng.normal(0, 0.4, net.v.shape)
    return net


def test_softmax_step_follows_the_cross_entropy_gradient():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-1, 1, (32, 128)), rng.integers(0, 4, 32)
    net = random_net()

    def loss(n):
        p = n.forward(x)[2]
        return -np.log(p[np.arange(32), y]).mean()

    moved = net.copy()
    reported = moved.step(x, y, 1.0)
    assert reported == pytest.approx(loss(net), abs=1e-12)
    for block, index in (("w", (0, 0)), ("w", (5, 77)), ("v", (0, 0)), ("v", (3, 32))):
        up, down = net.copy(), net.copy()
        getattr(up, block)[index] += 1e-6
        getattr(down, block)[index] -= 1e-6
        numeric = (loss(up) - loss(down)) / 2e-6
        applied = getattr(net, block)[index] - getattr(moved, block)[index]
        assert applied == pytest.approx(numeric, abs=1e-7)
    p = net.forward(x)[2]
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12)


def test_batches_keep_or_balance_operator_shares_deterministically():
    y = np.repeat(np.arange(4), (900, 80, 15, 5))
    natural = operators.make_batches(y, 32, np.random.default_rng(1), 1.0)
    equal = operators.make_batches(y, 32, np.random.default_rng(1), 0.0)
    again = operators.make_batches(y, 32, np.random.default_rng(1), 1.0)
    assert natural.shape == equal.shape == (32, 32)
    assert np.array_equal(natural, again)
    counts = np.bincount(y[natural.ravel()], minlength=4)
    assert (counts >= np.bincount(y)).all() and counts.sum() - len(y) < 32
    assert np.bincount(y[equal.ravel()]).tolist() == [256] * 4


def test_a_shorter_run_equals_the_same_prefix_of_a_longer_rehearsal():
    """Selection evaluates every epoch of one rehearsal. The Excel run must match its prefix."""
    rng = np.random.default_rng(2)
    x, y = rng.uniform(-1, 1, (200, 128)), rng.integers(0, 4, 200)
    short, _ = operators.rehearse(x, y, seed=5, epochs=2, rate=0.1, power=0.5)
    net, batches, order = operators.plan(x, y, seed=5, epochs=4, power=0.5)
    for epoch in order[:2]:
        for i in epoch:
            net.step(x[batches[i]], y[batches[i]], 0.1)
    assert np.array_equal(net.w, short.w) and np.array_equal(net.v, short.v)


def test_export_and_load_check_the_schema(tmp_path):
    net = random_net()
    path = tmp_path / "model.json"
    path.write_text(json.dumps(net.export(NAMES, 0.9)), encoding="utf-8")
    loaded, cut = operators.load(path)
    assert cut == 0.9
    assert np.array_equal(loaded.w, net.w) and np.array_equal(loaded.v, net.v)
    x = np.random.default_rng(3).uniform(-1, 1, (5, 128))
    p = loaded.forward(x)[2]
    assert p.shape == (5, 4) and np.allclose(p.sum(axis=1), 1)
    for change in (
        dict(features=list(NAMES[::-1])),
        dict(operators=["-", "+", "*", "/"]),
        dict(threshold=0.2),
        dict(output=net.v[:3].tolist()),
        dict(kind=None),
    ):
        path.write_text(json.dumps(dict(net.export(NAMES, 0.9), **change)), encoding="utf-8")
        with pytest.raises((ValueError, KeyError)):
            operators.load(path)


@dataclass
class Row:
    values: tuple
    label: int
    group: object


def test_runs_need_three_members_and_one_operator():
    rows = {
        ("S", "A1"): Row((0.0,), 1, "a"),
        ("S", "A2"): Row((0.0,), 1, "a"),
        ("S", "A3"): Row((0.0,), 1, "a"),
        ("S", "B1"): Row((0.0,), 1, "b"),
        ("S", "B2"): Row((0.0,), 1, "b"),
        ("S", "C1"): Row((0.0,), 0, "c"),
        ("S", "C2"): Row((0.0,), 2, "c"),
        ("S", "C3"): Row((0.0,), 0, "c"),
        ("S", "D1"): Row((0.0,), 3, None),
    }
    assert operators.runs(rows) == {"a": ([("S", "A1"), ("S", "A2"), ("S", "A3")], 1)}


def test_swap_accounting_and_calibration():
    # Stored labels 0. Run 0 confidently right, run 1 confidently wrong, run 2 unsure.
    p = np.array([[0.9, 0.05, 0.03, 0.02], [0.1, 0.8, 0.05, 0.05], [0.4, 0.3, 0.2, 0.1]])
    labels = np.zeros(3, int)
    layouts = np.array([0, 0, 1])
    r = operator_study.outcomes(p, labels, layouts, 0.75)
    assert (r["answered"], r["stored_flags"], r["layouts_with_flags"]) == (2, 1, 1)
    # Filling run 0 with any other operator is flagged and restored. Run 1 filled with
    # "-" agrees with the network. Filled with "*" or "/" it is flagged with "-".
    assert (r["swap_trials"], r["swap_flags"], r["swap_restored"]) == (9, 5, 3)
    assert r["swap_restored_by_layout"] == pytest.approx(0.25)
    assert operator_study.outcomes(p, labels, layouts, 0.85)["stored_flags"] == 0
    many = np.tile(p[:1], (200, 1))
    many[0] = p[1]
    cut, result = operator_study.calibrate(many, np.zeros(200, int), np.arange(200))
    assert cut == 0.3 and result["stored_flag_rate"] == 0.005
    many[1] = p[1]
    many[2] = [0.05, 0.85, 0.05, 0.05]
    cut, result = operator_study.calibrate(many, np.zeros(200, int), np.arange(200))
    assert cut == 0.81 and result["stored_flags"] == 1


def test_run_probabilities_average_each_run():
    net = random_net()
    x = np.random.default_rng(4).uniform(-1, 1, (7, 128))
    data = dict(validation_run_x=x, validation_run_size=np.array([3, 4]))
    p = operator_study.run_probabilities(net, data, "validation")
    each = net.forward(x)[2]
    np.testing.assert_allclose(p, [each[:3].mean(0), each[3:].mean(0)], atol=1e-15)


class Fixed:
    """Probabilities that favour one operator for every row."""

    def __init__(self, k, sure=0.9):
        self.p = np.full(4, (1 - sure) / 3)
        self.p[k] = sure

    def forward(self, x):
        return x, x, np.tile(self.p, (len(x), 1))


def test_study_flags_match_the_review_module():
    book = pipeline.read_book(ROOT / "examples/RepeatedError.xlsx")
    rows = extract(book)
    run = [k for k in rows if k[0] == "Channel sales" and k[1][0] == "H"]
    assert len(run) == 7 and {rows[k].label for k in run} == {0}
    for k, cut in ((1, 0.8), (0, 0.8), (1, 0.95)):
        _, found = operator_study.flags(book, Fixed(k), cut)
        assert set(found) == set(review(book, Fixed(k), cut))
    _, found = operator_study.flags(book, Fixed(1), 0.8)
    assert set(run) <= set(found)
    assert found["Channel sales", "H2"] == "=F2-G2"
    assert all(book[k] != found[k] for k in found)


def test_caps_keep_the_first_rows_of_each_workbook():
    layouts = np.array([0, 0, 0, 4, 4, 9])
    assert operator_study.capped(layouts, 2).tolist() == [1, 1, 0, 1, 1, 1]
    assert operator_study.capped(layouts, 1).tolist() == [1, 0, 0, 1, 0, 1]


def test_held_out_layouts_follow_a_fixed_salted_hash():
    parts = [operator_study.part(f"{i:016x}") for i in range(4000)]
    share = {p: parts.count(p) / len(parts) for p in set(parts)}
    assert set(share) == {"train", "validation", "test"}
    assert 0.08 < share["validation"] < 0.12 and 0.08 < share["test"] < 0.12
    assert operator_study.part("c96b9161301639d3") == operator_study.part("c96b9161301639d3")


def test_sanitized_copy_drops_author_and_location(tmp_path):
    source, dest = tmp_path / "a.xlsx", tmp_path / "b.xlsx"
    with ZipFile(source, "w") as z:
        z.writestr(
            "xl/workbook.xml",
            '<workbook><mc:AlternateContent x="1"><mc:Choice Requires="x15">'
            '<x15ac:absPath url="C:\\Users\\Someone\\"/></mc:Choice></mc:AlternateContent>'
            "<sheets/></workbook>",
        )
        z.writestr(
            "docProps/core.xml",
            "<cp><dc:creator>Someone</dc:creator><cp:lastModifiedBy>Someone</cp:lastModifiedBy></cp>",
        )
        z.writestr("xl/worksheets/sheet1.xml", "<sheet/>")
    operator_study.sanitize(source, dest)
    with ZipFile(dest) as z:
        text = b"".join(z.read(n) for n in z.namelist())
    assert b"Someone" not in text and b"absPath" not in text and b"<sheets/>" in text


def _calc_available():
    if shutil.which("soffice") is None and shutil.which("libreoffice") is None:
        return False
    return importlib.util.find_spec("uno") is not None


@pytest.mark.skipif(os.environ.get("MISCELL_TEST_EXCEL") != "1", reason="desktop Excel")
def test_desktop_excel_softmax_matches_numpy(tmp_path, monkeypatch):
    monkeypatch.setenv("MISCELL_SPREADSHEET", "excel")
    _spreadsheet_matches_numpy(tmp_path, "Excel")


@pytest.mark.skipif(not _calc_available(), reason="LibreOffice with its Python bridge")
def test_libreoffice_calc_softmax_matches_numpy(tmp_path, monkeypatch):
    monkeypatch.setenv("MISCELL_SPREADSHEET", "calc")
    _spreadsheet_matches_numpy(tmp_path, "LibreOffice Calc")


def test_spreadsheet_choice_defaults_to_excel(monkeypatch):
    from miscell import engine

    monkeypatch.delenv("MISCELL_SPREADSHEET", raising=False)
    assert engine.spreadsheet() == "excel"
    monkeypatch.setenv("MISCELL_SPREADSHEET", " Calc ")
    assert engine.spreadsheet() == "calc"
    monkeypatch.setenv("MISCELL_SPREADSHEET", "numbers")
    with pytest.raises(ValueError):
        engine.spreadsheet()


def _spreadsheet_matches_numpy(tmp_path, name):
    rng = np.random.default_rng(20)
    x = rng.uniform(-1, 1, (160, 128))
    y = rng.integers(0, 4, len(x))
    dest = tmp_path / "Miscell.xlsx"
    trained, log = operators.train(x, y, dest, seed=5, epochs=3, rate=0.1, power=0.5)
    assert log["engine"] == name
    reference, losses = operators.rehearse(x, y, seed=5, epochs=3, rate=0.1, power=0.5)
    assert log["parameters"] == operators.PARAMETERS == 4260
    assert log["updates"] == 3 * log["batches"]
    assert max(log["max_abs_difference"].values()) < 1e-12
    np.testing.assert_allclose(trained.w, reference.w, atol=1e-12, rtol=0)
    np.testing.assert_allclose(trained.v, reference.v, atol=1e-12, rtol=0)
    np.testing.assert_allclose(log["loss"], losses, atol=1e-12, rtol=0)
    saved, live, _ = operators.read_workbook(dest, 3)
    assert np.array_equal(saved.w, trained.w) and np.array_equal(saved.v, trained.v)
    np.testing.assert_allclose(live.sum(axis=1), 1, atol=1e-12)


@pytest.mark.skipif(not (CHECKPOINT / "model.json").exists(), reason="no operator checkpoint")
def test_operator_checkpoint_matches_its_record():
    results = json.loads((CHECKPOINT / "results.json").read_text(encoding="utf-8"))
    model = CHECKPOINT / "model.json"
    net, cut = operators.load(model)
    assert pretrain.digest(model) == results["model_sha256"] == results["frozen"]["model_sha256"]
    assert pretrain.digest(CHECKPOINT / "Miscell.xlsx") == results["workbook_sha256"]
    assert cut == results["frozen"]["threshold"] == results["evaluation"]["threshold"]
    saved, _, _ = operators.read_workbook(CHECKPOINT / "Miscell.xlsx")
    assert np.array_equal(saved.w, net.w) and np.array_equal(saved.v, net.v)
    with ZipFile(CHECKPOINT / "Miscell.xlsx") as z:
        assert b"absPath" not in z.read("xl/workbook.xml")
        assert b"<dc:creator>" not in z.read("docProps/core.xml")
    for name, expected in results["evaluation"]["examples"].items():
        path = ROOT / "examples" / name
        book = pipeline.read_book(path if path.exists() else ROOT / "miscell/assets" / name)
        found = review(book, net, cut)
        assert {f"{s}!{a}": f["proposed_formula"] for (s, a), f in found.items()} == expected
