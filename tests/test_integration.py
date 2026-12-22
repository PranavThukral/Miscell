import json
import os
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from openpyxl import load_workbook

from miscell import engine
from miscell.corpus import demo_books
from miscell.features import FEATURE_NAMES, extract
from miscell.pipeline import audit, groups, predict, run
from miscell.xlsx import highlight, read_book

CAMPUS = engine.ASSETS / "Campus.xlsx"


@pytest.mark.parametrize("name,width", [("context-89", 89), ("patterns-101", 101)])
def test_presentation_workbook_matches_exported_checkpoint(name, width):
    from miscell.pipeline import load_auditor

    root = Path(__file__).resolve().parents[1]
    folder = root / "checkpoints" / name
    record = json.loads((folder / "results.json").read_text())
    net, cut, _ = load_auditor(root / record["model"])
    assert cut == record["threshold"]
    if name == "patterns-101":
        for key, path in (
            ("model", root / record["model"]),
            ("parent", engine.ASSETS / "context-model.json"),
        ):
            digest = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            assert digest == record[f"{key}_sha256_lf"]
    saved, _, _ = engine._read_excel(root / record["workbook"], width, 32, 32, 1)
    np.testing.assert_array_equal(saved.w, net.w)
    np.testing.assert_array_equal(saved.v, net.v)
    assert sum(r["training"]["updates"] for r in record["rounds"]) == record["updates_all_rounds"]
    with ZipFile(root / record["workbook"]) as wb:
        assert b"absPath" not in wb.read("xl/workbook.xml")
        assert b"lastModifiedBy" not in wb.read("docProps/core.xml")


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], ["G11", "D9", "E14"]),
        (["--model", str(engine.ASSETS / "context-model.json")], ["G11", "D9"]),
        (["--profile", "graph"], ["G11", "D9"]),
    ],
)
def test_audit_works_in_a_fresh_checkout(tmp_path, monkeypatch, options, expected):
    from miscell.cli import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["miscell", "audit", str(CAMPUS), *options])
    main()
    out = tmp_path / "outputs/audit"
    report = json.loads((out / "Campus.json").read_text())
    assert [r["address"] for r in report["findings"]] == expected
    assert read_book(out / "Campus.review.xlsx") == read_book(CAMPUS)


def test_selective_extraction_keeps_full_context():
    b = read_book(CAMPUS)
    cells = {("Orders", "E14"), ("Orders", "D9"), ("Orders", "G11"), ("Orders", "C5")}
    full = extract(b)
    assert extract(b, keys=cells) == {k: full[k] for k in cells if k in full}
    assert extract(b, keys=set()) == {}


def test_template_matches_extractor():
    schema = json.loads((engine.ASSETS / "schema.json").read_text())
    assert schema["features"] == list(FEATURE_NAMES)
    b = load_workbook(engine.ASSETS / "template.xlsx", read_only=True)
    try:
        assert tuple(c.value for c in b["Batch"][4][3:]) == FEATURE_NAMES
        assert "SUMPRODUCT" in b["Forward"]["C5"].value
        assert "Gradients!" in b["Next"]["B5"].value
        assert "Batch!" in b["Next"]["B5"].value
    finally:
        b.close()


def test_independent_gradients():
    rng = np.random.default_rng(73)
    x = rng.normal(size=(11, 4))
    y = np.arange(11) % 2
    model = engine.initial(4, 5, rng)
    old = engine.Network(model.w.copy(), model.v.copy())
    model.step(x, y, 1.0)

    def loss():
        z = old.forward(x)[1]
        return np.mean(np.logaddexp(0, z) - y * z)

    eps = 1e-5
    for base, new in [(old.w, model.w), (old.v, model.v)]:
        for i in np.ndindex(base.shape):
            value = base[i]
            base[i] = value + eps
            pos = loss()
            base[i] = value - eps
            neg = loss()
            base[i] = value
            assert value - new[i] == pytest.approx((pos - neg) / (2 * eps), abs=1e-8)


def test_family_disjoint_and_deduplicated():
    books = demo_books()
    books["payroll_copy"] = demo_books(seed=99)["payroll"]
    splits = groups(books, 17)
    assert groups(dict(reversed(list(books.items()))), 17) == splits
    all_groups = [group for part in splits.values() for group in part.values()]
    assert len(all_groups) == 15
    assert ["payroll", "payroll_copy"] in all_groups
    assert sum(map(len, all_groups)) == len(books)
    with pytest.raises(ValueError):
        groups({"one": books["payroll"]}, 17)


def test_highlight_roundtrip_preserves_formulas_and_non_sheet_parts(tmp_path):
    marked = tmp_path / "check.xlsx"
    original = read_book(CAMPUS)
    keys = [("Orders", "G11"), ("Orders", "E14"), ("Retail prices", "B4")]
    highlight(CAMPUS, marked, keys)
    assert read_book(marked) == original
    assert original["Orders", "G11"] == "=D11-E11+F11"
    with ZipFile(CAMPUS) as before, ZipFile(marked) as after:
        assert set(before.namelist()) == set(after.namelist())
        for path in before.namelist():
            if path != "xl/styles.xml" and not path.startswith("xl/worksheets/"):
                assert before.read(path) == after.read(path)
    book = load_workbook(marked)
    for s, a in keys:
        assert book[s][a].fill.fgColor.rgb == "FFFFC857"
    assert book["Orders"]["E15"].fill.fgColor.rgb != "FFFFC857"
    book.close()
    with pytest.raises(FileExistsError):
        highlight(CAMPUS, marked, keys)


def test_audit_file_roundtrip(tmp_path):
    # Force all scores to 0.5 to verify the boundary and file I/O independent of training.
    net = engine.Network(np.zeros((1, len(FEATURE_NAMES) + 1)), np.zeros(2))
    path = tmp_path / "model.json"
    engine.dump(path, net.export(FEATURE_NAMES, 0.5))
    result = audit(CAMPUS, path, tmp_path)
    assert result["scored"] == len(result["findings"]) > 0
    assert read_book(tmp_path / "Campus.review.xlsx") == read_book(CAMPUS)
    assert json.loads((tmp_path / "Campus.json").read_text())["threshold"] == 0.5
    with pytest.raises(ValueError):
        engine.Network.load(path, ["incompatible"])


def test_missing_data_and_bad_archives(tmp_path):
    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        read_book(bad)
    with pytest.raises(ValueError):
        engine.make_batches(np.ones((10, 3)), np.ones(10), 32, np.random.default_rng())
    rows = extract({("Data", "A1"): '=INDIRECT("B1")'})
    model = engine.initial(len(FEATURE_NAMES), 4, np.random.default_rng())
    assert predict(rows, model) == {("Data", "A1"): None}


@pytest.mark.skipif(
    os.environ.get("MISCELL_TEST_EXCEL") != "1", reason="opt-in local Excel integration"
)
def test_real_excel_replay(tmp_path):
    out = tmp_path / "demo"
    report = run(None, out)
    model, threshold = engine.Network.load(out / "model.json", FEATURE_NAMES)
    log = report["training"]
    assert max(log["max_abs_difference"].values()) < 1e-8
    assert log["loss"][-1] < log["loss"][0]
    assert log["parameters"] == model.w.size + model.v.size
    assert report["validation"]["threshold"] == threshold == report["test"]["threshold"]
    assert report["test"]["counts"]["fault_trials"] > 0

    result = audit(CAMPUS, out / "model.json", out)
    flagged = {(i["sheet"], i["address"]) for i in result["findings"]}
    assert flagged == {("Orders", a) for a in ("D9", "G11", "E14")}
    clean = read_book(CAMPUS)
    clean["Orders", "D9"] = "=C9*'Retail prices'!C9"
    clean["Orders", "E14"] = "=C14*'Unit costs'!C14"
    clean["Orders", "G11"] = "=D11-E11-F11"
    assert max(predict(extract(clean), model).values()) < threshold
