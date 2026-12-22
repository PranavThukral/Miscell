import base64
from pathlib import Path

import pytest

from miscell import contrast, corpus, engine, pipeline, pretrain, web
from miscell.generalize import _read
from tools.compare_scale import verify_workbook

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "checkpoints"


@pytest.mark.parametrize(
    "name, hits", [("clean-101", {"G11", "D9", "E14"}), ("contrast", {"G11", "D9"})]
)
def test_architecture_checkpoints_match_record_and_upload(name, hits, tmp_path):
    report = _read(DEST / "architecture.json")
    entry = report["runs"][name]
    model = DEST / name / "model.json"
    verify_workbook(model)
    assert pretrain.digest(model) == entry["model_sha256"]
    assert pretrain.digest(model.with_name("Miscell.xlsx")) == entry["workbook_sha256"]
    assert (
        entry["validation"]["threshold"]
        == entry["benchmark"]["threshold"]
        == _read(model)["threshold"]
    )
    assert entry["model_sha256"] == report["matched_synthetic"]["model_sha256"][name]
    source = engine.ASSETS / "Campus.xlsx"
    result = web.run_audit(source.read_bytes(), model)
    assert {item["address"] for item in result["findings"]} == hits
    review = tmp_path / "review.xlsx"
    review.write_bytes(base64.b64decode(result["review"]))
    assert pipeline.read_book(review) == pipeline.read_book(source)


def test_copied_error_exposes_the_same_inputs_as_correct_formulas(tmp_path):
    model = DEST / "clean-101/model.json"
    _, _, mode = pipeline.load_auditor(model)
    one = ROOT / "examples/OneError.xlsx"
    repeated = ROOT / "examples/RepeatedError.xlsx"
    sheet = "Channel sales"
    single = pipeline.read_book(one)
    block = pipeline.read_book(repeated)
    clean = single.copy()
    clean[sheet, "H4"] = "=F4-G4"
    assert corpus.evaluate(single, (sheet, "H8")) == 5600
    assert corpus.evaluate(block, (sheet, "H8")) == 323600
    a, b = (contrast.extract(book, extended=mode) for book in (clean, block))
    for i in range(2, 9):
        key = sheet, f"H{i}"
        assert clean[key] != block[key] and a[key].values == b[key].values
    for sample, flags in ((one, {"H4", "G8"}), (repeated, {"G8"})):
        report = pipeline.audit(sample, model, tmp_path)
        assert {row["address"] for row in report["findings"]} == flags
