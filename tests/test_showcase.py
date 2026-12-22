import json
import os
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
from openpyxl import load_workbook

from miscell import cli, pipeline
from miscell.showcase import MAIN, PROFILES, SAMPLES
from miscell.xlsx import read_book
from tools.package_showcase import build


def test_default_audit_ignores_stale_training_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for folder in ("real", "demo"):
        model = tmp_path / "outputs" / folder / "model.json"
        model.parent.mkdir(parents=True)
        model.write_text("invalid old checkpoint")
    monkeypatch.setattr(sys, "argv", ["miscell", "audit", str(SAMPLES["/audit/one"])])
    cli.main()
    data = json.loads((tmp_path / "outputs/audit/OneError.json").read_text())
    assert data["threshold"] == json.loads(MAIN.read_text())["threshold"]
    assert [item["address"] for item in data["findings"]] == ["H4", "G8"]
    assert "operator" not in data
    monkeypatch.setattr(sys, "argv", sys.argv + ["--model", "x", "--profile", "graph"])
    with pytest.raises(SystemExit, match="2"):
        cli.main()


def test_lesson_scores_and_indistinguishable_copy():
    sheet = "Channel sales"
    for profile, expected in [("cell", [0.9976, 0.0173]), ("graph", [0.9991, 0.0033])]:
        net, _, mode = pipeline.load_auditor(PROFILES[profile][0])
        for case, score in zip(["one", "repeated"], expected, strict=True):
            book = read_book(SAMPLES["/audit/" + case])
            rows = pipeline.extract(book, extended=mode)
            scores = pipeline.predict(rows, net)
            assert round(scores[sheet, "H4"], 4) == score
            if profile == "cell" and case == "one":
                assert round(scores[sheet, "G8"], 4) == 0.9871
                assert sorted(scores.values())[-3] < 0.4
            if profile == "cell" and case == "repeated":
                corrected = {(sheet, f"H{i}"): f"=F{i}-G{i}" for i in range(2, 9)}
                fixed = pipeline.extract(book | corrected, extended=mode)
                assert all(rows[k].values == fixed[k].values for k in corrected)


def test_practice_weight_update_matches_workbook_and_lesson():
    book = load_workbook(MAIN.with_name("Miscell.xlsx"), read_only=True, data_only=True)
    try:
        batch = book["Batch"].iter_rows(
            min_row=5, max_row=36, min_col=2, max_col=104, values_only=True
        )
        data = np.array(list(batch), dtype=float)
        assert data[0, 0] == 1
        for label, value in [(1, 0.12601876), (0, 0.12608536)]:
            net, _, _ = pipeline.load_auditor(MAIN)
            data[0, 0] = label
            net.step(data[:, 2:], data[:, 0], book["Training"]["D6"].value)
            assert round(net.w[0, 0], 8) == value
            if label == 1:
                assert abs(net.w[0, 0] - book["Next"]["B5"].value) < 1e-12
    finally:
        book.close()


def test_portable_archive_is_self_contained(tmp_path):
    archive = tmp_path / "Miscell.zip"
    build(archive)
    with ZipFile(archive) as bundle:
        members = bundle.namelist()
        assert sum(name.endswith("model.json") for name in members) == 3
        assert sum(name.endswith("Miscell.xlsx") for name in members) == 3
        assert not any("outputs/" in name for name in members)
        bundle.extractall(tmp_path)
    root = tmp_path / "Miscell"
    lesson = (root / "Start here.html").read_text("utf-8")
    assert 'href="../../' not in lesson
    assert 'src="miscell/web_assets/learn.js"' in lesson
    subprocess.run(
        [
            sys.executable,
            "-E",  # Ignore PYTHONPATH, keep dependencies installed in the user's site.
            "-c",
            """import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd()))
from miscell import web
assert pathlib.Path(web.__file__).resolve().parent == pathlib.Path.cwd() / 'miscell'
for name, (model, operator) in web.PROFILES.items():
    result = web.run_audit(web.SAMPLES['/audit/repeated'].read_bytes(), model, operator)
    assert [r['address'] for r in result['findings']] == ['G8']
    if name == 'operator':
        assert len(result['operator']['findings']) == 7
""",
        ],
        cwd=root,
        check=True,
    )


@pytest.mark.skipif(os.getenv("MISCELL_TEST_BROWSER") != "1", reason="opt-in Chrome test")
def test_offline_lesson(tmp_path):
    from playwright.sync_api import sync_playwright

    build(tmp_path / "Miscell.zip")
    with ZipFile(tmp_path / "Miscell.zip") as archive:
        archive.extractall(tmp_path)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 375, "height": 780})
        page.set_default_timeout(5000)
        page.goto((tmp_path / "Miscell/Start here.html").as_uri())
        assert page.locator("#portable").is_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator("#copied").click()
        assert "0.0173" in page.locator("#decision").inner_text()
        page.locator("#step").click()
        assert page.locator("#yes").inner_text() == "0.562"
        assert "0.63454" in page.locator("#progress").inner_text()
        page.locator("#reset").click()
        assert page.locator("#yes").inner_text() == "0.500"
        page.locator("#strict").click()
        assert "100%" in page.locator("#metrics").inner_text()
        page.locator("#none").click()
        assert "undefined" in page.locator("#metrics").inner_text()
        browser.close()
