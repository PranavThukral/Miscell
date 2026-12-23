import base64
import http.client
import io
import json
import os
import threading
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from miscell import engine, web
from miscell.features import FEATURE_NAMES
from miscell.xlsx import read_book

CAMPUS = engine.ASSETS / "Campus.xlsx"
DEMO = Path("outputs/demo")


@pytest.fixture
def server(tmp_path):
    # All scores are 0.5, so every supported cell is flagged without training in Excel.
    net = engine.Network(np.zeros((1, len(FEATURE_NAMES) + 1)), np.zeros(2))
    model = tmp_path / "model.json"
    engine.dump(model, net.export(FEATURE_NAMES, 0.5))
    yield from running(model)


def running(model, operator_model=None):
    s = web.make_server(model, port=0, operator_model=operator_model)
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    try:
        yield s.server_address[1]
    finally:
        s.shutdown()
        s.server_close()


def call(port, method, path, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        c.putrequest(method, path, skip_host=True)
        c.putheader("Host", host or f"127.0.0.1:{port}")
        for k, v in (headers or {}).items():
            c.putheader(k, v)
        if body is not None and "Content-Length" not in (headers or {}):
            c.putheader("Content-Length", str(len(body)))
        c.endheaders(body)
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()
    finally:
        c.close()


def post(port, path, body=None, **headers):
    headers.setdefault("Origin", f"http://127.0.0.1:{port}")
    return call(port, "POST", path, body, headers)


def upload(port, data):
    return post(port, "/audit", data, **{"Content-Type": "application/octet-stream"})


def test_packaged_models_report_coverage_and_preserve_the_workbook(tmp_path):
    from openpyxl import load_workbook

    gen = running(Path("checkpoints/clean-101/model.json"), Path("checkpoints/operator/model.json"))
    port = next(gen)
    try:
        for name, n, cells in (("OneError", 0, 0), ("RepeatedError", 1, 7)):
            source = Path(f"examples/{name}.xlsx")
            status, _, body = upload(port, source.read_bytes())
            assert status == 200
            result = json.loads(body)
            op = result["operator"]
            assert op["coverage"]["formulas"] == 7
            assert (op["coverage"]["runs"], op["coverage"]["cells"]) == (n, cells)
            assert {f["address"]: f["proposed_formula"] for f in op["findings"]} == {
                f"H{i}": f"=F{i}-G{i}" for i in range(2, 2 + cells)
            }
            dest = tmp_path / source.name
            dest.write_bytes(base64.b64decode(result["review"]))
            assert read_book(dest) == read_book(source)
            book = load_workbook(dest)
            try:
                highlighted = {
                    cell.coordinate
                    for row in book["Channel sales"]
                    for cell in row
                    if cell.fill.fgColor.rgb == "FFFFC857"
                }
                expected = {"H4", "G8"} if not n else {"G8"} | {f"H{i}" for i in range(2, 9)}
                assert highlighted == expected
            finally:
                book.close()
    finally:
        gen.close()


@pytest.mark.skipif(os.environ.get("MISCELL_TEST_BROWSER") != "1", reason="opt-in Chrome test")
def test_browser_displays_when_operator_network_could_run():
    from playwright.sync_api import sync_playwright

    gen = running(Path("checkpoints/clean-101/model.json"), Path("checkpoints/operator/model.json"))
    port = next(gen)
    try:
        with sync_playwright() as driver:
            browser = driver.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page()
            page.set_default_timeout(6500)
            page.goto(f"http://127.0.0.1:{port}/")
            page.locator("#file").set_input_files("examples/OneError.xlsx")
            page.get_by_text("signs weren't checked", exact=False).wait_for()
            assert page.locator("#findings li[data-source=operator]").count() == 0
            page.locator("#file").set_input_files("examples/RepeatedError.xlsx")
            page.get_by_text("Checked 7 cells in 1 copied run", exact=False).wait_for()
            assert page.locator("#findings li[data-source=operator]").count() == 7
            page.get_by_text("Channel sales!H2", exact=True).click()
            assert "=F2-G2" in page.locator("#findings li.on").inner_text()
            browser.close()
    finally:
        gen.close()


def test_static_pages_and_headers(server):
    status, headers, body = call(server, "GET", "/")
    assert status == 200 and b"/app.js" in body
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert call(server, "GET", "/app.js")[0] == 200
    assert b'id="profiles" hidden' in body
    assert post(server, "/audit/one", **{"X-Miscell-Profile": "cell"})[0] == 400
    assert call(server, "GET", "/", host=f"localhost:{server}")[0] == 200
    for path in ["/web.py", "/../web.py", "/%2e%2e/pipeline.py", "/app.js?x=1", "/index.html"]:
        assert call(server, "GET", path)[0] == 404


def test_showcase_profiles_are_allowlisted_and_include_the_lesson():
    gen = running(None)
    port = next(gen)
    try:
        assert b'id="profiles" hidden' not in call(port, "GET", "/")[2]
        for path in ["/learn.html", "/learn.js", *web.WORKBOOKS]:
            assert call(port, "GET", path)[0] == 200
        assert call(port, "GET", "/checkpoints/clean-101/model.json")[0] == 404
        assert post(port, "/audit/one", **{"X-Miscell-Profile": "../model.json"})[0] == 400
        for name, cutoff in [("cell", 0.4831), ("graph", 0.6137), ("operator", 0.4831)]:
            code, _, body = post(port, "/audit/repeated", **{"X-Miscell-Profile": name})
            assert code == 200
            result = json.loads(body)
            assert round(result["threshold"], 4) == cutoff
            assert ("operator" in result) == (name == "operator")
            if name == "operator":
                assert len(result["operator"]["findings"]) == 7
    finally:
        gen.close()


@pytest.mark.skipif(os.environ.get("MISCELL_TEST_BROWSER") != "1", reason="opt-in Chrome test")
def test_switch_profiles_on_same_file():
    from playwright.sync_api import sync_playwright

    gen = running(None)
    port = next(gen)
    try:
        with sync_playwright() as driver:
            browser = driver.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page()
            page.set_default_timeout(5000)
            page.goto(f"http://127.0.0.1:{port}/")
            page.locator("#repeated").click()
            page.get_by_text("1 cell to check", exact=True).wait_for()
            page.locator("#profile").select_option("operator")
            page.get_by_text("8 cells to check", exact=True).wait_for()
            assert page.locator("#findings li[data-source=operator]").count() == 7
            page.locator("#profile").select_option("graph")
            page.locator("#operator-summary").wait_for(state="hidden")
            page.locator("#findings li.on summary").click()
            page.get_by_text("cutoff of 0.6137", exact=False).first.wait_for()
            page.locator("#again").click()
            page.locator("#one").click()
            page.get_by_text("Channel sales!H4", exact=True).wait_for()
            # Clicking a note circles that cell and shows its formula.
            page.get_by_text("Channel sales!H4", exact=True).click()
            assert page.locator("#formula").inner_text() == "=F4+G4"
            assert page.locator("#grid td.flag.on").inner_text() == "4600"
            assert page.locator("#ring").get_attribute("d")
            browser.close()
    finally:
        gen.close()


def test_rejects_foreign_host_and_origin(server):
    assert call(server, "GET", "/", host="evil.example")[0] == 403
    assert call(server, "GET", "/", host=f"evil.example:{server}")[0] == 403
    assert post(server, "/audit/sample", Origin="http://evil.example")[0] == 403
    assert call(server, "POST", "/audit/sample", headers={"Content-Length": "0"})[0] == 403
    assert post(server, "/audit/sample", Origin=f"http://127.0.0.1:{server + 1}")[0] == 403


def test_upload_returns_findings_and_unchanged_highlighted_copy(server):
    status, _, body = upload(server, CAMPUS.read_bytes())
    assert status == 200
    result = json.loads(body)
    assert "source" not in result
    assert result["threshold"] == 0.5
    assert len(result["findings"]) == result["scored"] > 0
    first = result["findings"][0]
    assert {"sheet", "address", "score", "evidence", "dependents"} <= first.keys()
    review = base64.b64decode(result["review"])
    with ZipFile(io.BytesIO(review)) as archive:
        assert archive.testzip() is None


def test_highlighted_copy_preserves_book(server, tmp_path):
    result = json.loads(post(server, "/audit/sample")[2])
    marked = tmp_path / "marked.xlsx"
    marked.write_bytes(base64.b64decode(result["review"]))
    assert read_book(marked) == read_book(CAMPUS)


def test_bad_uploads(server, monkeypatch):
    status, _, body = upload(server, b"not a workbook")
    assert status == 400 and json.loads(body) == {"error": "Not an .xlsx workbook"}
    assert upload(server, b"")[0] == 400
    plain = {"Content-Type": "text/plain"}
    assert post(server, "/audit", CAMPUS.read_bytes(), **plain)[0] == 415
    big = {"Content-Type": "application/octet-stream", "Content-Length": str(web.MAX_UPLOAD + 1)}
    assert post(server, "/audit", b"", **big)[0] == 413
    # A valid zip that is not a workbook fails inside the pipeline with a generic message.
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("secret.txt", "private contents")
    status, _, body = upload(server, buffer.getvalue())
    assert status == 422 and b"private" not in body
    monkeypatch.setattr(web, "MAX_UNPACKED", 10)
    assert upload(server, CAMPUS.read_bytes())[0] == 413
    assert post(server, "/elsewhere")[0] == 404


@pytest.mark.skipif(not (DEMO / "model.json").exists(), reason="needs trained demo model")
def test_sample_matches_cli_demo_output():
    gen = running(DEMO / "model.json")
    port = next(gen)
    try:
        result = json.loads(post(port, "/audit/sample")[2])
    finally:
        gen.close()
    expected = json.loads((DEMO / "Campus.json").read_text())
    del expected["source"], result["review"], result["view"]
    assert result == expected


@pytest.mark.skipif(os.environ.get("MISCELL_TEST_BROWSER") != "1", reason="opt-in Chrome test")
@pytest.mark.parametrize(
    "model,expected",
    [
        (Path("checkpoints/clean-101/model.json"), {"E14", "G11", "D9"}),
        (engine.ASSETS / "context-model.json", {"G11", "D9"}),
        (Path("checkpoints/patterns-101/model.json"), {"G11", "D9"}),
    ],
)
def test_real_browser_review(tmp_path, model, expected):
    from openpyxl import load_workbook
    from playwright.sync_api import sync_playwright

    gen = running(model)
    port = next(gen)
    try:
        with sync_playwright() as driver:
            browser = driver.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page()
            page.set_default_timeout(6500)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{port}/")
            page.locator("#sample").click()
            page.locator("#results").wait_for()
            assert page.locator("#findings > li").count() == len(expected)
            page.locator("#file").set_input_files(
                dict(
                    name="picked.xlsx",
                    mimeType="application/octet-stream",
                    buffer=CAMPUS.read_bytes(),
                )
            )
            page.get_by_text("picked.xlsx", exact=True).wait_for()
            assert "Orders!G11" in page.locator("#findings").inner_text()
            drop = page.evaluate_handle(
                """bytes => {
                const data = new DataTransfer();
                data.items.add(new File([new Uint8Array(bytes)],'dropped.xlsx'));
                return data;
            }""",
                list(CAMPUS.read_bytes()),
            )
            page.locator("#drop").dispatch_event("drop", {"dataTransfer": drop})
            page.get_by_text("dropped.xlsx", exact=True).wait_for()
            with page.expect_download() as result:
                page.locator("#download").click()
            assert result.value.suggested_filename == "dropped.review.xlsx"
            dest = tmp_path / "copy.xlsx"
            result.value.save_as(dest)
            assert read_book(dest) == read_book(CAMPUS)
            book = load_workbook(dest)
            try:
                assert {
                    c.coordinate
                    for row in book["Orders"]
                    for c in row
                    if c.fill.fgColor.rgb == "FFFFC857"
                } == expected
            finally:
                book.close()
            assert not errors
            browser.close()
    finally:
        gen.close()
