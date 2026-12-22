import base64
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest
from openpyxl import Workbook

from miscell import bulk
from miscell.corpus import fingerprint
from miscell.engine import ASSETS

ROOT = Path(__file__).resolve().parents[1]
PARSER = ROOT / "outputs" / "research" / "xlsx.mjs"
pytestmark = pytest.mark.skipif(
    not PARSER.exists() or shutil.which("node") is None, reason="needs node and pinned SheetJS"
)


def save(path, cells, creator="a", sheet="Data"):
    wb = Workbook()
    ws = wb.active
    ws.title = sheet
    for addr, v in cells.items():
        ws[addr] = v
    wb.properties.creator = creator
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


LEDGER = {"A1": "Qty", "A2": 3, "A3": 4.5, "B2": "=A2*2", "B3": "=A3*2", "B4": "=SUM(B2:B3)"}


def test_training_sources_reserve_euses_and_dedup_original_ids():
    paths = [
        "sheetpedia/fuse/fuse_123.xlsx",
        "fuse/12/123.xls",
        "enron/123.xlsx",
        "euses/financial/budget.xls",
        "sheetpedia/fuse/fuse_abc.xlsx",
    ]
    kept, excluded = bulk.training_sources([(name, Path(name)) for name in paths])
    assert [r for r, _ in kept] == [paths[1], paths[2], paths[4]]
    assert excluded == {"shared_fuse_id": 1, "reserved_euses": 1}


@pytest.fixture
def corpus(tmp_path):
    src = tmp_path / "source"
    save(src / "one" / "ledger.xlsx", LEDGER)
    shutil.copy(src / "one" / "ledger.xlsx", src / "one" / "copy.xlsx")
    save(src / "two" / "resaved.xlsx", LEDGER, creator="someone else")
    save(src / "two" / "shifted.xlsx", {**LEDGER, "A2": 7, "A3": 8})
    save(src / "two" / "nested" / "plain.xlsx", {"A1": 1, "A2": "text"})
    save(src / "two" / "wide.xlsx", {f"A{i}": f"=B{i}+1" for i in range(1, 80)})
    (src / "two" / "broken.xlsx").write_bytes(b"PK\x03\x04" + b"\x00" * 200)
    (src / "two" / "page.xls").write_text("<html><table><tr><td>=1+1</td></tr></table></html>")
    (src / "two" / "empty.xlsx").write_bytes(b"")
    (src / "two" / "notes.txt").write_text("ignored")
    return src


def run(src, out, **kw):
    return bulk.run(src, out, parser=PARSER, workers=2, max_cells=60, progress=False, **kw)


def test_import_dedup_skips_and_resume(corpus, tmp_path):
    out = tmp_path / "cache"
    s = run(corpus, out)
    assert s["files"] == 9
    assert s["status"] == {
        "empty": 1,
        "error": 1,
        "no_formulas": 1,
        "not_spreadsheet": 1,
        "ok": 4,
        "too_many_cells": 1,
    }
    assert (s["raw_duplicates"], s["content_duplicates"]) == (1, 1)
    assert (s["workbooks"], s["layouts"], s["layouts_shared"]) == (2, 1, 1)

    rows = bulk.records(out)
    assert [set(r) for r in rows] == [{"id", "source", "layout", "path", "formulas", "cells"}] * 2
    assert {r["source"] for r in rows} == {"one/copy.xlsx", "two/shifted.xlsx"}
    assert len({r["id"] for r in rows}) == 2 and rows[0]["layout"] == rows[1]["layout"]
    by_source = {r["source"]: r for r in rows}
    book = bulk.load_book(out, by_source["one/copy.xlsx"])
    assert book == {("Data", a): v for a, v in LEDGER.items()}
    assert isinstance(book["Data", "A2"], int) and isinstance(book["Data", "A3"], float)
    assert by_source["one/copy.xlsx"] | {"formulas": 3, "cells": 6} == by_source["one/copy.xlsx"]
    for r in rows:
        assert r["layout"] == fingerprint(bulk.load_book(out, r))
    assert len(list((out / "books").rglob("*.json.gz"))) == 2

    again = run(corpus, out)
    assert again["processed_this_run"] == {}
    assert bulk.records(out) == rows

    save(corpus / "three" / "new.xlsx", {"A1": 2, "B1": "=A1/4"})
    (corpus / "two" / "nested" / "plain.xlsx").unlink()
    third = run(corpus, out)
    assert third["processed_this_run"] == {"ok": 1}
    assert third["files"] == 9 and third["workbooks"] == 3 and third["layouts"] == 2
    assert third["datasets"] == {"one": 2, "three": 1, "two": 6}


def test_limits_and_retry(corpus, tmp_path):
    out = tmp_path / "cache"
    s = run(corpus, out, max_bytes=1000)
    assert s["status"]["too_large"] == 6 and s["workbooks"] == 0
    s = run(corpus, out, max_bytes=1000, timeout=0.001, retry_failed=True)
    assert s["processed_this_run"] == {"timeout": 1}


ZHANG = ROOT / "outputs" / "research" / "zhang-pinned.zip"


@pytest.mark.skipif(not ZHANG.exists(), reason="needs the pinned benchmark archive")
def test_legacy_xls_matches_benchmark_decoder(tmp_path):
    src = tmp_path / "source" / "zhang"
    picked = {}
    with ZipFile(ZHANG) as z:
        for name in sorted(z.namelist()):
            if "/Subject/" in name and name.lower().endswith(".xls") and len(picked) < 3:
                data = z.read(name)
                (src / f"{len(picked)}.xls").parent.mkdir(parents=True, exist_ok=True)
                (src / f"{len(picked)}.xls").write_bytes(data)
                picked[f"zhang/{len(picked)}.xls"] = base64.b64encode(data).decode()
    lines = subprocess.run(
        ["node", str(ASSETS / "biff.mjs"), str(PARSER)],
        input=json.dumps(list(picked.items())).encode(),
        stdout=subprocess.PIPE,
        check=True,
    ).stdout.splitlines()
    expected = {k: {(s, a): v for s, a, v in cells} for k, _, cells in map(json.loads, lines)}
    out = tmp_path / "cache"
    bulk.run(src.parent, out, parser=PARSER, workers=2, progress=False)
    rows = bulk.records(out)
    assert rows and {r["source"] for r in rows} <= set(expected)
    for r in rows:
        assert bulk.load_book(out, r) == expected[r["source"]]
        assert r["layout"] == fingerprint(expected[r["source"]])
