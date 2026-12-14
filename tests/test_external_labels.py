import gzip
import hashlib
import io
import json
import shutil
import zipfile

import pytest

from tools import external_labels as ext
from tools.external_labels import (
    Download,
    External,
    attachment,
    blocks,
    coordinate,
    deep_scan,
    expand,
    formula_cells,
    kind,
    members,
    merge_versions,
    numbered,
    properties,
    worksheets,
)

DOWNLOADED = all(
    (ext.OUT / "downloads" / corpus / d.name).exists()
    for corpus, files in ext.SOURCES.items()
    for d in files
)
DECODER = (ext.RESEARCH / "xlsx.mjs").exists() and shutil.which("node") is not None


def test_expand_ranges():
    assert expand("B13:O13; B25:O25")[0][:2] == ["B13", "C13"]
    assert len(expand("B13:O13; B25:O25; B37:O37")[0]) == 42
    assert expand("G33; I34") == (["G33", "I34"], True)
    assert expand("C10:E14; H10:J14; etc.") == (expand("C10:E14; H10:J14")[0], False)
    assert expand("$B$2:B3")[0] == ["B2", "B3"]
    assert expand("AA5:AA6")[0] == ["AA5", "AA6"]
    for bad in ("B13:O13; C13", "Sheet1!A1", "A1:B2:C3", "A1:Z9999"):
        with pytest.raises(ValueError):
            expand(bad)


def test_worksheets_resolve_spaces_and_lists():
    names = ["Sheet1", "Hotlist - Identified ", "4-16", "4-15"]
    assert worksheets("Sheet1", names) == ["Sheet1"]
    assert worksheets("Hotlist - Identified ", names) == ["Hotlist - Identified "]
    assert worksheets("4-16, 4-15", names) == ["4-16", "4-15"]
    with pytest.raises(ValueError):
        worksheets("Missing", names)


def test_properties_and_coordinates():
    text = "\n".join(
        [
            "# notation: worksheet!column!row",
            r"EXCEL_SHEET=..\\..\\spreadsheets\\WS1011\\Student003_2FAULTS_FAULTVERSION4.xls",
            "FAULTY_CELLS_1=2!B!10",
            "FAULT_TYPE_1=",
            "FAULTY_CELLS_2=0!AE!7",
            "INCORRECT_OUTCELL_EXPECTED_VALUE_1=6.16",
        ]
    )
    props = properties(text)
    assert ext._parts(props["EXCEL_SHEET"])[-2:] == [
        "WS1011",
        "Student003_2FAULTS_FAULTVERSION4.xls",
    ]
    cells = [coordinate(v, ["A", "B", "C"]) for _, v in numbered(props, "FAULTY_CELLS")]
    assert cells == [("C", "B10"), ("A", "AE7")]
    with pytest.raises(ValueError):
        coordinate("3!B!10", ["A", "B", "C"])
    with pytest.raises(ValueError):
        numbered({"FAULTY_CELLS_1": "0!A!1", "FAULTY_CELLS_3": "0!A!2"}, "FAULTY_CELLS")
    with pytest.raises(ValueError):
        properties("no separator here")


def test_kind_uses_benchmark_categories():
    assert kind("=SUM(A1:A3)") == "formula"
    assert kind(60, "=B2*C2") == "missing"
    assert kind(60, 61) == "value"
    assert kind(60, formula_expected=True) == "missing"
    assert kind("Total") == kind(True) == "text"
    assert kind(None) == "blank"


def test_blocks_join_edge_neighbors_only():
    cells = [("S", "A1"), ("S", "A2"), ("S", "B2"), ("S", "D4"), ("S", "E5"), ("T", "A3")]
    assert blocks(cells) == [
        [("S", "A1"), ("S", "A2"), ("S", "B2")],
        [("S", "D4")],
        [("S", "E5")],
        [("T", "A3")],
    ]


def version(name, number, book, faulty):
    item = External(
        name=name,
        corpus="info1",
        group="info1/WS/Student001",
        book=book,
        sheets=set(),
        errors={},
        serious=set(),
        incidents=[],
        corrected=None,
        member=name,
        sha256="",
        attrs={"version": number, "declared_faults": 1, "expected": {}},
    )
    ext._label(item, faulty)
    return item


def test_merge_versions_inherits_identical_cells_and_finds_repairs():
    faulty = {("S", f"A{r}"): f"=B{r}*2" for r in (1, 2, 3)}
    repaired = {("S", f"A{r}"): f"=B{r}*3" for r in (1, 2, 3)}
    shared = {("S", "C1"): "=SUM(A1:A3)"}
    v1 = version("v1", 1, faulty | shared, list(faulty))
    v2 = version("v2", 2, repaired | shared, [("S", "C1")])
    (item,) = merge_versions({"v1": v1, "v2": v2}).values()
    assert item.attrs["kept_version"] == "v1"
    assert (item.attrs["own_labels"], item.attrs["inherited_labels"]) == (3, 1)
    assert set(item.errors) == set(faulty) | set(shared)
    assert item.fixes == repaired
    assert [len(i.cells) for i in item.incidents] == [3, 1]


def test_members_rejects_unsafe_archives(tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("dir/book.xls", b"x")
    assert members(good) == {"dir/book.xls": b"x"}
    for name in ("../evil.xls", "/abs.xls", "C:/drive.xls"):
        bad = tmp_path / "bad.zip"
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr(name, b"x")
        with pytest.raises(ValueError):
            members(bad)


def test_fetch_verifies_size_and_checksum(tmp_path, monkeypatch):
    payload = b"spreadsheet archive"
    url = "https://example.invalid/a.zip"
    good = Download("a.zip", url, len(payload), hashlib.sha256(payload).hexdigest())

    def opener(req, timeout):
        return io.BytesIO(payload)

    monkeypatch.setattr(ext, "SOURCES", {"demo": (good,)})
    rows = ext.fetch(tmp_path, ("demo",), opener)
    assert (tmp_path / "downloads" / "demo" / "a.zip").read_bytes() == payload
    assert rows[0]["sha256"] == good.sha256
    assert json.loads((tmp_path / "fetch.json").read_text())["files"] == rows

    bad = Download("b.zip", url, len(payload), "0" * 64)
    monkeypatch.setattr(ext, "SOURCES", {"demo": (bad,)})
    with pytest.raises(ValueError):
        ext.fetch(tmp_path, ("demo",), opener)
    assert not list((tmp_path / "downloads" / "demo").glob("b.zip*"))


def test_attachment_names_match_across_corpora():
    assert attachment("Enron Errors Corpus/2/1_Southpoint Gas Model.xls") == "southpoint gas model"
    assert attachment("enron/bill_williams__1__Southpoint Gas Model.xlsx") == "southpoint gas model"
    assert attachment("3/2-BMSPT051.xls") == attachment("enron/a__9__BMSPT051.xlsx")
    assert attachment("Huber - Existing & Proposed Deals.xls") == attachment(
        "enron/m__1__Huber - Existing _ Proposed Deals.xlsx"
    )


def test_deep_scan_counts_verbatim_formulas(tmp_path):
    cache = tmp_path / "cache"
    rows = []
    books = {
        "copy": [["Other", "A1", "=B1*2"], ["Other", "A2", "=B2*2"], ["Other", "B1", 4]],
        "unrelated": [["S", "A1", "=B1*3"]],
    }
    for name, cells in books.items():
        path = f"books/{name}.json.gz"
        (cache / "books").mkdir(parents=True, exist_ok=True)
        with gzip.open(cache / path, "wt", encoding="utf-8") as f:
            json.dump({"sheets": ["S"], "cells": cells}, f)
        rows.append({"id": name, "source": f"pool/{name}", "path": path})
    target = formula_cells({("S", "A1"): "=B1*2", ("S", "A2"): "=B2*2", ("S", "A3"): "=B3*2"})
    result = deep_scan({"external": target}, rows, cache, workers=1)["external"]
    assert result["top"][0] == {"source": "pool/copy", "shared": 2, "share": 0.667}
    assert result["books_over_half"] == 1


@pytest.mark.skipif(not (DOWNLOADED and DECODER), reason="needs fetched corpora and node")
def test_enron_errors_labels_and_pairs():
    items, meta = ext.read_enron()
    assert meta["overview_rows"] == 36
    assert meta["skipped"] == [{"error": 21, "reason": "faulty workbook not in the corpus"}]
    assert (len(items), sum(len(i.incidents) for i in items.values())) == (29, 35)
    item = items["enron-errors/23"]
    assert item.book["EGS EXP", "W12"] == "=SUM(C12:M12)"
    assert item.fixes["EGS EXP", "W12"] == "=SUM(C12:V12)"
    for item in items.values():
        for inc in item.incidents:
            if inc.attrs["change"] in ("Fixed", "Inserted") and inc.attrs["changed_in_corrected"]:
                assert all(item.fixes[k] != item.book.get(k) for k in inc.cells)
    graz = meta["graz"]
    assert len(graz) == 26 and sum(bool(v["only_graz"]) for v in graz.values()) == 1
    assert len(items["enron-errors/24"].incidents[0].cells) == 135


@pytest.mark.skipif(not (DOWNLOADED and DECODER), reason="needs fetched corpora and node")
def test_info1_versions_and_merge():
    versions, meta = ext.read_info1(merge=False)
    assert meta["versions"] == len(versions) == 115 and len(meta["skipped"]) == 4
    merged = merge_versions(versions)
    assert len(merged) == len({v.group for v in versions.values()}) == 80
    for item in merged.values():
        own = versions[item.attrs["kept_version"]]
        assert set(own.errors) <= set(item.errors)
        assert set(item.errors.values()) <= {"formula", "missing", "blank"}
        assert all(item.fixes[k] != item.book.get(k) for k in item.fixes)
