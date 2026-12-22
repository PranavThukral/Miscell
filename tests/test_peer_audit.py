import json
import math
from pathlib import Path
from zipfile import ZipFile

import pytest

from miscell import cohort, peer_audit
from miscell.formulas import col_letters
from miscell.xlsx import read_book

ROWS = 20
WRONG = "E"


def test_packaged_peer_model_matches_frozen_study():
    path = Path("checkpoints/cohort/model.json")
    assert peer_audit.MODEL.read_bytes() == path.read_bytes()


def package(path, cells, names=()):
    """A minimal workbook with formulas and saved results, as desktop Excel stores them."""
    rows = {}
    for (r, c), (formula, value) in sorted(cells.items()):
        f = f"<f>{formula}</f>" if formula else ""
        v = "" if value is None else f"<v>{value!r}</v>"
        rows.setdefault(r, []).append(f'<c r="{col_letters(c)}{r}">{f}{v}</c>')
    data = "".join(f'<row r="{r}">{"".join(cs)}</row>' for r, cs in rows.items())
    main = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    defined = "".join(f'<definedName name="{n}">{ref}</definedName>' for n, ref in names)
    parts = {
        "[Content_Types].xml": (
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            "</Types>"
        ),
        "_rels/.rels": (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>"
        ),
        "xl/workbook.xml": (
            f'<workbook {main} xmlns:r="{rel}"><sheets>'
            '<sheet name="Data" sheetId="1" r:id="rId1"/></sheets>'
            f"{f'<definedNames>{defined}</definedNames>' if defined else ''}</workbook>"
        ),
        "xl/_rels/workbook.xml.rels": (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/>'
            f'<Relationship Id="rId2" Type="{rel}/styles" Target="styles.xml"/>'
            "</Relationships>"
        ),
        "xl/styles.xml": (
            f'<styleSheet {main}><fonts count="1"><font/></fonts>'
            '<fills count="2"><fill><patternFill patternType="none"/></fill>'
            '<fill><patternFill patternType="gray125"/></fill></fills>'
            '<borders count="1"><border/></borders>'
            '<cellStyleXfs count="1"><xf/></cellStyleXfs>'
            '<cellXfs count="1"><xf xfId="0"/></cellXfs>'
            '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
            "</styleSheet>"
        ),
        "xl/worksheets/sheet1.xml": f"<worksheet {main}><sheetData>{data}</sheetData></worksheet>",
    }
    with ZipFile(path, "w") as z:
        for name, text in parts.items():
            z.writestr(name, '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' + text)
    return path


def solution(path, *, top=3, left=1, wrong=False, cached=True):
    """One author's table of seven columns. Inputs first, then a chain of formulas."""
    steps = {"C": "A*B", "D": "B+C", "E": "D*A", "F": "E-C", "G": "F*B"}
    if wrong:
        steps[WRONG] = "D+A"
    letter = {k: col_letters(left + n) for n, k in enumerate("ABCDEFG")}
    cells = {}
    for n in range(ROWS):
        r = top + n
        x = n / (ROWS - 1)
        v = {"A": x, "B": 2 + math.sin(6 * x)}
        for k, (a, op, b) in steps.items():
            v[k] = {"*": v[a] * v[b], "+": v[a] + v[b], "-": v[a] - v[b]}[op]
            cells[r, k] = (f"{letter[a]}{r}{op}{letter[b]}{r}", v[k] if cached else None)
        cells[r, "A"], cells[r, "B"] = (None, v["A"]), (None, v["B"])
    return package(path, {(r, left + "ABCDEFG".index(k)): c for (r, k), c in cells.items()})


@pytest.fixture
def cohort_dir(tmp_path):
    peers = tmp_path / "peers"
    peers.mkdir()
    for i, (top, left) in enumerate([(3, 1), (4, 2), (5, 1), (2, 3), (6, 2)]):
        solution(peers / f"student-{i}.xlsx", top=top, left=left)
    (peers / "duplicate.xlsx").write_bytes((peers / "student-0.xlsx").read_bytes())
    (peers / "broken.xlsx").write_bytes(b"not a workbook")
    (peers / "notes.txt").write_text("ignored")
    target = solution(tmp_path / "target.xlsx", top=8, left=2, wrong=True)
    return target, peers


def test_peer_audit_flags_the_wrong_run_and_preserves_the_source(cohort_dir, tmp_path):
    target, peers = cohort_dir
    before = target.read_bytes()
    out = tmp_path / "out"
    result = peer_audit.peer_audit(target, peers, out)
    assert target.read_bytes() == before
    assert result["peers"] == dict(
        files=7, unreadable=1, duplicates_excluded=1, used=5, minimum=cohort.MIN_PEERS
    )
    # Columns B..H hold A..G. The operation error sits in column F of the target.
    flagged = {(f["sheet"], f["range"]) for f in result["findings"]}
    assert ("Data", "F8:F27") in flagged
    assert result["coverage"]["compared_series"] >= 1
    report = json.loads((out / "target.peers.json").read_text())
    assert report == json.loads(json.dumps(result))
    text = (out / "target.peers.json").read_text()
    for name in ("student-", "duplicate.xlsx", "broken", peers.name + "\\", str(peers)):
        assert name not in text
    marked = out / "target.peers.xlsx"
    assert read_book(marked) == read_book(target)
    assert peer_audit.read_numbers(marked) == peer_audit.read_numbers(target)
    with ZipFile(marked) as z:
        styles = z.read("xl/styles.xml").decode()
        sheet = z.read("xl/worksheets/sheet1.xml").decode()
    assert "FFFFC857" in styles
    assert '<c r="F8" s="1">' in sheet or 'r="F8" s="1"' in sheet
    with pytest.raises(FileExistsError):
        peer_audit.peer_audit(target, peers, out)


def test_clean_target_is_not_flagged(cohort_dir, tmp_path):
    _, peers = cohort_dir
    clean = solution(tmp_path / "clean.xlsx", top=8, left=2)
    result = peer_audit.peer_audit(clean, peers, tmp_path / "out")
    assert result["findings"] == [] and result["flagged_cells"] == 0
    assert result["coverage"]["compared_series"] >= 1


def test_absence_of_coverage_is_explicit(tmp_path):
    peers = tmp_path / "peers"
    peers.mkdir()
    solution(peers / "one.xlsx")
    target = solution(tmp_path / "target.xlsx", wrong=True, cached=False)
    result = peer_audit.peer_audit(target, peers, tmp_path / "out")
    cover = result["coverage"]
    assert result["findings"] == [] and cover["compared_series"] == 0
    assert cover["formulas_without_saved_number"] == 5 * ROWS
    assert "Fewer than 3" in cover["note"]
    assert {s["range"] for s in cover["not_compared"]} == {"A3:A22", "B3:B22"}


def test_peer_output_must_stay_outside_the_peer_folder(cohort_dir):
    target, peers = cohort_dir
    with pytest.raises(ValueError, match="outside"):
        peer_audit.peer_audit(target, peers, peers / "out")
    assert not (peers / "out").exists()


def test_peer_count_is_bounded(tmp_path, monkeypatch):
    peers = tmp_path / "peers"
    peers.mkdir()
    for i in range(3):
        solution(peers / f"{i}.xlsx", top=3 + i)
    monkeypatch.setattr(peer_audit, "MAX_PEERS", 2)
    with pytest.raises(ValueError, match="More than 2"):
        peer_audit.peer_audit(solution(tmp_path / "t.xlsx"), peers, tmp_path / "out")


def test_numbers_are_read_from_typed_cells_and_defined_names(tmp_path):
    path = package(
        tmp_path / "n.xlsx",
        {(1, 1): (None, 1.5), (1, 2): ("A1*2", 3.0)},
        names=[("Rate", "Data!$A$1"), ("Bad", "")],
    )
    with ZipFile(path) as z:
        sheet = z.read("xl/worksheets/sheet1.xml")
    text_cell = sheet.replace(b"</row>", b'<c r="C1" t="s"><v>0</v></c></row>')
    with ZipFile(path) as z:
        items = {n: z.read(n) for n in z.namelist()}
    items["xl/worksheets/sheet1.xml"] = text_cell
    with ZipFile(path, "w") as z:
        for n, data in items.items():
            z.writestr(n, data)
    numbers, names = peer_audit.read_numbers(path)
    assert numbers == {("Data", "A1"): 1.5, ("Data", "B1"): 3.0}
    assert names == {"Rate": "Data!$A$1"}


def test_cli_peers_command_and_default_audit_unchanged(cohort_dir, tmp_path, monkeypatch, capsys):
    from miscell import cli

    target, peers = cohort_dir
    out = tmp_path / "cli"
    monkeypatch.setattr(
        "sys.argv", ["miscell", "peers", str(target), "--peers", str(peers), "--out", str(out)]
    )
    cli.main()
    printed = capsys.readouterr().out
    assert "5/7 peer files used" in printed and "Data!F8:F27" in printed
    assert "student" not in printed
    assert (out / "target.peers.xlsx").exists() and not (out / "target.review.xlsx").exists()
    monkeypatch.setattr("sys.argv", ["miscell", "audit", "--help"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "--peers" not in capsys.readouterr().out
