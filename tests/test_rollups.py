import json
from pathlib import Path

import pytest
from openpyxl import Workbook

from miscell import cli, rollups, xlsx


def book():
    cells = {}
    for r in range(2, 7):
        for col in "BCD":
            for region in ("First", "Last", "Other site"):
                cells[region, f"{col}{r}"] = r
            k = f"{col}{r}"
            source = "First" if col == "C" else "Last"
            cells["Group", k] = f"=First!{k}+{source}!{k}+'Other site'!{k}"
    return cells


def test_multisheet_and_unsupported_sums():
    b = book()
    allowed, found = rollups.review(b)
    assert len(allowed) == 15
    assert set(found) == {("Group", f"C{r}") for r in range(2, 7)}
    for i, formula in enumerate(
        [
            "=First!B2",
            "=First!B2+First!B3",
            "=First!B2*2+Last!B2",
            "=Missing!B2+Last!B2",
            "=First!B2-Last!B2",
            "=SUM(First!B2:B3,Last!B2)",
        ],
        1,
    ):
        b["Group", f"J{i}"] = formula
    assert set(rollups.candidates(b)) == allowed


def test_single_pointer_runs_are_excluded():
    b = {("In", f"{c}{r}"): r for c in "BCDF" for r in range(1, 20)}
    for c in "BCD":
        for r in range(1, 20):
            src = "F" if c == "C" else c
            b["Out", f"{c}{r}"] = f"=In!{src}{r}"
    assert rollups.review(b) == (set(), {})


def test_link_option_catches_repeated_shift_even_when_there_are_no_totals(tmp_path, monkeypatch):
    w = Workbook()
    data = w.active
    data.title = "Data"
    report = w.create_sheet("Report")
    for r in range(2, 8):
        for c in "BCDE":
            data[f"{c}{r}"] = r * ord(c)
            col = "D" if c == "C" else c
            report[f"{c}{r}"] = f"=Data!{col}{r}"
    source = tmp_path / "Links.xlsx"
    w.save(source)
    assert not rollups.audit(source, tmp_path / "default")["findings"]
    out = tmp_path / "with-links"
    monkeypatch.setattr(
        "sys.argv", ["miscell", "rollups", str(source), "--include-links", "--out", str(out)]
    )
    cli.main()
    result = json.loads((out / "Links.rollups.json").read_bytes())
    assert result["eligible"] == result["sum_flags"] == 0
    assert result["flagged"] == result["link_flags"] == 6
    assert {i["address"] for i in result["findings"]} == {f"C{r}" for r in range(2, 8)}
    assert all(i["checks"] == ["link"] for i in result["findings"])
    assert xlsx.read_book(out / "Links.rollups.xlsx") == xlsx.read_book(source)


def test_cli_writes_separate_report_and_unchanged_formulas(tmp_path, monkeypatch, capsys):
    source = tmp_path / "Totals.xlsx"
    w = Workbook()
    w.remove(w.active)
    for (sheet, addr), value in book().items():
        if sheet not in w.sheetnames:
            w.create_sheet(sheet)
        w[sheet][addr] = value
    w.save(source)
    before = source.read_bytes()
    out = tmp_path / "review"
    monkeypatch.setattr("sys.argv", ["miscell", "rollups", str(source), "--out", str(out)])
    cli.main()
    assert "5 flagged cells" in capsys.readouterr().out
    result = json.loads((out / "Totals.rollups.json").read_bytes())
    assert result["flagged"] == 5 and result["eligible"] == 15
    assert xlsx.read_book(out / "Totals.rollups.xlsx") == book()
    assert source.read_bytes() == before
    with pytest.raises(FileExistsError):
        rollups.audit(Path(source), out)
