"""The read-only sheet picture sent to the reviewer page."""

from pathlib import Path

import pytest
from openpyxl import Workbook

from miscell.showcase import MAIN, SAMPLES
from miscell.view import FLAGS, ROWS, number, preview
from miscell.web import run_audit

DOLLARS = r'"$"#,##0;[Red]\-"$"#,##0;"$"0'


@pytest.mark.parametrize(
    "value,code,text",
    [
        (1234.5, '"$"#,##0', "$1,235"),  # halves round away from zero, as in Excel
        (-20, DOLLARS, "-$20"),
        (0, DOLLARS, "$0"),
        (0.256, "0.0%", "25.6%"),
        (1234.567, "#,##0.00", "1,234.57"),
        (0.1 + 0.2, "General", "0.3"),
        (3, '0" people"', "3 people"),
        (5, "[$€-407] #,##0.00", "€ 5.00"),
    ],
)
def test_common_number_formats(value, code, text):
    assert number(value, code) == text


def test_saved_results_and_colors():
    view = preview(SAMPLES["/audit/budget"], {("Sponsors", "E6")})
    sponsors = next(s for s in view["sheets"] if s["name"] == "Sponsors")
    cells = {(r, c): rest for r, row in sponsors["rows"] for c, *rest in row}
    assert cells[6, 5][:2] == ["$4,120", "=C6+D6"]
    assert view["styles"][cells[3, 1][2]]["fill"] == "#2563a8"
    assert sponsors["tab"] == "#2563a8"


def test_formula_without_a_saved_result_and_a_distant_flag(tmp_path):
    book = Workbook()
    sheet = book.active
    sheet["A1"], sheet["B1"] = 2, "=A1*3"
    sheet["A900"] = "<b>far</b>"
    book.save(tmp_path / "long.xlsx")
    rows = dict(preview(tmp_path / "long.xlsx", {(sheet.title, "A900")})["sheets"][0]["rows"])
    assert rows[1][1][1:3] == ["=A1*3", "=A1*3"]
    assert rows[900][0][1] == "<b>far</b>"
    assert 899 in rows and 500 not in rows and len(rows) < ROWS + 20


def test_the_most_suspicious_flags_get_their_rows_when_there_are_too_many(tmp_path):
    book = Workbook()
    sheet = book.active
    rows = [200 + 20 * i for i in range(FLAGS + 50)]
    for row in rows:
        sheet.cell(row, 1, row)
    book.save(tmp_path / "many.xlsx")
    # The lowest rows are the most suspicious, so sheet order and score order disagree.
    flagged = [(sheet.title, f"A{row}") for row in reversed(rows)]
    kept = {row for row, _ in preview(tmp_path / "many.xlsx", flagged)["sheets"][0]["rows"]}
    assert set(rows[-FLAGS:]) <= kept and not kept & set(rows[:50])


def test_budget_sample_reports_the_five_planted_mistakes():
    result = run_audit(Path(SAMPLES["/audit/budget"]).read_bytes(), MAIN)
    assert {(f["sheet"], f["address"]) for f in result["findings"]} == {
        ("Sponsors", "E6"),
        ("Food", "E8"),
        ("Food", "E14"),
        ("Travel", "E7"),
        ("Swag", "E7"),
    }
    assert result["view"]["sheets"][0]["name"] == "Summary"
