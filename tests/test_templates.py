from pathlib import Path

import pytest
from openpyxl import load_workbook

from tools import templates

ROOT = Path(__file__).resolve().parents[1]


def cells(book):
    return {
        (s.title, c.coordinate): c.value
        for s in book
        for row in s.iter_rows()
        for c in row
        if c.value is not None
    }


@pytest.fixture(scope="module")
def built():
    return dict(templates.books())


@pytest.mark.parametrize(
    "name", [*templates.SCHEMAS, "contrast", "operator", "Campus", "OneError", "RepeatedError"]
)
def test_builder_reproduces_the_saved_workbook(built, name):
    folder = ROOT / ("examples" if name.endswith("Error") else "miscell/assets")
    saved = load_workbook(folder / f"{name}.xlsx")
    assert built[name].sheetnames == saved.sheetnames
    ours, theirs = cells(built[name]), cells(saved)
    if name == "template":  # the first template was saved before its caption was reworded
        assert ours.pop(("Batch", "B3")) != theirs.pop(("Batch", "B3"))
    assert ours == theirs


def test_contrast_needs_three_equal_blocks():
    with pytest.raises(ValueError, match="three equal"):
        templates.contrast(dict(features=["a", "b"], hidden=2, batch=2))
