"""Zip what a browser needs to audit a workbook: the package, one model and nothing else.

    python -m tools.package_browser path/to/checker.zip

The project page unpacks this inside Pyodide and calls miscell.web.run_audit, so a workbook is
scored by the same code there as here.
"""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MODEL = "checkpoints/clean-101/model.json"
# Everything miscell.web imports to run one audit. tests/test_package_browser.py keeps it honest.
MODULES = (
    "__init__ augmented context contrast corpus engine evaluation features formula_patterns "
    "formulas neighborhoods numeric_patterns pipeline showcase structure tables view web xlsx"
).split()


def build(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=9) as archive:
        for name in [*(f"miscell/{module}.py" for module in MODULES), MODEL]:
            # A fixed date, so the same sources always give the same file.
            entry = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, (ROOT / name).read_text(encoding="utf-8"))
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    print(build(parser.parse_args().target))
