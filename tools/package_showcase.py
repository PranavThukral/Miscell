"""Build the small offline lesson and inference demo from an explicit file list."""

import argparse
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from miscell.showcase import PROFILES, ROOT, SAMPLES

MODULES = """
__init__ augmented context contrast corpus engine evaluation features formula_patterns
formulas neighborhoods numeric_patterns operator_features operator_review operators
pipeline showcase structure tables view web xlsx
""".split()
ASSETS = (
    *("index.html", "app.js", "app.css", "style.css", "learn.html", "learn.js", "icon.svg"),
    *(
        f"fonts/{name}"
        for name in ("garamond.woff2", "sheet.woff2", "sheetb.woff2", "pen.woff2", "OFL.txt")
    ),
)


def build(destination: Path):
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    files = [ROOT / "miscell" / f"{mod}.py" for mod in MODULES]
    files.extend(ROOT / "miscell/web_assets" / name for name in ASSETS)
    files.extend(SAMPLES.values())
    files.append(ROOT / "LICENSE")
    for model in {p for pair in PROFILES.values() for p in pair if p}:
        files.extend((model, model.with_name("Miscell.xlsx")))

    entries = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in files}
    entries["requirements.txt"] = ("\n".join(metadata["dependencies"]) + "\n").encode()
    entries["miscell/__main__.py"] = b"from .web import serve\n\nserve()\n"
    # Make the lesson the entry point as well as part of the local web app.
    lesson = entries["miscell/web_assets/learn.html"].decode()
    lesson = lesson.replace('href="style.css"', 'href="miscell/web_assets/style.css"')
    lesson = lesson.replace('src="learn.js"', 'src="miscell/web_assets/learn.js"')
    entries["Start here.html"] = lesson.replace('href="../../', 'href="').encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w") as bundle:
        for name, data in sorted(entries.items()):
            item = ZipInfo("Miscell/" + name)
            item.external_attr = 0o100644 << 16
            bundle.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist/Miscell.zip"))
    args = parser.parse_args()
    build(args.out)
    print(args.out.resolve())
