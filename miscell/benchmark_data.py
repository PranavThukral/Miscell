"""Read the published ISSTA 2021 cell labels and legacy EUSES files locally."""

import base64
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .engine import ASSETS

REV = "1a70116bc68cdb4e5dd8e59927451bd0dd08b0c9"
ARCHIVE = f"https://codeload.github.com/YakZhang/Spreadsheet-Error-Dataset/zip/{REV}"
ARCHIVE_SHA = "ffae05f75b3789cde8e98436b8ff87b455bb879490897408173cc692f3b7e109"
PARSER = "https://cdn.sheetjs.com/xlsx-0.20.3/package/xlsx.mjs"
PARSER_SHA = "1a0fb062ee9781b13f6687371b202aaefc53b6ce55b530c027e01f9c087b77db"
TRUTH = "Groundtruth and tool results.xls"


def _obtain(path, url, expected, fetch):
    if not path.exists() and not fetch:
        raise FileNotFoundError(f"Missing {path}. Use --fetch for the initial download.")
    if path.exists():
        data = path.read_bytes()
    else:
        req = Request(
            url,
            headers={
                "User-Agent": "Miscell/0.2 (+https://github.com/YakZhang/Spreadsheet-Error-Dataset)"
            },
        )
        with urlopen(req, timeout=60) as response:
            data = response.read(8_000_000)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path.resolve()


def decode(cache, fetch=False):
    archive = _obtain(cache / "zhang-pinned.zip", ARCHIVE, ARCHIVE_SHA, fetch)
    parser = _obtain(cache / "xlsx.mjs", PARSER, PARSER_SHA, fetch)
    entries = []
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if "/Subject/" in name and name.lower().endswith(".xls"):
                entries.append(
                    (name.split("/Subject/")[1], base64.b64encode(z.read(name)).decode("ascii"))
                )
    result = subprocess.run(
        ["node", str(ASSETS / "biff.mjs"), str(parser)],
        input=json.dumps(entries).encode(),
        stdout=subprocess.PIPE,
        check=True,
        timeout=120,
    )
    return {
        key: (sheets, {(s, a): v for s, a, v in cells})
        for key, sheets, cells in map(json.loads, result.stdout.splitlines())
    }


@dataclass
class Labeled:
    name: str
    book: dict
    sheets: set[str]
    errors: dict[tuple[str, str], str]
    serious: set[tuple[str, str]]


def addresses(value):
    items = [a.strip().upper() for a in str(value).split(",") if a.strip()]
    if any(not re.fullmatch(r"[A-Z]{1,3}[1-9][0-9]*", a) for a in items) or len(set(items)) != len(
        items
    ):
        raise ValueError("Malformed or duplicate truth address")
    return set(items)


def read_labeled(cache, fetch=False):
    decoded = decode(Path(cache), fetch)
    tabs, truth = decoded.pop(TRUTH)
    books = {name: Labeled(name, cells, set(), {}, set()) for name, (_, cells) in decoded.items()}

    def value(col, row):
        return truth.get((tabs[0], f"{col}{row}"), "")

    if [value(c, 1).strip() for c in "EFGH"] != [
        "Groundtruth",
        "Serious error",
        "Formula error",
        "Missing formula error",
    ]:
        raise ValueError("Label schema changed")
    for i in range(2, 293):
        name = value("B", i) + "/" + value("C", i)
        sheet = value("D", i)
        item = books[name]
        if sheet not in decoded[name][0] or sheet in item.sheets:
            raise ValueError(f"Unexpected sheet {name} {sheet!r}")
        item.sheets.add(sheet)
        all_errors, serious, formulas, missing = [addresses(value(c, i)) for c in "EFGH"]
        if formulas & missing or all_errors != formulas | missing or not serious <= all_errors:
            raise ValueError(f"Conflicting labels in row {i}")
        for a in sorted(all_errors):
            item.errors[sheet, a] = "formula" if a in formulas else "missing"
        item.serious.update((sheet, a) for a in serious)
    if (
        len(books),
        sum(len(b.sheets) for b in books.values()),
        sum(len(b.errors) for b in books.values()),
    ) != (70, 291, 3702):
        raise ValueError("Unexpected benchmark dimensions")
    return books
