"""Read formulas without executing them. Add amber fills to a copy of the source package."""

import math
import posixpath
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from lxml import etree as xml
from openpyxl import load_workbook
from openpyxl.utils.cell import coordinate_to_tuple

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
MAX_ENTRIES = 2500
MAX_BYTES = 64 * 1024 * 1024
MAX_CELLS = 100_000


def _xml(data):
    node = xml.fromstring(data, xml.XMLParser(resolve_entities=False, no_network=True))
    if node.getroottree().docinfo.doctype:
        raise ValueError("XML document type declarations are unsupported")
    return node


def _sheet_parts(archive):
    names = archive.namelist()
    if len(names) > MAX_ENTRIES or sum(i.file_size for i in archive.infolist()) > MAX_BYTES:
        raise ValueError("Workbook exceeds the local size limit")
    if len(set(names)) != len(names) or any(i.flag_bits & 1 for i in archive.infolist()):
        raise ValueError("Encrypted or duplicate parts are unsupported")
    if "xl/workbook.xml" not in names or "xl/_rels/workbook.xml.rels" not in names:
        raise ValueError("Expected a standard XLSX workbook")
    if any(s.lower().endswith("vbaproject.bin") or s.startswith("_xmlsignatures/") for s in names):
        raise ValueError("Macro-enabled and signed workbooks are unsupported")
    rels = _xml(archive.read("xl/_rels/workbook.xml.rels"))
    parts = {
        r.get("Id"): posixpath.normpath(posixpath.join("xl", r.get("Target"))).lstrip("/")
        for r in rels
        if r.get("Type", "").endswith("/worksheet") and r.get("TargetMode") != "External"
    }
    manifest = _xml(archive.read("xl/workbook.xml"))
    sheets = {
        s.get("name"): parts[s.get(REL)]
        for s in manifest.iter(MAIN + "sheet")
        if s.get(REL) in parts
    }
    if not sheets or any(p not in names for p in sheets.values()):
        raise ValueError("No readable worksheets")
    return sheets


def read_book(path):
    """Map cell addresses to actual formulas or literals. Ignore cached formula results."""
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("Miscell accepts .xlsx files only")
    try:
        with ZipFile(path) as archive:
            sheets = _sheet_parts(archive)
            # Bound sparse dimensions before parsing. Do not trust a stale dimension tag.
            count = 0
            for part in sheets.values():
                for c in _xml(archive.read(part)).iter(MAIN + "c"):
                    count += 1
                    if count > MAX_CELLS:
                        raise ValueError("More than 100,000 stored cells")
    except BadZipFile as exc:
        raise ValueError("Invalid XLSX archive") from exc
    book = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    cells = {}
    try:
        for ws in book.worksheets:
            ws.reset_dimensions()
            for row in ws.iter_rows():
                for cell in row:
                    v = cell.value
                    if v is None:
                        continue
                    if cell.data_type == "f":
                        # Array and data-table objects are not ordinary scalar formulas.
                        if not isinstance(v, str):
                            v = "=#UNSUPPORTED!"
                    elif isinstance(v, str) and v.startswith("="):
                        v = "'" + v
                    elif not isinstance(v, (str, bool, int, float)):
                        v = str(v)
                    if isinstance(v, float) and not math.isfinite(v):
                        raise ValueError("Nonfinite number in workbook")
                    cells[ws.title, cell.coordinate] = v
    finally:
        book.close()
    return cells


def _serialize(node):
    return xml.tostring(node, encoding="UTF-8", xml_declaration=True, standalone=True)


def _new_fill(styles):
    fills = styles.find(MAIN + "fills")
    xfs = styles.find(MAIN + "cellXfs")
    fill_id = str(len(fills))
    pattern = xml.SubElement(
        xml.SubElement(fills, MAIN + "fill"), MAIN + "patternFill", patternType="solid"
    )
    xml.SubElement(pattern, MAIN + "fgColor", rgb="FFFFC857")
    xml.SubElement(pattern, MAIN + "bgColor", indexed="64")
    fills.set("count", str(len(fills)))
    cache = {}

    def clone(old):
        if old not in cache:
            if not 0 <= int(old) < len(xfs) or len(xfs) >= 64000:
                raise ValueError("Cannot extend workbook styles")
            xf = deepcopy(xfs[int(old)])
            xf.set("fillId", fill_id)
            xf.set("applyFill", "1")
            cache[old] = str(len(xfs))
            xfs.append(xf)
            xfs.set("count", str(len(xfs)))
        return cache[old]

    return clone


def _cell(data, address):
    # A hole in a repeated formula block may have neither a stored cell nor a row.
    r, col = coordinate_to_tuple(address)
    row = data.find(f"{MAIN}row[@r='{r}']")
    if row is None:
        row = xml.Element(MAIN + "row", r=str(r))
        idx = next((i for i, other in enumerate(data) if int(other.get("r")) > r), len(data))
        data.insert(idx, row)
    c = row.find(f"{MAIN}c[@r='{address}']")
    if c is None:
        c = xml.Element(MAIN + "c", r=address)
        idx = next(
            (
                i
                for i, x in enumerate(row)
                if x.tag != MAIN + "c" or coordinate_to_tuple(x.get("r"))[1] > col
            ),
            len(row),
        )
        row.insert(idx, c)
    return c


def highlight(source, destination, keys):
    """Preserve original parts, values and formulas, including when the target is blank."""
    grouped = defaultdict(set)
    for sheet, address in keys:
        grouped[sheet].add(address)
    with ZipFile(source) as archive:
        sheets = _sheet_parts(archive)
        edits = {}
        if grouped:
            if "xl/styles.xml" not in archive.namelist():
                raise ValueError("No style table to extend")
            styles = _xml(archive.read("xl/styles.xml"))
            style = _new_fill(styles)
            for sheet, addresses in grouped.items():
                part = sheets[sheet]
                tree = _xml(archive.read(part))
                data = tree.find(MAIN + "sheetData")
                for address in sorted(addresses):
                    c = _cell(data, address)
                    c.set("s", style(c.get("s", "0")))
                edits[part] = _serialize(tree)
            edits["xl/styles.xml"] = _serialize(styles)
        with ZipFile(destination, "x") as out:
            for part in archive.infolist():
                name = part.filename
                out.writestr(part, edits[name] if name in edits else archive.read(name))
