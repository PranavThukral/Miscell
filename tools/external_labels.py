"""Fetch and read independently labeled real spreadsheet faults for external evaluation.

    python -m tools.external_labels fetch     download the pinned archives, verify SHA-256
    python -m tools.external_labels build     decode statically, write labels and a summary
    python -m tools.external_labels leakage   compare with pretraining and benchmark books

Both corpora contain authentic faults (none injected) with cell addresses chosen by
the corpus authors:

  enron-errors  T. Schmitz and D. Jannach, "Finding Errors in the Enron Spreadsheet
                Corpus", VL/HCC 2016, doi:10.1109/VLHCC.2016.7739679. 36 errors that
                Enron staff discussed by email or corrected in a later version, with the
                faulty workbook and usually the corrected one. TU Graz's properties files
                (Error_ENRON.zip) cross-check the addresses and expand one "etc." range.
  info1         E. Getzner, B. Hofer and F. Wotawa, "Improving Spectrum-Based Fault
                Localization for Spreadsheet Debugging", QRS 2017,
                doi:10.1109/QRS.2017.21. 119 faulty versions of civil engineering student
                submissions for two exercises. Faults were located by hand after the
                submission's values were compared with the sample solution. By default
                the versions are merged to one workbook per student (merge_versions).

Most Enron Errors workbooks also appear in the Enron pretraining pool. Run `leakage`
and read outputs/external/NOTES.md before scoring them.

Workbooks are decoded in memory from the verified archives by the pinned SheetJS parser.
Nothing is extracted, opened in Excel or executed. Everything stays under
outputs/external, which Git ignores. Do not redistribute it.

    read_external(corpus) -> {name: External}
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

from miscell.benchmark_data import PARSER, PARSER_SHA, _obtain
from miscell.corpus import _addr_pos, _is_formula, _template, fingerprint
from miscell.engine import ASSETS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "external"
SCALE = ROOT / "outputs" / "scale"
RESEARCH = ROOT / "outputs" / "research"

Key = tuple[str, str]


@dataclass(frozen=True)
class Download:
    name: str
    url: str
    size: int
    sha256: str


SOURCES = {
    "enron-errors": (
        Download(
            "enron-errors.zip",
            "https://ls13-www.cs.tu-dortmund.de/homepage/spreadsheets/enron-errors.zip",
            1_871_133,
            "f8377ff1d1beb528a6a1d2c6deecb7b957daf75ee48a59c66925e9f026257bb9",
        ),
        Download(
            "Error_ENRON.zip",
            "https://spreadsheets.sai.tugraz.at/wp-content/uploads/sites/3/2017/06/Error_ENRON.zip",
            789_204,
            "4f23c7cbe5dc7534c83f11842ad732ac708e5faf2c13f8ecf2a07c04292f4450",
        ),
    ),
    "info1": (
        Download(
            "Info1.zip",
            "https://spreadsheets.sai.tugraz.at/wp-content/uploads/sites/3/benchmarks/Info1.zip",
            8_494_426,
            "b889174ac36c7ddc66207dff7e53e831c804802723dcd8b75b04a1f70368f9e3",
        ),
        # Master's thesis describing how the Info1 faults were found (section 6.2).
        Download(
            "DA_Final.pdf",
            "https://spreadsheets.sai.tugraz.at/wp-content/uploads/sites/3/2015/05/DA_Final.pdf",
            1_420_464,
            "9c0af3f0c1fe502a7d6c69b187563cdbfdb5e955ff691afebe53539a547533a6",
        ),
    ),
}
CORPORA = tuple(SOURCES)

MAX_MEMBER = 16 << 20
MAX_UNPACKED = 64 << 20
MAX_RANGE = 5_000
BOOK_SUFFIXES = (".xls", ".xlsx")
OVERVIEW = "Enron Errors Corpus/Enron-Errors.xlsx"
COLUMNS = (
    "Error Nr",
    "Spreadsheet Nr",
    "Faulty Spreadsheet",
    "Faulty worksheet",
    "Faulty cells",
    "Corrected Spreadsheet",
    "Corrected worksheet",
    "Corrected cells",
    "Type",
    "Subtype",
    "Cell type",
    "Change",
    "Additional information",
)
CELL = re.compile(r"^\$?([A-Z]{1,3})\$?([1-9][0-9]*)$")
COORD = re.compile(r"^(\d+)!([A-Z]{1,3})!([1-9][0-9]*)$")
VERSION = re.compile(r"^Student(\d{3})_(\d+)FAULTS_FAULTVERSION(\d+)$")


@dataclass
class Incident:
    """One reported fault. A copied fault covers several cells."""

    id: str
    cells: list[Key]
    fixed: list[Key] = field(default_factory=list)  # aligned with cells when known
    attrs: dict = field(default_factory=dict)


@dataclass
class External:
    """Duck-types miscell.benchmark_data.Labeled (name, book, sheets, errors, serious)."""

    name: str
    corpus: str
    group: str  # versions of one workbook or one student's work share a group
    book: dict
    sheets: set[str]  # sheets with at least one label; labels elsewhere are unknown
    errors: dict[Key, str]  # formula | missing | value | text | blank
    serious: set[Key]  # always empty: neither source grades severity
    incidents: list[Incident]
    corrected: dict | None  # Enron's later or earlier version without the fault
    member: str
    sha256: str
    corrected_member: str | None = None
    attrs: dict = field(default_factory=dict)  # source metadata for the whole workbook
    fixes: dict = field(default_factory=dict)  # labeled cell -> content after the fix, if known


# --------------------------------------------------------------------------- download


def fetch(out: Path = OUT, corpora=CORPORA, opener=urlopen) -> list[dict]:
    rows = []
    for corpus in corpora:
        for d in SOURCES[corpus]:
            path = out / "downloads" / corpus / d.name
            if not (path.exists() and _verify(path, d)):
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_name(path.name + ".part")
                req = Request(d.url, headers={"User-Agent": "Miscell/0.2 external-labels"})
                with opener(req, timeout=120) as response, open(part, "wb") as f:
                    f.write(response.read(d.size + 1))
                if not _verify(part, d):
                    part.unlink()
                    raise ValueError(f"Size or checksum mismatch for {d.url}")
                os.replace(part, path)
            rows.append(
                {
                    "corpus": corpus,
                    "file": d.name,
                    "url": d.url,
                    "bytes": d.size,
                    "sha256": d.sha256,
                }
            )
    record = {
        "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "files": rows,
    }
    (out / "fetch.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return rows


def _verify(path: Path, d: Download) -> bool:
    data = path.read_bytes()
    return len(data) == d.size and hashlib.sha256(data).hexdigest() == d.sha256


def _archive(out: Path, corpus: str, name: str) -> Path:
    d = next(x for x in SOURCES[corpus] if x.name == name)
    path = out / "downloads" / corpus / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m tools.external_labels fetch`.")
    if not _verify(path, d):
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def members(path: Path) -> dict[str, bytes]:
    """Read archive members into memory after path and size checks."""
    with zipfile.ZipFile(path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if sum(i.file_size for i in infos) > MAX_UNPACKED:
            raise ValueError(f"{path.name} unpacks too large")
        result = {}
        for i in infos:
            p = PurePosixPath(i.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in i.filename or ":" in i.filename:
                raise ValueError(f"Unsafe member {i.filename!r}")
            if i.file_size > MAX_MEMBER:
                raise ValueError(f"Member too large {i.filename!r}")
            result[i.filename] = z.read(i)
    return result


# --------------------------------------------------------------------------- decoding


def decode(files: dict[str, bytes], parser: Path | None = None) -> tuple[dict, dict]:
    """{name: bytes} -> ({name: (sheet names, {(sheet, A1): value})}, {name: error}).

    Uses the benchmark's decoder. One unreadable workbook stops a batch, so a failed
    batch is retried one file at a time."""
    parser = _obtain(parser or RESEARCH / "xlsx.mjs", PARSER, PARSER_SHA, False)
    try:
        return _run_decoder(files, parser), {}
    except subprocess.CalledProcessError:
        pass
    decoded, failed = {}, {}
    for name, data in sorted(files.items()):
        try:
            decoded |= _run_decoder({name: data}, parser)
        except subprocess.CalledProcessError as exc:
            lines = (exc.stderr or b"").decode("utf-8", "replace").splitlines()
            failed[name] = next((x.strip() for x in lines if "Error:" in x), "decoder failed")[:200]
    return decoded, failed


def _run_decoder(files: dict[str, bytes], parser: Path) -> dict:
    entries = [(n, base64.b64encode(b).decode("ascii")) for n, b in sorted(files.items())]
    result = subprocess.run(
        ["node", "--max-old-space-size=2048", str(ASSETS / "biff.mjs"), str(parser)],
        input=json.dumps(entries).encode(),
        capture_output=True,
        check=True,
        timeout=900,
    )
    decoded = {}
    for line in result.stdout.splitlines():
        name, sheets, cells = json.loads(line)
        decoded[name] = (sheets, {(s, a): v for s, a, v in cells})
    if set(decoded) != set(files):
        raise ValueError("Decoder skipped a workbook")
    return decoded


def _decoded(out: Path, corpus: str, archive: Path, files: dict[str, bytes]) -> tuple[dict, dict]:
    """Decode once per archive and parser; later reads use the gzip cache."""
    cache = out / "decoded" / f"{corpus}.json.gz"
    stamp = {"archive_sha256": _sha(archive.read_bytes()), "parser_sha256": PARSER_SHA}
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            data = json.load(f)
        failed = data.get("failed", {})
        if data["stamp"] == stamp and set(data["books"]) | set(failed) == set(files):
            books = {n: (s, {(a, b): v for a, b, v in c}) for n, (s, c) in data["books"].items()}
            return books, failed
    decoded, failed = decode(files)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".tmp")
    books = {n: [s, [[a, b, v] for (a, b), v in c.items()]] for n, (s, c) in decoded.items()}
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({"stamp": stamp, "books": books, "failed": failed}, f)
    os.replace(tmp, cache)
    return decoded, failed


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- labels


def _col_index(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def _col_letters(n: int) -> str:
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def expand(text: str) -> tuple[list[str], bool]:
    """'B13:O13; G33' -> row-major A1 cells, plus whether the list ended with 'etc.'."""
    cells, complete = [], True
    for part in str(text).replace(",", ";").split(";"):
        part = part.strip().upper()
        if not part:
            continue
        if part in ("ETC.", "ETC"):
            complete = False
            continue
        ends = [CELL.match(p.strip()) for p in part.split(":")]
        if len(ends) > 2 or not all(ends):
            raise ValueError(f"Bad cell range {part!r}")
        (c1, r1), (c2, r2) = ends[0].groups(), ends[-1].groups()
        cols = sorted((_col_index(c1), _col_index(c2)))
        rows = sorted((int(r1), int(r2)))
        if (cols[1] - cols[0] + 1) * (rows[1] - rows[0] + 1) > MAX_RANGE:
            raise ValueError(f"Range too large {part!r}")
        for r in range(rows[0], rows[1] + 1):
            for c in range(cols[0], cols[1] + 1):
                cells.append(f"{_col_letters(c)}{r}")
    if len(set(cells)) != len(cells):
        raise ValueError(f"Overlapping ranges in {text!r}")
    return cells, complete


def worksheets(text: str, names: list[str]) -> list[str]:
    """Resolve a sheet column. Enron lists '4-16, 4-15' for one error on two sheets."""
    for candidate in (text, text.strip()):
        if candidate in names:
            return [candidate]
    stripped = {n.strip(): n for n in names}
    parts = [p.strip() for p in text.split(",")]
    if all(p in stripped for p in parts):
        return [stripped[p] for p in parts]
    raise ValueError(f"Unknown worksheet {text!r} among {names}")


def properties(text: str) -> dict[str, str]:
    """Parse TU Graz Java-style properties; values keep their escaped backslashes."""
    result = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            raise ValueError(f"Bad properties line {line!r}")
        result[key.strip()] = value.strip()
    return result


def numbered(props: dict[str, str], prefix: str) -> list[tuple[int, str]]:
    found = []
    for key, value in props.items():
        m = re.fullmatch(re.escape(prefix) + r"_(\d+)", key)
        if m:
            found.append((int(m[1]), value))
    found.sort()
    if [i for i, _ in found] != list(range(1, len(found) + 1)):
        raise ValueError(f"Gaps in {prefix} numbering")
    return found


def _parts(path: str) -> list[str]:
    """Split a properties path such as '..\\spreadsheets\\01.xls' into its parts."""
    return [p for p in re.split(r"[\\/]+", path) if p and p != "."]


def coordinate(text: str, names: list[str]) -> Key:
    m = COORD.match(text.strip())
    if not m or int(m[1]) >= len(names):
        raise ValueError(f"Bad coordinate {text!r}")
    return names[int(m[1])], f"{m[2]}{m[3]}"


def kind(value, fixed=None, *, formula_expected=False) -> str:
    """Label category in the benchmark's terms where they apply."""
    if value is None:
        return "blank"
    if _is_formula(value):
        return "formula"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "missing" if formula_expected or _is_formula(fixed) else "value"
    return "text"


def blocks(cells: list[Key]) -> list[list[Key]]:
    """Group cells into blocks that touch by edge on the same sheet, in first-seen order."""
    seen, out = set(), []
    present = set(cells)
    for start in cells:
        if start in seen:
            continue
        block, todo = [], [start]
        seen.add(start)
        while todo:
            k = todo.pop()
            block.append(k)
            col, row = _addr_pos(k[1])
            for c, r in ((col + 1, row), (col - 1, row), (col, row + 1), (col, row - 1)):
                n = (k[0], f"{_col_letters(c)}{r}") if c > 0 and r > 0 else None
                if n in present and n not in seen:
                    seen.add(n)
                    todo.append(n)
        out.append(sorted(block, key=lambda k: _addr_pos(k[1])[::-1]))
    return out


def templates(book: dict) -> set[str]:
    shapes = set()
    for (sheet, addr), v in book.items():
        if _is_formula(v):
            col, row = _addr_pos(addr)
            shapes.add(_template(v, col, row))
    return shapes


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


# --------------------------------------------------------------------------- enron-errors


def _overview(decoded_overview: tuple[list, dict]) -> list[dict]:
    sheets, cells = decoded_overview
    sheet = sheets[0]
    letters = [_col_letters(i) for i in range(1, len(COLUMNS) + 1)]
    header = [str(cells.get((sheet, f"{c}5"), "")).strip() for c in letters]
    if [" ".join(h.split()) for h in header] != list(COLUMNS):
        raise ValueError("Enron overview columns changed")
    rows, r = [], 6
    while (sheet, f"A{r}") in cells:
        rows.append(
            {k: cells.get((sheet, f"{c}{r}")) for k, c in zip(COLUMNS, letters)} | {"row": r}
        )
        r += 1
    return rows


def _text(v) -> str:
    return " ".join(str(v).split()) if v is not None else ""


def read_enron(out: Path = OUT) -> tuple[dict[str, External], dict]:
    main = _archive(out, "enron-errors", "enron-errors.zip")
    graz = _archive(out, "enron-errors", "Error_ENRON.zip")
    files = members(main)
    graz_files = members(graz)
    books = {n: b for n, b in files.items() if n.lower().endswith(BOOK_SUFFIXES) and n != OVERVIEW}
    graz_books = {"graz/" + n: b for n, b in graz_files.items() if n.endswith(".xls")}
    decoded, failed = _decoded(
        out, "enron-errors", main, books | graz_books | {OVERVIEW: files[OVERVIEW]}
    )
    if failed:
        raise ValueError(f"Could not decode {sorted(failed)}")
    rows = _overview(decoded.pop(OVERVIEW))
    if _sha(files[OVERVIEW]) != _sha(graz_files["enron-errors.xlsx"]):
        raise ValueError("The two Enron overview copies differ")
    by_number = defaultdict(dict)  # spreadsheet nr -> {file name: member}
    for member in books:
        folder, name = member.split("/")[-2:]
        by_number[int(folder)][name] = member

    def locate(number, name):
        name = _text(name)
        found = [m for n, m in by_number[number].items() if " ".join(n.split()) == name]
        return found[0] if found else None

    result: dict[str, External] = {}
    skipped, notes = [], []
    for row in rows:
        error, number = int(row["Error Nr"]), int(row["Spreadsheet Nr"])
        faulty = locate(number, row["Faulty Spreadsheet"])
        if faulty is None:
            skipped.append({"error": error, "reason": "faulty workbook not in the corpus"})
            continue
        sheets_f, book = decoded[faulty]
        fixed_member = (
            locate(number, row["Corrected Spreadsheet"]) if row["Corrected Spreadsheet"] else None
        )
        corrected = decoded[fixed_member][1] if fixed_member else None
        names = worksheets(str(row["Faulty worksheet"]), sheets_f)
        addrs, complete = expand(row["Faulty cells"])
        fixed_addrs, _ = expand(row["Corrected cells"]) if fixed_member else ([], True)
        fixed_names = (
            worksheets(str(row["Corrected worksheet"]), decoded[fixed_member][0])
            if fixed_member
            else []
        )
        cells = [(s, a) for s in names for a in addrs]
        fixed = [(s, a) for s in fixed_names for a in fixed_addrs]
        key = f"enron-errors/{number:02d}"
        attrs = {
            "type": _text(row["Type"]),
            "subtype": _text(row["Subtype"]),
            "cell_type": _text(row["Cell type"]),
            "change": _text(row["Change"]),
            "info": _text(row["Additional information"]),
            "faulty_file": faulty,
            "corrected_file": fixed_member,
            "complete": complete,
            "overview_row": row["row"],
        }
        item = result.get(key)
        if item is None:
            item = result[key] = External(
                name=key,
                corpus="enron-errors",
                group=key,
                book=book,
                sheets=set(),
                errors={},
                serious=set(),
                incidents=[],
                corrected=corrected,
                member=faulty,
                sha256=_sha(files[faulty]),
                corrected_member=fixed_member,
            )
        elif item.member != faulty or (fixed_member and item.corrected_member != fixed_member):
            raise ValueError(f"Errors in spreadsheet {number} use different file pairs")
        elif fixed_member and item.corrected is None:
            item.corrected, item.corrected_member = corrected, fixed_member
        item.incidents.append(Incident(f"enron-errors/e{error:02d}", cells, fixed, attrs))

    graz_check = _graz_crosscheck(result, decoded, graz_files, notes)
    for item in result.values():
        aligned_all = True
        for inc in item.incidents:
            aligned = len(inc.fixed) == len(inc.cells)
            aligned_all &= aligned or not inc.fixed
            changed = 0
            for i, k in enumerate(inc.cells):
                fixed_value = (
                    item.corrected.get(inc.fixed[i])
                    if aligned and item.corrected is not None
                    else None
                )
                item.errors[k] = kind(item.book.get(k), fixed_value)
                item.sheets.add(k[0])
                if aligned and item.corrected is not None:
                    item.fixes[k] = fixed_value
                changed += aligned and item.book.get(k) != fixed_value
            inc.attrs["changed_in_corrected"] = changed if aligned else None
        if not aligned_all:
            notes.append(f"{item.name}: corrected cells not aligned with faulty cells")
    meta = {"skipped": skipped, "graz": graz_check, "notes": notes, "overview_rows": len(rows)}
    return result, meta


def _graz_crosscheck(result, decoded, graz_files, notes) -> dict:
    """Compare TU Graz's per-workbook cell lists; complete incidents that end in 'etc.'.

    Their copies differ from the Dortmund files only in file metadata, so workbooks are
    matched on decoded content."""
    check = {}
    for member, data in sorted(graz_files.items()):
        if not member.endswith(".properties"):
            continue
        number = int(PurePosixPath(member).stem)
        props = properties(data.decode("latin-1"))
        sheet_file = "graz/spreadsheets/" + _parts(props["EXCEL_SHEET"])[-1]
        names, cells = decoded[sheet_file]
        item = next(
            (
                x
                for x in result.values()
                if x.group == f"enron-errors/{number:02d}" and x.book == cells
            ),
            None,
        )
        if item is None:
            check[number] = {"status": "no decoded match"}
            continue
        graz_cells = {coordinate(v, names) for _, v in numbered(props, "FAULTY_CELLS")}
        ours = {k for inc in item.incidents for k in inc.cells}
        incomplete = [inc for inc in item.incidents if not inc.attrs["complete"]]
        if incomplete and ours <= graz_cells:
            inc = incomplete[0]
            extra = sorted(graz_cells - ours, key=lambda k: (k[0], _addr_pos(k[1])[::-1]))
            same = [a for _, a in inc.fixed] == [a for _, a in inc.cells[: len(inc.fixed)]]
            inc.cells += extra
            # Where the listed corrected cells repeat the faulty addresses, extend that pairing.
            inc.fixed = [(inc.fixed[0][0], a) for _, a in inc.cells] if inc.fixed and same else []
            inc.attrs["completed_from"] = "Error_ENRON.zip"
            notes.append(f"{item.name}: added {len(extra)} cells listed only by TU Graz")
            ours |= set(extra)
        if ours != graz_cells:
            notes.append(
                f"{item.name}: TU Graz omits {len(ours - graz_cells)} and adds "
                f"{len(graz_cells - ours)} cells; the overview is kept"
            )
        check[number] = {
            "graz_cells": len(graz_cells),
            "overview_cells": len(ours),
            "only_overview": sorted(f"{s}!{a}" for s, a in ours - graz_cells)[:12],
            "only_graz": sorted(f"{s}!{a}" for s, a in graz_cells - ours)[:12],
        }
    return check


# --------------------------------------------------------------------------- info1


def read_info1(out: Path = OUT, merge: bool = True) -> tuple[dict[str, External], dict]:
    """Info1 workbooks. With `merge`, one workbook per student (see merge_versions)."""
    archive = _archive(out, "info1", "Info1.zip")
    files = members(archive)
    books = {n: b for n, b in files.items() if n.lower().endswith(BOOK_SUFFIXES)}
    decoded, failed = _decoded(out, "info1", archive, books)
    result, notes, skipped = {}, [], []
    for member, data in sorted(files.items()):
        if not member.endswith(".properties"):
            continue
        props = properties(data.decode("latin-1"))
        target = PurePosixPath(member).parent
        for part in _parts(props["EXCEL_SHEET"]):
            target = target.parent if part == ".." else target / part
        book_member = str(target)
        if book_member in failed:
            skipped.append({"workbook": book_member, "reason": failed[book_member]})
            continue
        sheets, book = decoded[book_member]
        stem = PurePosixPath(book_member).stem
        m = VERSION.match(stem)
        if not m:
            raise ValueError(f"Unexpected Info1 name {stem!r}")
        semester = PurePosixPath(book_member).parent.name
        faulty = [coordinate(v, sheets) for _, v in numbered(props, "FAULTY_CELLS")]
        types = dict(numbered(props, "FAULT_TYPE")) if "FAULT_TYPE_1" in props else {}
        expected = {
            i: (coordinate(v, sheets), props.get(f"INCORRECT_OUTCELL_EXPECTED_VALUE_{i}"))
            for i, v in numbered(props, "INCORRECT_OUTPUT")
        }
        positive = [coordinate(v, sheets) for _, v in numbered(props, "CORRECT_OUTPUT")]
        mistakes = [k for k, v in props.items() if "ORACLE_MISTAKE" in k and v.upper() == "T"]
        name = f"info1/{semester}/{stem}"
        item = External(
            name=name,
            corpus="info1",
            group=f"info1/{semester}/Student{m[1]}",
            book=book,
            sheets=set(),
            errors={},
            serious=set(),
            incidents=[],
            corrected=None,
            member=book_member,
            sha256=_sha(files[book_member]),
            attrs={
                "declared_faults": int(m[2]),
                "version": int(m[3]),
                "fault_types": sorted({t for t in types.values() if t}),
                "expected": {f"{k[0]}!{k[1]}": v for k, v in expected.values()},
                "correct_outputs": len(positive),
                "oracle_mistakes": len(mistakes),
            },
        )
        _label(item, faulty)
        if len(item.incidents) != int(m[2]):
            notes.append(f"{name}: {len(item.incidents)} cell blocks for {m[2]} declared faults")
        result[name] = item
    meta = {"versions": len(result), "skipped": skipped, "notes": notes}
    if merge:
        result = merge_versions(result)
    return result, meta


def _label(item: External, faulty: list[Key]) -> None:
    """A copied fault marks every copy; edge-adjacent marked cells form one incident."""
    item.errors, item.sheets, item.incidents = {}, set(), []
    for n, cells in enumerate(blocks(faulty), 1):
        item.incidents.append(Incident(f"{item.name}/{n}", cells))
    for k in faulty:
        item.errors[k] = kind(item.book.get(k), formula_expected=True)
        item.sheets.add(k[0])


def merge_versions(versions: dict[str, External]) -> dict[str, External]:
    """Keep one Info1 workbook per student, with labels and fixes from its sibling versions.

    The corpus authors derived several versions from each submission, each labeling a
    subset of the faults and repairing others. A cell labeled in one version whose
    content is identical in another holds the same student-written fault there too.
    Where a sibling has different content at a labeled cell, that content is the
    authors' repair. The kept version is the one with the most labels after merging.
    """
    groups = defaultdict(list)
    for v in versions.values():
        groups[v.group].append(v)
    merged = {}
    for group, members_ in sorted(groups.items()):
        members_.sort(key=lambda v: v.attrs["version"])
        labeled = {}  # (cell, content) -> first version labeling it
        for v in members_:
            for k in v.errors:
                if v.book.get(k) is not None:
                    labeled.setdefault((k, v.book[k]), v.name)
        best = None
        for v in members_:
            cells = set(v.errors) | {k for (k, val) in labeled if v.book.get(k) == val}
            if best is None or len(cells) > len(best[1]):
                best = (v, cells)
        v, cells = best
        item = External(
            name=group,
            corpus="info1",
            group=group,
            book=v.book,
            sheets=set(),
            errors={},
            serious=set(),
            incidents=[],
            corrected=None,
            member=v.member,
            sha256=v.sha256,
            attrs={
                "kept_version": v.name,
                "versions": [x.name for x in members_],
                "own_labels": len(v.errors),
                "inherited_labels": len(cells - set(v.errors)),
                "declared_faults": {x.name: x.attrs["declared_faults"] for x in members_},
                "expected": v.attrs["expected"],
            },
        )
        order = sorted(cells, key=lambda k: (k[0], _addr_pos(k[1])[::-1]))
        _label(item, order)
        for k in order:
            for x in members_:
                if x is not v and x.book.get(k) != v.book.get(k) and k not in x.errors:
                    item.fixes[k] = x.book.get(k)
                    break
        item.attrs["cells_with_fix"] = len(item.fixes)
        merged[group] = item
    return merged


def read_external(corpus: str, out: Path = OUT, *, merge: bool = True) -> dict[str, External]:
    """Labeled workbooks of one corpus. `merge` keeps one Info1 version per student."""
    if corpus == "enron-errors":
        return read_enron(out)[0]
    if corpus == "info1":
        return read_info1(out, merge)[0]
    raise ValueError(f"Unknown corpus {corpus!r}; choose from {CORPORA}")


# --------------------------------------------------------------------------- outputs


def summarize(items: dict[str, External]) -> dict:
    kinds = Counter(k for item in items.values() for k in item.errors.values())
    return {
        "workbooks": len(items),
        "groups": len({i.group for i in items.values()}),
        "incidents": sum(len(i.incidents) for i in items.values()),
        "labeled_cells": sum(len(i.errors) for i in items.values()),
        "labeled_cells_by_kind": dict(sorted(kinds.items())),
        "unique_layouts": len({fingerprint(i.book) for i in items.values()}),
        "with_corrected_version": sum(i.corrected is not None for i in items.values()),
        "labeled_cells_with_fix": sum(len(i.fixes) for i in items.values()),
    }


def build(out: Path = OUT) -> dict:
    report, cells, incidents = {}, [], []
    for corpus, reader in (("enron-errors", read_enron), ("info1", read_info1)):
        items, meta = reader(out)
        report[corpus] = summarize(items) | meta
        for item in items.values():
            for inc in item.incidents:
                aligned = item.corrected is not None and len(inc.fixed) == len(inc.cells)
                incidents.append(
                    {
                        "corpus": corpus,
                        "workbook": item.name,
                        "group": item.group,
                        "member": item.member,
                        "corrected_member": item.corrected_member,
                        "incident": inc.id,
                        "cells": len(inc.cells),
                        "attrs": inc.attrs,
                    }
                )
                for i, k in enumerate(inc.cells):
                    cells.append(
                        {
                            "corpus": corpus,
                            "workbook": item.name,
                            "incident": inc.id,
                            "sheet": k[0],
                            "cell": k[1],
                            "kind": item.errors[k],
                            "value": item.book.get(k),
                            "fixed_at": "!".join(inc.fixed[i]) if aligned else None,
                            "has_fix": k in item.fixes,
                            "fixed_value": item.fixes.get(k),
                        }
                    )
    _write_lines(out / "labels.jsonl", cells)
    _write_lines(out / "incidents.jsonl", incidents)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _write_lines(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- leakage


def attachment(name: str) -> str:
    """Normalize an Enron attachment name: '1_Southpoint Gas Model.xls' and
    'bill_williams__1__Southpoint Gas Model.xlsx' both give 'southpoint gas model'."""
    base = PurePosixPath(name).name
    if "__" in base:
        base = base.split("__", 2)[-1]
    base = re.sub(r"\.(xls|xlsx|xlsm)$", "", base, flags=re.I)
    base = re.sub(r"^[12][_-]", "", base)
    return " ".join(re.sub(r"[^0-9a-z]+", " ", base.lower()).split())


def _load_cache_book(cache: Path, path: str) -> dict:
    with gzip.open(cache / path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return {(s, a): v for s, a, v in data["cells"]}


def leakage(
    out: Path = OUT,
    scale: Path = SCALE,
    research: Path = RESEARCH,
    *,
    deep: bool = True,
    workers: int = 8,
) -> dict:
    """Raw hashes, layout fingerprints and Enron attachment names against local corpora."""
    cache = scale / "cache"
    pool_rows = [json.loads(x) for x in open(cache / "manifest.jsonl", encoding="utf-8")]
    files_rows = [json.loads(x) for x in open(cache / "files.jsonl", encoding="utf-8")]
    trained = json.loads((scale / "trained" / "provenance.json").read_text(encoding="utf-8"))
    challenge = json.loads((scale / "trained" / "challenge.json").read_text(encoding="utf-8"))
    split = json.loads((research / "locked-split.json").read_text(encoding="utf-8"))
    raw = {}
    for line in open(scale / "source" / "SHA256SUMS", encoding="utf-8"):
        sha, _, path = line.strip().partition(" ")
        raw[sha] = path.lstrip(" *")
    for row in files_rows:
        if row.get("sha"):
            raw.setdefault(row["sha"], row["source"])
    index = scale / "sheetpedia" / "index.jsonl"
    if index.exists():
        for line in open(index, encoding="utf-8"):
            row = json.loads(line)
            if row.get("sha256"):
                raw.setdefault(row["sha256"], "sheetpedia-archive/" + row["member"])
    with zipfile.ZipFile(research / "zhang-pinned.zip") as z:
        for n in z.namelist():
            if "/Subject/" in n and not n.endswith("/"):
                raw.setdefault(_sha(z.read(n)), "zhang/" + n.split("/Subject/")[1])
    layouts = {
        "pretraining_pool": {r["layout"] for r in pool_rows},
        "trained_books": {b["layout"] for b in trained["books"]},
        "challenge_cases": {c["layout"] for c in challenge["cases"]},
        "benchmark_split": {k for part in split.values() for k in part},
    }
    trained_ids = {b["id"] for b in trained["books"]}
    by_source = {r["source"]: r for r in files_rows}
    enron_sources = defaultdict(list)
    for r in files_rows:
        if r["source"].startswith("enron/"):
            enron_sources[attachment(r["source"])].append(r)

    report = {
        "inputs": {
            "pretraining_pool_books": len(pool_rows),
            "pretraining_pool_layouts": len(layouts["pretraining_pool"]),
            "trained_books": len(trained["books"]),
            "challenge_cases": len(challenge["cases"]),
            "benchmark_layouts": len(layouts["benchmark_split"]),
            "raw_hashes": len(raw),
            "manifest_sha256": _sha((cache / "manifest.jsonl").read_bytes()),
        }
    }
    readers = {"enron-errors": read_enron, "info1": lambda o: read_info1(o, merge=False)}
    pairs, all_rows = {}, {}
    for corpus, reader in readers.items():
        items, _ = reader(out)
        versions = []
        for item in items.values():
            versions.append((item, "faulty", item.book, item.sha256, item.member))
            if item.corrected is not None:
                versions.append((item, "corrected", item.corrected, None, item.corrected_member))
        archive_files = members(_archive(out, corpus, SOURCES[corpus][0].name))
        rows, seen = [], set()
        for item, role, book, sha, member in versions:
            if member in seen:
                continue
            seen.add(member)
            sha = sha or _sha(archive_files[member])
            layout = fingerprint(book)
            row = {
                "workbook": item.name,
                "role": role,
                "member": member,
                "sha256": sha,
                "layout": layout,
                "raw_match": raw.get(sha),
                "layout_in": sorted(k for k, v in layouts.items() if layout in v),
            }
            if corpus == "enron-errors":
                row["name_matches"] = _name_matches(
                    item, book, member, enron_sources, by_source, cache, trained_ids
                )
            pairs[f"{corpus}:{member}"] = formula_cells(book)
            row["formula_pairs"] = len(pairs[f"{corpus}:{member}"])
            rows.append(row)
        all_rows[corpus] = rows
        report[corpus] = {
            "versions_checked": len(rows),
            "raw_matches": sum(bool(r["raw_match"]) for r in rows),
            "layout_matches": {k: sum(k in r["layout_in"] for r in rows) for k in layouts},
            "rows": rows,
        }
        if corpus == "enron-errors":
            named = [r for r in rows if r["name_matches"]]
            report[corpus]["name_matched_versions"] = len(named)
            report[corpus]["name_matched_in_trained"] = sum(
                any(m["in_trained"] for m in r["name_matches"]) for r in named
            )
            report[corpus]["labeled_cells_verbatim_in_pool"] = sum(
                max((m["labels_verbatim"] for m in r["name_matches"]), default=0)
                for r in rows
                if r["role"] == "faulty"
            )
            report[corpus]["labeled_cells_verbatim_in_trained"] = sum(
                max((m["labels_verbatim"] for m in r["name_matches"] if m["in_trained"]), default=0)
                for r in rows
                if r["role"] == "faulty"
            )
        else:
            report[corpus]["name_mentions_in_pool"] = sum(
                "student0" in r["source"].lower() for r in files_rows
            )
    if deep:
        _deep(report, all_rows, pairs, pool_rows, cache, research, workers)
    (out / "leakage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _deep(report, all_rows, pairs, pool_rows, cache, research, workers) -> None:
    """Verbatim (A1, formula) overlap with every pool book and every benchmark book."""
    from miscell.benchmark_data import TRUTH
    from miscell.benchmark_data import decode as decode_benchmark

    nearest = deep_scan(pairs, pool_rows, cache, workers)
    zhang = {k: formula_cells(c) for k, (_, c) in decode_benchmark(research).items() if k != TRUTH}
    for corpus, rows in all_rows.items():
        for row in rows:
            key = f"{corpus}:{row['member']}"
            mine = pairs[key]
            row["nearest_pool"] = nearest[key]
            row["benchmark_share"] = round(
                max(len(mine & z) / (len(mine) or 1) for z in zhang.values()), 3
            )
        report[corpus]["deep"] = {
            "max_share_in_pool": max(r["nearest_pool"]["max_share"] for r in rows),
            "versions_over_half_in_pool": sum(r["nearest_pool"]["max_share"] >= 0.5 for r in rows),
            "max_share_in_benchmark": max(r["benchmark_share"] for r in rows),
        }


def formula_cells(book: dict) -> set[tuple[str, str]]:
    """Distinct (A1, formula text) pairs, ignoring sheet names."""
    return {(a, v) for (_, a), v in book.items() if _is_formula(v)}


_INDEX: dict = {}


def _set_index(index):
    global _INDEX
    _INDEX = index


def _scan(args) -> list[tuple[str, str, int]]:
    """Count each external book's (A1, formula) pairs found verbatim in pool books."""
    cache, rows = args
    found = []
    for r in rows:
        try:
            book = _load_cache_book(cache, r["path"])
        except (OSError, ValueError):
            continue
        matched = defaultdict(set)
        for (_, a), v in book.items():
            if _is_formula(v):
                for ext in _INDEX.get((a, v), ()):
                    matched[ext].add((a, v))
        found += [(r["id"], ext, len(m)) for ext, m in matched.items()]
    return found


def deep_scan(
    externals: dict[str, set],
    pool_rows: list[dict],
    cache: Path,
    workers: int = 8,
    chunk: int = 200,
) -> dict[str, list[dict]]:
    """For each external book, the pool books sharing the most verbatim formulas."""
    index = defaultdict(list)
    for name, pairs in externals.items():
        for pair in pairs:
            index[pair].append(name)
    by_id = {r["id"]: r for r in pool_rows}
    best = defaultdict(list)
    tasks = [(cache, pool_rows[i : i + chunk]) for i in range(0, len(pool_rows), chunk)]
    with ProcessPoolExecutor(workers, initializer=_set_index, initargs=(dict(index),)) as pool:
        for found in pool.map(_scan, tasks):
            for pool_id, ext, n in found:
                best[ext].append((n, pool_id))
    result = {}
    for name, pairs in externals.items():
        ranked = sorted(best.get(name, []), reverse=True)
        total = len(pairs) or 1
        result[name] = {
            "top": [
                {"source": by_id[i]["source"], "shared": n, "share": round(n / total, 3)}
                for n, i in ranked[:3]
            ],
            "max_share": round(ranked[0][0] / total, 3) if ranked else 0.0,
            "books_over_half": sum(n / total >= 0.5 for n, _ in ranked),
        }
    return result


def _name_matches(item, book, member, enron_sources, by_source, cache, trained_ids) -> list[dict]:
    shapes = templates(book)
    labels = {k: item.book.get(k) for inc in item.incidents for k in inc.cells}
    found = []
    for r in enron_sources.get(attachment(member), []):
        entry = by_source.get(r["source"], {})
        match = {"source": r["source"], "status": entry.get("status")}
        if entry.get("status") == "ok":
            other = _load_cache_book(cache, entry["path"])
            match |= {
                "id": entry["id"],
                "in_trained": entry["id"] in trained_ids,
                "same_layout": entry["layout"] == fingerprint(book),
                "template_jaccard": round(jaccard(shapes, templates(other)), 3),
                "labels_verbatim": sum(
                    v is not None and other.get(k) == v for k, v in labels.items()
                )
                if book is item.book
                else 0,
            }
        found.append(match)
    return found


# --------------------------------------------------------------------------- cli


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m tools.external_labels", description=__doc__.split("\n")[0]
    )
    p.add_argument("command", choices=["fetch", "build", "leakage"])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--no-deep", action="store_true", help="skip the verbatim formula scan")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    if a.command == "fetch":
        result = fetch(a.out)
    elif a.command == "build":
        result = build(a.out)
    else:
        report = leakage(a.out, deep=not a.no_deep, workers=a.workers)
        result = {
            k: {x: y for x, y in v.items() if x != "rows"} if isinstance(v, dict) else v
            for k, v in report.items()
        }
    json.dump(result, sys.stdout, indent=2, default=str)
    print()


if __name__ == "__main__":
    main()
