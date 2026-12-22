"""Compare one workbook's stored numeric series with independent solutions of the same task.

Reads formulas and the numbers already saved in each file. Never evaluates a formula,
runs workbook code or sends a file anywhere. Reports never name or quote a peer.
"""

import hashlib
import math
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from openpyxl.utils.cell import coordinate_to_tuple

from . import cohort, engine, formulas
from .xlsx import MAIN, MAX_BYTES, _sheet_parts, _xml, highlight, read_book

MODEL = engine.ASSETS / "cohort-model.json"
MAX_PEERS = 100
MAX_PEER_CELLS = 2_000_000
REASONS = {
    "template": "formula pattern differs from the one matching peers use in this position",
    "typed": "typed numbers where matching peers calculate the same series",
    "scale": "same pattern as matching peers at a different scale",
    "shape": "pattern differs from the peer consensus",
}
LIMITS = (
    "Only vertical runs of at least 12 consecutive stored numbers are compared.",
    "Groups with more than 128 same-length columns at the same starting row are skipped.",
    "The network score is a filter for shape and typed findings. Scale and template checks use rules.",
    "Formulas without a saved result, text, short runs and horizontal series are not checked.",
    "Saved results can be stale. Shared peer mistakes are invisible.",
    "Peers must solve the same task with the same inputs. Exclude the target author's other versions.",
    "A flag is evidence for review, never a confirmed error. No cells were edited.",
)


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_numbers(path):
    """Numbers saved in typed numeric cells, plus workbook-level defined names."""
    numbers, names = {}, {}
    try:
        with ZipFile(path) as archive:
            sheets = _sheet_parts(archive)
            manifest = _xml(archive.read("xl/workbook.xml"))
            for d in manifest.iter(MAIN + "definedName"):
                if d.get("localSheetId") is None and d.get("name") and d.text:
                    names[d.get("name")] = d.text.strip()
            for sheet, part in sheets.items():
                data = _xml(archive.read(part)).find(MAIN + "sheetData")
                if data is None:
                    continue
                r = 0
                for row in data.iter(MAIN + "row"):
                    r = int(row.get("r", r + 1))
                    c = 0
                    for cell in row.iter(MAIN + "c"):
                        ref = cell.get("r")
                        r_, c = coordinate_to_tuple(ref) if ref else (r, c + 1)
                        v = cell.find(MAIN + "v")
                        if cell.get("t", "n") != "n" or v is None or v.text is None:
                            continue
                        x = float(v.text)
                        if math.isfinite(x):
                            numbers[sheet, formulas.address(r_, c)] = x
    except BadZipFile as exc:
        raise ValueError("Invalid XLSX archive") from exc
    return numbers, names


def load(path):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Workbook exceeds the local size limit")
    book = read_book(path)
    return book, *read_numbers(path)


def peer_files(folder, target, out):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError("Peers must be a directory")
    root, own = folder.resolve(), Path(target).resolve()
    if out.resolve() == root or root in out.resolve().parents:
        raise ValueError("Keep peer audit output outside the peers directory")
    files = [
        p
        for p in sorted(folder.iterdir())
        if p.suffix.lower() == ".xlsx"
        and not p.name.startswith("~$")
        and not p.is_symlink()
        and p.is_file()
        and p.resolve() != own
    ]
    if len(files) > MAX_PEERS:
        raise ValueError(f"More than {MAX_PEERS} peer workbooks")
    return files


def _range(series):
    first, last = series.keys[0][1], series.keys[-1][1]
    return f"{first}:{last}"


def peer_audit(source, peers, out, model=MODEL):
    source, out = Path(source), Path(out)
    net, cut = engine.Network.load(model, cohort.FEATURES)
    if source.stat().st_size > MAX_BYTES:
        raise ValueError("Workbook exceeds the local size limit")
    before = _digest(source)
    book, numbers, names = load(source)
    target = cohort.Profile(book, numbers, names)
    files = peer_files(peers, source, out)
    profiles, unreadable, cells = [], 0, 0
    for path in files:
        try:
            p_book, p_numbers, p_names = load(path)
        except Exception:  # A malformed peer is counted, never named or retried.
            unreadable += 1
            continue
        cells += len(p_book)
        if cells > MAX_PEER_CELLS:
            raise ValueError("Peer workbooks exceed the combined cell limit")
        profiles.append(cohort.Profile(p_book, p_numbers, p_names))
    used = list(cohort.unique(target, profiles))
    checks = cohort.assess(target, used, net, cut) if len(used) >= cohort.MIN_PEERS else {}
    findings, compared = [], set()
    for j, (x, score, reason) in sorted(checks.items()):
        series = target.columns[j]
        compared.update(series.keys)
        if reason:
            item = dict(
                sheet=series.sheet,
                range=_range(series),
                cells=len(series.keys),
                reason=reason,
                explanation=REASONS.get(reason, "differs from matching peers"),
                score=score,
                uses_score=reason in ("shape", "typed"),
                peers_compared=x["peers"],
                peers_aligned=x["align"],
                peers_with_consensus_pattern=x["votes"],
                peers_with_identical_values=x["exact"],
                formula_fraction=x["fraction"],
            )
            if x.get("template_peers"):
                item.update(
                    peers_with_formula_vote=x["template_peers"],
                    peers_with_same_formula_pattern=x["template_agree"],
                    peers_with_other_formula_pattern=x["template_alternative"],
                )
            findings.append(item)
    findings.sort(key=lambda f: (-f["score"], f["sheet"], f["range"]))
    flagged = sorted(
        k for j, (_, _, reason) in checks.items() if reason for k in target.columns[j].keys
    )
    missing = sum(
        isinstance(v, str) and v.startswith("=") and k not in numbers for k, v in book.items()
    )
    result = dict(
        source=source.name,
        threshold=cut,
        peers=dict(
            files=len(files),
            unreadable=unreadable,
            duplicates_excluded=len(profiles) - len(used),
            used=len(used),
            minimum=cohort.MIN_PEERS,
        ),
        coverage=dict(
            stored_numbers=len(numbers),
            formulas_without_saved_number=missing,
            series=len(target.columns),
            compared_series=len(checks),
            cells_in_compared_series=len(compared),
            not_compared=[
                dict(sheet=s.sheet, range=_range(s))
                for j, s in enumerate(target.columns)
                if j not in checks
            ],
        ),
        limits=list(LIMITS),
        findings=findings,
        flagged_cells=len(flagged),
    )
    if len(used) < cohort.MIN_PEERS:
        result["coverage"]["note"] = f"Fewer than {cohort.MIN_PEERS} distinct readable peers."
    elif not target.columns:
        result["coverage"]["note"] = "No numeric series long enough to compare."
    elif not checks:
        result["coverage"]["note"] = "No numeric series aligned with sufficient peer support."
    out.mkdir(parents=True, exist_ok=True)
    marked = out / (source.stem + ".peers.xlsx")
    report = out / (source.stem + ".peers.json")
    if report.exists() or marked.exists():
        raise FileExistsError("Peer audit output exists. Choose a new output directory.")
    highlight(source, marked, flagged)
    if read_book(marked) != book or read_numbers(marked) != (numbers, names):
        marked.unlink()
        raise ValueError("Unexpected formula or saved value change in highlighted copy")
    if _digest(source) != before:
        raise ValueError("Source workbook changed during the peer audit")
    engine.dump(report, result)
    return result
