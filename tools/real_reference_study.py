"""Paired stress test on reserved public layouts with an injected cross-sheet reference error.

Choose the run and edit using the original workbook only, then evaluate both detectors.
The one-cell and run variants use the same shift on an existing reference. There is no
assumption that the original file was correct. This test measures new detections only.
"""

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from openpyxl.formula import Tokenizer
from openpyxl.formula.tokenizer import Token

from miscell import bulk, challenge, corpus, formulas, pretrain
from tools.study_consolidation import aggregate, flags, hashes, paired

CACHE = Path("outputs/scale/cache")
SPLIT = Path("outputs/research/locked-split.json")
PROVENANCE = Path("outputs/robust/clean-start/provenance.json")
LIMIT = 10000


def _valid(v):
    return type(v) in (int, float) or isinstance(v, str) and v.startswith("=")


def _runs(book):
    # All contiguous copies, including lines with no parallel run to support a vote.
    cells = {}
    for (s, a), v in book.items():
        if not isinstance(v, str) or not v.startswith("=") or "!" not in v:
            continue
        r, c = formulas.split_address(a)
        parsed = formulas.parse(v, r, c)
        if parsed.supported and any(ref.sheet and ref.area == 1 for ref in parsed.refs):
            cells[s, r, c] = parsed
    for (s, r, c), p in sorted(cells.items()):
        for dr, dc in ((1, 0), (0, 1)):
            before = cells.get((s, r - dr, c - dc))
            if before and before.template == p.template:
                continue
            keys = []
            i, j = r, c
            while (q := cells.get((s, i, j))) and q.template == p.template:
                keys.append((s, formulas.address(i, j)))
                i += dr
                j += dc
            if len(keys) >= 3:
                yield keys, p


def _shift(text, ordinal, dr, dc, sheets, book):
    tokens = Tokenizer(text).items
    # Refuse to change anything else, including whitespace or quoted text.
    if "=" + "".join(t.value for t in tokens) != text:
        return None
    operands = [t for t in tokens if t.type == Token.OPERAND and t.subtype == Token.RANGE]
    if ordinal >= len(operands):
        return None
    ref, _ = formulas.parse_ref(operands[ordinal].value)
    if ref is None or not ref.sheet or ref.area != 1:
        return None
    moved = replace(ref, r1=ref.r1 + dr, r2=ref.r2 + dr, c1=ref.c1 + dc, c2=ref.c2 + dc)
    if not moved.in_bounds():
        return None
    sheet = sheets.get(ref.sheet.casefold())
    if not all(_valid(book.get((sheet, formulas.address(q.r1, q.c1)))) for q in (ref, moved)):
        return None
    operands[ordinal].value = (
        operands[ordinal].value.rpartition("!")[0] + "!" + moved.to_a1().rpartition("!")[2]
    )
    return "=" + "".join(t.value for t in tokens)


def inject(book, seed):
    rng = random.Random(seed)
    sheets = {s.casefold(): s for s, _ in book}
    runs = list(_runs(book))
    rng.shuffle(runs)
    for keys, p in runs:
        options = [
            (i, dr, dc)
            for i, ref in enumerate(p.refs)
            if ref.sheet and ref.sheet.casefold() != keys[0][0].casefold() and ref.area == 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        ]
        rng.shuffle(options)
        for option in options:
            edits = {}
            for k in keys:
                value = _shift(book[k], *option, sheets, book)
                if not value:
                    break
                edits[k] = value
            else:
                kind = (
                    "multiple_sheets"
                    if len({r.sheet.casefold() for r in p.refs if r.sheet}) >= 2
                    else "one_source_sheet"
                )
                return edits, rng.choice(keys), kind
    return None


def select(job):
    layout, books = job
    for rec in sorted(books, key=lambda r: r["id"]):
        book = bulk.load_book(CACHE, rec)
        if len(book) > LIMIT or corpus.fingerprint(book) != layout:
            continue
        item = inject(book, int(layout, 16))
        if item is None:
            continue
        return book, *item
    return None


def one(job):
    trial = select(job)
    if trial is None:
        return None
    book, edits, key, kind = trial
    before = flags(book)
    single = paired(before, flags(book | {key: edits[key]}), {key})
    repeated = paired(before, flags(book | edits), set(edits))
    return single, repeated, kind


def candidates(*, reserved=True):
    p = json.loads(PROVENANCE.read_bytes())
    locked = json.loads(SPLIT.read_bytes())
    excluded = {v[field] for v in p["books"] for field in ("layout", "actual_layout")}
    excluded.update(k for group in locked.values() for k in group)
    if not reserved:
        excluded.update(p["external_exclusions"]["layouts"])
    ids = {v["id"] for v in p["books"]}
    groups = defaultdict(list)
    for rec in bulk.records(CACHE):
        layout = rec["layout"]
        if (
            challenge.reserved(layout) == reserved
            and layout not in excluded
            and rec["id"] not in ids
            and rec["cells"] <= LIMIT
            and rec["formulas"] >= 3
        ):
            groups[layout].append(rec)
    return sorted(groups.items())


def run(out, workers):
    if out.exists():
        raise FileExistsError(out)
    stamp = hashes()
    groups = candidates()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for r in pool.map(one, groups, chunksize=2) if r is not None]
    if stamp != hashes():
        raise ValueError("Scoring code changed")
    result = {
        "protocol": "One original per qualifying reserved layout. Unmatched original flags are unknown. Count newly flagged edits only. Numeric or formula precedents required before and after the shift. No formulas executed.",
        "sha256": stamp,
        "source_manifest": pretrain.digest(CACHE / "manifest.jsonl"),
        "provenance": pretrain.digest(PROVENANCE),
        "max_cells": LIMIT,
        "screened_layouts": len(groups),
        "eligible_layouts": len(rows),
    }
    for j, k in enumerate(("single", "repeated")):
        report = aggregate((v[j], v[2], "public", k) for v in rows)
        result[k] = report["by_kind"]
        result[k]["all"] = report["counts"]
        print(k, dict(result[k]["all"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    run(a.out, a.workers)
