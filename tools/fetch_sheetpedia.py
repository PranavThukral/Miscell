#!/usr/bin/env python3
"""Fetch and sample the Sheetpedia corpus (tianzl66/Sheetpedia_xlsx, CC BY-SA 4.0).

Stdlib only. Three steps, each resumable/idempotent:

  download  stream the single tar.gz from the Hugging Face Hub with HTTP Range
            resume, then verify byte size and the LFS sha256 oid.
  index     stream the archive (no extraction) and write one JSON line per member:
            source, original IDs, sha256, sheet count, formula counts, generator.
  extract   pick a diverse, deduplicated sample of formula-bearing workbooks
            (ExcelForum + FUSE; Enron excluded) and write them with sanitized
            names plus a manifest for the importer.

Workbooks are only read as zip/XML here; nothing is executed or opened in Excel.
The files are for local research use and must not be redistributed or committed.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import datetime as dt
import hashlib
import io
import json
import random
import re
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = "tianzl66/Sheetpedia_xlsx"
REVISION = "8d0e9c1d5f68e2389094bf739b1b7345a6822dee"
FILENAME = "pii_processed_xlsx_0929.tar.gz"
EXPECTED_SIZE = 3_685_795_647
EXPECTED_SHA256 = "e4b3fd585cf9e3603c04b872df8348d759b24e1d11596bdc7cd484205fd54c99"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILENAME}"

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "outputs" / "scale" / "sheetpedia"
DOWNLOADS = WORK / "downloads"
ARCHIVE = DOWNLOADS / FILENAME
INDEX = WORK / "index.jsonl"
OUT = ROOT / "outputs" / "scale" / "source" / "sheetpedia"

CHUNK = 4 << 20
MAX_MEMBER = 64 << 20          # skip archive members larger than this
MAX_UNZIPPED = 256 << 20       # zip-bomb guard per workbook (sum of parts read)

EF_RE = re.compile(r"^(?P<att>\d+)d(?P<ts>\d{9,10})-(?P<slug>.+)\.xlsx$", re.I)
EF_NOTS_RE = re.compile(r"^(?P<att>\d+)-(?P<slug>.+)\.xlsx$", re.I)   # attachment id without post timestamp
UUID_RE = re.compile(r"^(?P<uuid>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.xlsx$", re.I)
ENRON_RE = re.compile(r"^(?:backup of )?(?P<owner>[a-z][a-z0-9_.'\-]*?)__(?P<num>\d+)__(?P<name>.+)\.xlsx$", re.I)
F_RE = re.compile(rb"<(?:\w+:)?f[ >/]")
FTEXT_RE = re.compile(rb"<c [^>]*?r=\"([A-Z]+\d+)\"[^>]*><(?:\w+:)?f(?: [^>]*)?>([^<]*)</")
SHEET_RE = re.compile(rb"<(?:\w+:)?sheet [^>]*?name=\"([^\"]*)\"")
APP_RE = re.compile(rb"<Application>([^<]*)</Application>")
FUNC_RE = re.compile(r"\b([A-Z][A-Z0-9.]*)\(")
# Trailing filename noise on forum slugs ("...-solution-1-", "...-copy", "...-v2") that marks
# re-uploads of the same thread workbook.
DERIVED_TAIL_RE = re.compile(r"(?:-+(?:copy|solution|solved|answer|updated|revised|new|final|fixed|v?\d{1,2}|edit(?:ed)?))+-*$")


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# --------------------------------------------------------------------------- download
def download(args: argparse.Namespace) -> None:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    part = ARCHIVE.with_suffix(ARCHIVE.suffix + ".part")
    if ARCHIVE.exists() and ARCHIVE.stat().st_size == EXPECTED_SIZE and not args.reverify:
        log(f"archive present ({EXPECTED_SIZE} bytes); use --reverify to re-hash")
        return
    if ARCHIVE.exists():
        ARCHIVE.rename(part)
    attempts = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= EXPECTED_SIZE:
            break
        req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-", "User-Agent": "miscell-fetch/1"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "ab") as fh:
                if have and resp.status != 206:
                    raise RuntimeError(f"server ignored Range (status {resp.status})")
                done, t0, last = have, time.time(), time.time()
                while chunk := resp.read(CHUNK):
                    fh.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 15:
                        rate = (done - have) / (time.time() - t0) / 1e6
                        log(f"{done / 1e9:.2f}/{EXPECTED_SIZE / 1e9:.2f} GB  {rate:.1f} MB/s")
                        last = time.time()
            attempts = 0
        except Exception as exc:  # network hiccup: resume from current offset
            attempts += 1
            log(f"download error ({exc!r}); retry {attempts}")
            if attempts > 20:
                raise
            time.sleep(min(60, 2 ** attempts))
    size = part.stat().st_size
    if size != EXPECTED_SIZE:
        raise SystemExit(f"size mismatch: {size} != {EXPECTED_SIZE}")
    log("hashing")
    h = hashlib.sha256()
    with open(part, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    if h.hexdigest() != EXPECTED_SHA256:
        raise SystemExit(f"sha256 mismatch: {h.hexdigest()}")
    part.rename(ARCHIVE)
    (WORK / "download.json").write_text(json.dumps({
        "repo": f"https://huggingface.co/datasets/{REPO}",
        "code": "https://github.com/TTtianTT/Sheetpedia",
        "revision": REVISION, "file": FILENAME, "url": URL,
        "bytes": EXPECTED_SIZE, "sha256": EXPECTED_SHA256, "license": "CC BY-SA 4.0",
        "downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    log("archive verified")


# --------------------------------------------------------------------------- index
def classify(base: str) -> dict:
    if m := EF_RE.match(base):
        ts = int(m["ts"])
        return {"source": "excelforum", "orig_id": m["att"], "post_ts": ts,
                "year": dt.datetime.fromtimestamp(ts, dt.timezone.utc).year, "slug": m["slug"]}
    if m := UUID_RE.match(base):
        return {"source": "fuse", "orig_id": m["uuid"].lower()}
    if m := EF_NOTS_RE.match(base):
        return {"source": "excelforum", "orig_id": m["att"], "slug": m["slug"]}
    if m := ENRON_RE.match(base):
        return {"source": "enron", "orig_id": f"{m['owner']}__{m['num']}", "slug": m["name"]}
    return {"source": "other"}


def inspect_xlsx(data: bytes) -> dict:
    info: dict = {"ok": False}
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        info["err"] = "badzip"
        return info
    names = zf.namelist()
    if any(n.startswith("/") or ".." in n.split("/") for n in names):
        info["err"] = "unsafe-path"
        return info
    if sum(i.file_size for i in zf.infolist()) > MAX_UNZIPPED:
        info["err"] = "too-large-unzipped"
        return info
    try:
        wb = zf.read("xl/workbook.xml")
    except KeyError:
        info["err"] = "no-workbook"
        return info
    info["sheet_names"] = [s.decode("utf-8", "replace") for s in SHEET_RE.findall(wb)]
    info["defined_names"] = wb.count(b"<definedName ")
    info["vba"] = any(n.lower().endswith("vbaproject.bin") for n in names)
    info["external_links"] = sum(n.startswith("xl/externalLinks/") and n.endswith(".xml") for n in names)
    info["charts"] = sum(n.startswith("xl/charts/chart") for n in names)
    info["pivots"] = sum(n.startswith("xl/pivotTables/") for n in names)
    info["tables"] = sum(n.startswith("xl/tables/table") for n in names)
    if "docProps/app.xml" in names:
        m = APP_RE.search(zf.read("docProps/app.xml"))
        info["app"] = m[1].decode("utf-8", "replace") if m else None
    formulas, cells, funcs, fp = 0, 0, collections.Counter(), hashlib.sha256()
    for n in sorted(names):
        if not (n.startswith("xl/worksheets/sheet") and n.endswith(".xml")):
            continue
        xml = zf.read(n)
        cells += xml.count(b"<c ")
        if n_f := len(F_RE.findall(xml)):
            formulas += n_f
            for ref, text in FTEXT_RE.findall(xml):
                fp.update(ref + b"=" + text + b"\n")
                for fn in FUNC_RE.findall(text.decode("utf-8", "replace")):
                    funcs[fn] += 1
            info["shared_or_array_f"] = info.get("shared_or_array_f", 0) + xml.count(b"t=\"shared\"")
        fp.update(b"|" + n.encode())
    info.update(ok=True, formula_cells=formulas, cells=cells, funcs=dict(funcs.most_common(12)),
                distinct_funcs=len(funcs), formula_fp=fp.hexdigest() if formulas else None)
    return info


def index(args: argparse.Namespace) -> None:
    if not ARCHIVE.exists():
        raise SystemExit("run `download` first")
    tmp = INDEX.with_suffix(".jsonl.part")
    n = 0
    t0 = time.time()
    with tarfile.open(ARCHIVE, mode="r|gz") as tf, open(tmp, "w", encoding="utf-8") as out:
        for m in tf:
            if not m.isfile():
                continue
            base = m.name.rsplit("/", 1)[-1]
            rec = {"member": m.name, "bytes": m.size, **classify(base)}
            if not base.lower().endswith(".xlsx"):
                rec["err"] = "not-xlsx"
            elif m.size > MAX_MEMBER:
                rec["err"] = "member-too-large"
            else:
                data = tf.extractfile(m).read()
                rec["sha256"] = hashlib.sha256(data).hexdigest()
                rec.update(inspect_xlsx(data))
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 10000 == 0:
                log(f"indexed {n} members ({time.time() - t0:.0f}s)")
    tmp.replace(INDEX)
    log(f"index complete: {n} members -> {INDEX}")


# --------------------------------------------------------------------------- select + extract
def load_index() -> list[dict]:
    with open(INDEX, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    for r in rows:  # re-derive source/IDs so classifier fixes apply without re-indexing
        for k in ("source", "orig_id", "post_ts", "year", "slug"):
            r.pop(k, None)
        r.update(classify(r["member"].rsplit("/", 1)[-1]))
    # Attachment IDs grow over time: date the timestamp-less ExcelForum files by
    # the nearest dated attachment ID.
    dated = sorted((int(r["orig_id"]), r["year"]) for r in rows if r.get("year"))
    keys = [d[0] for d in dated]
    for r in rows:
        if r["source"] == "excelforum" and "year" not in r and dated:
            i = min(bisect.bisect_left(keys, int(r["orig_id"])), len(dated) - 1)
            r["year"], r["year_estimated"] = dated[i][1], True
    return rows


def size_band(n: int) -> str:
    return "f1-4" if n < 5 else "f5-49" if n < 50 else "f50-499" if n < 500 else "f500+"


def select(rows: list[dict], target: int, seed: int) -> tuple[list[dict], collections.Counter]:
    why = collections.Counter()
    seen_sha, seen_fp, seen_ef, seen_slug, cands = set(), set(), set(), set(), []
    # Deterministic order so dedup keeps the earliest-posted / lowest-id copy.
    rows = sorted(rows, key=lambda r: (r.get("post_ts") or 0, r.get("orig_id") or "", r["member"]))
    for r in rows:
        if r["source"] not in ("excelforum", "fuse"):
            why[f"excluded-source:{r['source']}"] += 1
            continue
        if not r.get("ok"):
            why[f"invalid:{r.get('err')}"] += 1
            continue
        if not r.get("formula_cells"):
            why["no-formulas"] += 1
            continue
        if r["sha256"] in seen_sha:
            why["dup-sha256"] += 1
            continue
        seen_sha.add(r["sha256"])
        if r["source"] == "excelforum":
            if r["orig_id"] in seen_ef:
                why["dup-attachment-id"] += 1
                continue
            seen_ef.add(r["orig_id"])
            stem = DERIVED_TAIL_RE.sub("", r["slug"].lower())
            if len(stem) >= 25:  # short stems ("help-book1") are too generic to mean "same thread"
                if stem in seen_slug:
                    why["dup-derived-thread-upload"] += 1
                    continue
                seen_slug.add(stem)
        # Same sheet layout + identical formulas at identical addresses = derived copy.
        if r["formula_cells"] >= 3:
            if r["formula_fp"] in seen_fp:
                why["dup-formula-fingerprint"] += 1
                continue
            seen_fp.add(r["formula_fp"])
        cands.append(r)
    why["candidates"] = len(cands)

    # Stratify: source x (forum year | -) x formula-count band, round-robin across strata.
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in cands:
        era = str(r.get("year")) if r["source"] == "excelforum" else "-"
        strata[(r["source"], era, size_band(r["formula_cells"]))].append(r)
    for v in strata.values():
        rng.shuffle(v)
    # Split the target between sources in proportion to sqrt(pool size) so the
    # smaller source is not swamped, then round-robin inside each source.
    pools = collections.Counter(r["source"] for r in cands)
    w = {s: pools[s] ** 0.5 for s in pools}
    quota = {s: min(pools[s], round(target * w[s] / sum(w.values()))) for s in pools}
    short = target - sum(quota.values())
    for s in sorted(pools, key=lambda s: -pools[s]):
        add = min(short, pools[s] - quota[s])
        quota[s] += add
        short -= add
    picked: list[dict] = []
    for src, q in quota.items():
        keys = sorted(k for k in strata if k[0] == src)
        got = 0
        while got < q:
            progressed = False
            for k in keys:
                if strata[k] and got < q:
                    picked.append(strata[k].pop())
                    got += 1
                    progressed = True
            if not progressed:
                break
    return picked, why


def out_name(r: dict) -> str:
    if r["source"] == "excelforum":
        return f"excelforum/ef_{r['orig_id']}.xlsx"
    return f"fuse/fuse_{r['orig_id']}.xlsx"


def extract(args: argparse.Namespace) -> None:
    rows = load_index()
    sheet_hist = collections.Counter(min(len(r.get("sheet_names") or []), 5) for r in rows if r.get("ok"))
    picked, why = select(rows, args.target, args.seed)
    want = {r["member"]: r for r in picked}
    for sub in ("excelforum", "fuse"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    written = 0
    with tarfile.open(ARCHIVE, mode="r|gz") as tf:
        for m in tf:
            r = want.get(m.name)
            if r is None or not m.isfile():
                continue
            data = tf.extractfile(m).read()
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise SystemExit(f"hash changed for {m.name}")
            dest = OUT / out_name(r)
            dest.resolve().relative_to(OUT.resolve())  # refuses anything escaping OUT
            dest.write_bytes(data)
            written += 1
    if written != len(picked):
        raise SystemExit(f"wrote {written} of {len(picked)} selected workbooks")

    with open(OUT / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for r in sorted(picked, key=out_name):
            fh.write(json.dumps({
                "path": out_name(r), "source": r["source"], "orig_id": r["orig_id"], "archive_member": r["member"],
                "sha256": r["sha256"], "bytes": r["bytes"], "sheets": len(r["sheet_names"]),
                "sheet_names": r["sheet_names"], "formula_cells": r["formula_cells"],
                "distinct_funcs": r["distinct_funcs"], "top_funcs": r["funcs"], "year": r.get("year"),
                "year_estimated": r.get("year_estimated", False), "slug": r.get("slug"),
                "app": r.get("app"), "vba": r["vba"], "external_links": r["external_links"],
            }, ensure_ascii=False) + "\n")
    with open(OUT / "SHA256SUMS", "w", encoding="utf-8", newline="\n") as fh:
        for r in sorted(picked, key=out_name):
            fh.write(f"{r['sha256']}  {out_name(r)}\n")

    by_src = collections.Counter(r["source"] for r in picked)
    summary = {
        "corpus": f"https://huggingface.co/datasets/{REPO}", "revision": REVISION, "archive_sha256": EXPECTED_SHA256,
        "license": "CC BY-SA 4.0 (local research use; do not redistribute or commit)",
        "seed": args.seed, "target": args.target, "selected": len(picked), "by_source": by_src,
        "by_source_year": collections.Counter(f"{r['source']}:{r.get('year', '-')}" for r in picked),
        "by_formula_band": collections.Counter(size_band(r["formula_cells"]) for r in picked),
        "multi_sheet_selected": sum(len(r["sheet_names"]) > 1 for r in picked),
        "archive_members": len(rows),
        "archive_by_source": collections.Counter(r["source"] for r in rows),
        "archive_with_formulas_by_source": collections.Counter(r["source"] for r in rows if r.get("formula_cells")),
        "archive_sheet_count_hist(5=5+)": dict(sorted(sheet_hist.items())),
        "filter_counts": why,
    }
    (WORK / "selection_summary.json").write_text(json.dumps(summary, indent=2, default=dict))
    (OUT / "README.md").write_text(
        "# Sheetpedia sample (local only)\n\n"
        f"{len(picked)} formula-bearing .xlsx workbooks sampled from Sheetpedia "
        f"({REPO} @ {REVISION[:10]}, CC BY-SA 4.0) by tools/fetch_sheetpedia.py.\n"
        "ExcelForum (`ef_<attachment id>`) and FUSE (`fuse_<uuid>`) only; Enron excluded.\n"
        "Do not redistribute or commit. `manifest.jsonl` has provenance per file; "
        "`SHA256SUMS` verifies them.\n", encoding="utf-8")
    log(json.dumps({"selected": len(picked), **by_src}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--reverify", action="store_true")
    sub.add_parser("index")
    e = sub.add_parser("extract")
    e.add_argument("--target", type=int, default=12000)
    e.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()
    {"download": download, "index": index, "extract": extract}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
