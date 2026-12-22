"""Fetch public real-world spreadsheet corpora for Miscell scale training.

Run with an isolated interpreter that has ``requests``, ``py7zr`` and ``olefile``:

    python -I tools/fetch_large_corpus.py all --fuse-volumes 60

Datasets (in dedup order):
  enron  Hermans & Murphy-Hill, "Enron's Spreadsheets and Related Emails", ICSE 2015.
         figshare 10.6084/m9.figshare.1221767, file spreadsheets.7z.
  euses  Fisher & Rothermel, EUSES Spreadsheet Corpus (tera-PROMISE copy).
         Zenodo 10.5281/zenodo.581673. Only the curated ``<category>/processed/`` files.
  fuse   Barik et al., "FUSE: A Reproducible, Extendable, Internet-scale Corpus of
         Spreadsheets", MSR 2015. Zenodo 10.5281/zenodo.581678. The 9.4 GB zip holds a
         140-volume 7z; only the volumes needed are range-fetched (see FUSE_* below).

Workbooks are inspected as bytes only (OLE/BIFF records and OOXML parts). Nothing is
opened in Excel and no macro or formula is executed. A file is kept when it is a
readable, unencrypted XLS or XLSX with at least one stored formula and its exact bytes
have not already been kept by an earlier dataset. Downloads and archive staging live in
``<root>/downloads``; kept files, manifests and ``summary.json`` go to ``<root>/source``.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import lzma
import re
import shutil
import struct
import sys
import tarfile
import time
import zipfile
import zlib
from pathlib import Path

import olefile
import py7zr
import requests

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "scale"
DATASETS = ("enron", "euses", "fuse")
MAX_BYTES = 64 << 20  # skip workbooks larger than this
MAX_PART = 256 << 20  # cap on any single decompressed OOXML part
UA = {"User-Agent": "miscell-corpus-fetch/1.0 (research; static analysis only)"}

ENRON_URL = "https://ndownloader.figshare.com/files/3242531"
ENRON_MD5 = "188ec98d04c83a4725d9205cc75ce5a2"

EUSES_RECORD = "https://zenodo.org/api/records/581673"
EUSES_PARTS = {  # name -> md5 published in the Zenodo record
    "cs101": "2b61535762f9eb64e649f86517dfa18c",
    "database": "8e84e96dcf61de5d5bcec33e34e8c22e",
    "filby": "f22769202591aa52a97f00d0ddd00bdc",
    "financial": "eacdc4d2a7e8e90f736dd5efcd8accc3",
    "forms3": "0e21805c5061315c59b8b34ac518fd07",
    "grades": "90a21de1c33559fa0c13f4315458ba92",
    "homework": "d726ba7d14a6e90ff9711c81947b2e62",
    "inventory": "ee2bd891518c5e808753cba21fed1b3d",
    "jackson": "b7dfa0e1fe268a09e39d6d0edaec1185",
    "modeling": "f40b3f12b682b5f64067e6654fab4adb",
    "personal": "45f719d32dc060040292745b954060ac",
}

FUSE_URL = "https://zenodo.org/api/records/581678/files/fuse.zip/content"
FUSE_ZIP_SIZE = 9392830118
FUSE_ZIP_MD5 = "13e955c44f0b77d1c36088c0bbb3366d"  # whole zip; volumes are CRC-checked
VOL = 1 << 26  # every FUSE.7z.NNN except the last is 64 MiB
# Layout read from the 7z end header in FUSE.7z.140 (one LZMA2 coder, dict 16 MiB, per
# folder). Folder 0 starts with fuse-bin.analysis.dedup.json.gz (per-file Common Crawl
# metadata). Folder 1 is a single file, fuse-cc-binaries.tar.gz, holding the binaries.
FUSE_META_START, FUSE_META_SIZE, FUSE_META_CRC = 32, 222995401, 3383780506
FUSE_BIN_START, FUSE_BIN_PACKED = 1279666563, 6806821219
FUSE_META_VOLS = range(1, 5)
FUSE_FIRST_BIN_VOL = FUSE_BIN_START // VOL + 1  # 20
FUSE_LAST_VOL = 140
CHUNK = 4 << 20

FORMULA_RECORDS = {0x0006, 0x0206, 0x0406}  # BIFF FORMULA (BIFF5/8, BIFF3, BIFF4)
OOXML_FORMULA = re.compile(rb"<(?:[A-Za-z_][\w.-]*:)?f[\s>/]")
RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
            *(f"lpt{i}" for i in range(1, 10))}


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


# --------------------------------------------------------------------------- inspection

def inspect(data: bytes) -> dict:
    """Classify workbook bytes without executing anything."""
    if len(data) > MAX_BYTES:
        return {"reason": "too-large"}
    if data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return inspect_ole(data)
    if data.startswith(b"PK\x03\x04"):
        return inspect_ooxml(data)
    return {"reason": "not-workbook"}


def inspect_ole(data: bytes) -> dict:
    try:
        with olefile.OleFileIO(io.BytesIO(data)) as ole:
            if ole.exists("EncryptionInfo"):
                return {"reason": "encrypted"}
            name = "Workbook" if ole.exists("Workbook") else "Book" if ole.exists("Book") else None
            if name is None:
                return {"reason": "not-workbook"}
            if ole.get_size(name) > MAX_PART:
                return {"reason": "too-large"}
            stream = ole.openstream(name).read()
            vba = ole.exists("_VBA_PROJECT_CUR")
    except Exception:
        return {"reason": "corrupt"}
    if len(stream) < 8 or struct.unpack_from("<H", stream)[0] not in (0x0809, 0x0409, 0x0209):
        return {"reason": "corrupt"}
    formulas, pos, size = 0, 0, len(stream)
    while pos + 4 <= size:
        kind, length = struct.unpack_from("<HH", stream, pos)
        if kind == 0x002F:  # FILEPASS
            return {"reason": "encrypted"}
        if kind in FORMULA_RECORDS:
            formulas += 1
        pos += 4 + length
    if not formulas:
        return {"reason": "no-formulas"}
    return {"kind": "xls", "formulas": formulas, "vba": vba}


def inspect_ooxml(data: bytes) -> dict:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
            names = {i.filename.lower() for i in infos}
            if "xl/workbook.bin" in names:
                return {"reason": "xlsb"}
            if "xl/workbook.xml" not in names:
                return {"reason": "not-workbook"}
            if "xl/vbaproject.bin" in names:
                return {"reason": "xlsm"}
            formulas = 0
            for info in infos:
                low = info.filename.lower()
                if not (low.startswith("xl/worksheets/") and low.endswith(".xml")):
                    continue
                if info.file_size > MAX_PART:
                    return {"reason": "too-large"}
                tail = b""
                with zf.open(info) as part:
                    read = 0
                    while chunk := part.read(1 << 20):
                        read += len(chunk)
                        if read > MAX_PART:
                            return {"reason": "too-large"}
                        buf = tail + chunk
                        formulas += sum(1 for m in OOXML_FORMULA.finditer(buf) if m.end() > len(tail))
                        tail = buf[-64:]
    except Exception:
        return {"reason": "corrupt"}
    if not formulas:
        return {"reason": "no-formulas"}
    return {"kind": "xlsx", "formulas": formulas, "vba": False}


# --------------------------------------------------------------------------- output

def safe_part(text: str, limit: int = 100) -> str:
    text = re.sub(r"[^A-Za-z0-9._ -]+", "_", text).strip(" .") or "_"
    stem, dot, ext = text.rpartition(".")
    if not dot:
        stem, ext = text, ""
    if len(text) > limit:
        stem = stem[: limit - len(ext) - 1].rstrip(" .")
    if stem.split(".")[0].lower() in RESERVED:
        stem = "_" + stem
    return f"{stem}.{ext}" if ext else stem


class Writer:
    """Writes kept workbooks for one dataset and its manifest."""

    def __init__(self, root: Path, dataset: str):
        self.source = root / "source"
        self.base = self.source / dataset
        self.dataset = dataset
        if self.base.exists():
            shutil.rmtree(self.base)
        self.base.mkdir(parents=True)
        self.seen = load_earlier_hashes(self.source, dataset)
        self.used: set[str] = set()
        self.records: list[dict] = []
        self.rejects: dict[str, int] = {}
        self.examined = 0

    def offer(self, data: bytes, rel_parts: list[str], meta: dict) -> None:
        self.examined += 1
        info = inspect(data)
        if "kind" not in info:
            self.reject(info["reason"])
            return
        digest = hashlib.sha256(data).hexdigest()
        if digest in self.seen:
            self.reject("exact-duplicate")
            return
        self.seen.add(digest)
        parts = [safe_part(p) for p in rel_parts]
        stem = parts[-1].rsplit(".", 1)[0] if "." in parts[-1] else parts[-1]
        parts[-1] = f"{stem}.{info['kind']}"
        rel = "/".join(parts)
        if rel.lower() in self.used:
            parts[-1] = f"{stem}__{digest[:10]}.{info['kind']}"
            rel = "/".join(parts)
        self.used.add(rel.lower())
        path = self.base.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.records.append({
            "dataset": self.dataset, "path": f"{self.dataset}/{rel}", "sha256": digest,
            "bytes": len(data), "kind": info["kind"], "formulas": info["formulas"],
            "vba": info["vba"], **meta,
        })

    def reject(self, reason: str) -> None:
        self.rejects[reason] = self.rejects.get(reason, 0) + 1

    def finish(self, extra: dict) -> dict:
        manifest = self.source / f"manifest-{self.dataset}.jsonl"
        with manifest.open("w", encoding="utf-8", newline="\n") as out:
            for rec in self.records:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats = {
            "examined": self.examined, "kept": len(self.records),
            "kept_xls": sum(r["kind"] == "xls" for r in self.records),
            "kept_xlsx": sum(r["kind"] == "xlsx" for r in self.records),
            "kept_with_vba": sum(r["vba"] for r in self.records),
            "kept_bytes": sum(r["bytes"] for r in self.records),
            "formula_cells": sum(r["formulas"] for r in self.records),
            "rejected": dict(sorted(self.rejects.items())), **extra,
        }
        stats_path = self.source / f"stats-{self.dataset}.json"
        stats_path.write_text(json.dumps(stats, indent=2) + "\n", "utf-8")
        summary = {d: json.loads((self.source / f"stats-{d}.json").read_text("utf-8"))
                   for d in DATASETS if (self.source / f"stats-{d}.json").exists()}
        summary["total_kept"] = sum(v["kept"] for v in summary.values())
        (self.source / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
        log(self.dataset, json.dumps(stats))
        return stats


def load_earlier_hashes(source: Path, dataset: str) -> set[str]:
    seen: set[str] = set()
    for earlier in DATASETS[: DATASETS.index(dataset)]:
        manifest = source / f"manifest-{earlier}.jsonl"
        if manifest.exists():
            for line in manifest.read_text("utf-8").splitlines():
                seen.add(json.loads(line)["sha256"])
    return seen


# --------------------------------------------------------------------------- downloads

def file_digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, md5: str) -> Path:
    if dest.exists() and file_digest(dest, "md5") == md5:
        return dest
    part = dest.with_name(dest.name + ".part")
    for attempt in range(8):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {**UA, "Range": f"bytes={have}-"} if have else UA
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with part.open(mode) as out:
                    for block in r.iter_content(1 << 20):
                        out.write(block)
            break
        except requests.RequestException as exc:
            log("retry", url, exc)
            time.sleep(5 * (attempt + 1))
    if file_digest(part, "md5") != md5:
        raise SystemExit(f"MD5 mismatch for {url}")
    part.replace(dest)
    return dest


def get_range(session: requests.Session, url: str, start: int, end: int) -> bytes:
    for attempt in range(10):
        try:
            r = session.get(url, headers={**UA, "Range": f"bytes={start}-{end - 1}"}, timeout=180)
            if r.status_code == 206 and len(r.content) == end - start:
                return r.content
            log("bad range response", r.status_code, len(r.content), start, end)
        except requests.RequestException as exc:
            log("range retry", start, exc)
        time.sleep(min(60, 5 * (attempt + 1)))
    raise SystemExit(f"could not fetch bytes {start}-{end} of {url}")


# --------------------------------------------------------------------------- enron

def fetch_enron(root: Path) -> dict:
    down = root / "downloads" / "enron"
    down.mkdir(parents=True, exist_ok=True)
    archive = download(ENRON_URL, down / "spreadsheets.7z", ENRON_MD5)
    staging = down / "extract"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    with py7zr.SevenZipFile(archive) as sz:
        names = [n for n in sz.getnames()]
        bad = [n for n in names if any(c in n for c in '/\\:') or n.strip(". ") == ""]
        if bad:
            raise SystemExit(f"unexpected paths in Enron archive: {bad[:5]}")
        log("enron: extracting", len(names), "members to staging")
        sz.extractall(path=staging)
    w = Writer(root, "enron")
    for name in sorted(names):
        path = staging / name
        if not path.is_file():
            continue
        owner = name.split("__", 1)[0]
        w.offer(path.read_bytes(), [name], {
            "original": name, "owner": owner, "source_archive": "spreadsheets.7z",
            "source_url": ENRON_URL, "source_doi": "10.6084/m9.figshare.1221767",
        })
    shutil.rmtree(staging)
    return w.finish({"archive_md5": ENRON_MD5, "archive_sha256": file_digest(archive, "sha256"),
                     "archive_members": len(names)})


# --------------------------------------------------------------------------- euses

def fetch_euses(root: Path) -> dict:
    down = root / "downloads" / "euses"
    down.mkdir(parents=True, exist_ok=True)
    w = Writer(root, "euses")
    archives = {}
    for name, md5 in EUSES_PARTS.items():
        url = f"{EUSES_RECORD}/files/{name}.zip/content"
        path = download(url, down / f"{name}.zip", md5)
        archives[name] = {"md5": md5, "sha256": file_digest(path, "sha256")}
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                parts = info.filename.replace("\\", "/").split("/")
                if info.is_dir() or len(parts) < 3 or parts[1] != "processed":
                    continue
                if any(p in ("", ".", "..") for p in parts) or info.file_size > MAX_BYTES:
                    w.reject("unsafe-or-large-member")
                    continue
                w.offer(zf.read(info), [name, *parts[2:]], {
                    "original": info.filename, "category": name,
                    "source_archive": f"{name}.zip", "source_url": url,
                    "source_doi": "10.5281/zenodo.581673",
                })
    return w.finish({"archives": archives})


# --------------------------------------------------------------------------- fuse

class FuseVolumes:
    """Range-fetches FUSE.7z.NNN members of fuse.zip and caches them inflated."""

    def __init__(self, root: Path, workers: int):
        self.dir = root / "downloads" / "fuse"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.pool = cf.ThreadPoolExecutor(workers)
        self.entries = self.read_directory()

    def read_directory(self) -> dict[int, dict]:
        cache = self.dir / "fuse-zip-directory.json"
        if cache.exists():
            return {int(k): v for k, v in json.loads(cache.read_text("utf-8")).items()}
        tail_len = 1 << 16
        tail = get_range(self.session, FUSE_URL, FUSE_ZIP_SIZE - tail_len, FUSE_ZIP_SIZE)
        loc = tail.rfind(b"PK\x06\x07")  # zip64 end-of-central-directory locator
        (eocd64,) = struct.unpack_from("<Q", tail, loc + 8)
        rec = get_range(self.session, FUSE_URL, eocd64, eocd64 + 56)
        cd_size, cd_offset = struct.unpack_from("<QQ", rec, 40)
        cd = get_range(self.session, FUSE_URL, cd_offset, cd_offset + cd_size)
        entries, pos = {}, 0
        while pos + 46 <= len(cd) and cd[pos:pos + 4] == b"PK\x01\x02":
            method, = struct.unpack_from("<H", cd, pos + 10)
            crc, csize, usize = struct.unpack_from("<III", cd, pos + 16)
            nlen, elen, clen = struct.unpack_from("<HHH", cd, pos + 28)
            offset, = struct.unpack_from("<I", cd, pos + 42)
            name = cd[pos + 46:pos + 46 + nlen].decode()
            extra = cd[pos + 46 + nlen:pos + 46 + nlen + elen]
            vals = [v for v in (usize, csize, offset)]
            e = 0
            while e + 4 <= len(extra):  # zip64 extended information
                tag, size = struct.unpack_from("<HH", extra, e)
                if tag == 1:
                    fields, k = [], e + 4
                    for i, v in enumerate(vals):
                        if v == 0xFFFFFFFF:
                            fields.append(i)
                    for i in fields:
                        vals[i], = struct.unpack_from("<Q", extra, k)
                        k += 8
                e += 4 + size
            usize, csize, offset = vals
            if name.startswith("FUSE.7z."):
                entries[int(name[-3:])] = {"name": name, "method": method, "crc": crc,
                                           "csize": csize, "usize": usize, "offset": offset}
            pos += 46 + nlen + elen + clen
        if len(entries) != FUSE_LAST_VOL:
            raise SystemExit(f"expected {FUSE_LAST_VOL} FUSE volumes, found {len(entries)}")
        cache.write_text(json.dumps(entries, indent=1), "utf-8")
        return entries

    def path(self, vol: int) -> Path:
        return self.dir / f"FUSE.7z.{vol:03d}"

    def schedule(self, vols: list[int]) -> dict[int, list[cf.Future]]:
        jobs = {}
        for vol in vols:
            if self.path(vol).exists():
                jobs[vol] = []
                continue
            e = self.entries[vol]
            head = get_range(self.session, FUSE_URL, e["offset"], e["offset"] + 30)
            nlen, elen = struct.unpack_from("<HH", head, 26)
            start = e["offset"] + 30 + nlen + elen
            parts = self.dir / f"FUSE.7z.{vol:03d}.parts"
            parts.mkdir(exist_ok=True)
            futs = []
            for i, lo in enumerate(range(0, e["csize"], CHUNK)):
                hi = min(lo + CHUNK, e["csize"])
                futs.append(self.pool.submit(self.fetch_chunk, parts / f"{i:03d}", start + lo,
                                             start + hi))
            jobs[vol] = futs
        return jobs

    def fetch_chunk(self, dest: Path, start: int, end: int) -> None:
        if dest.exists() and dest.stat().st_size == end - start:
            return
        session = requests.Session()
        data = get_range(session, FUSE_URL, start, end)
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)

    def finish(self, vol: int, futs: list[cf.Future]) -> Path:
        out = self.path(vol)
        if out.exists():
            return out
        for f in futs:
            f.result()
        e = self.entries[vol]
        parts = self.dir / f"FUSE.7z.{vol:03d}.parts"
        inflate = zlib.decompressobj(-15)
        crc, size = 0, 0
        tmp = out.with_name(out.name + ".tmp")
        with tmp.open("wb") as dst:
            for chunk in sorted(parts.iterdir()):
                data = inflate.decompress(chunk.read_bytes())
                crc, size = zlib.crc32(data, crc), size + len(data)
                dst.write(data)
            data = inflate.flush()
            crc, size = zlib.crc32(data, crc), size + len(data)
            dst.write(data)
        if crc != e["crc"] or size != e["usize"]:
            tmp.unlink()
            shutil.rmtree(parts)
            raise SystemExit(f"CRC mismatch on FUSE volume {vol}; rerun to refetch")
        tmp.replace(out)
        shutil.rmtree(parts)
        log(f"fuse: volume {vol:03d} verified ({size} bytes)")
        return out


class Lzma2Stream(io.RawIOBase):
    """Raw LZMA2 decoder over consecutive cached volumes, optionally gunzipped."""

    def __init__(self, ready, start: int, limit: int | None, gunzip: bool):
        self.ready, self.vol, self.offset = ready, start // VOL + 1, start % VOL
        self.limit, self.produced = limit, 0
        self.lz = lzma.LZMADecompressor(lzma.FORMAT_RAW,
                                        filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 16 << 20}])
        self.gz = zlib.decompressobj(31) if gunzip else None
        self.buf, self.file, self.done = bytearray(), None, False

    def readable(self) -> bool:
        return True

    def _pull(self) -> bool:
        while self.file is None:
            path = self.ready(self.vol)
            if path is None:
                return False
            self.file = path.open("rb")
            self.file.seek(self.offset)
            self.offset = 0
        raw = self.file.read(1 << 20)
        if not raw:
            self.file.close()
            self.file, self.vol = None, self.vol + 1
            return True
        out = self.lz.decompress(raw)
        if self.limit is not None:
            out = out[: max(0, self.limit - self.produced)]
            if self.produced + len(out) >= self.limit:
                self.done = True
        self.produced += len(out)
        self.buf += self.gz.decompress(out) if self.gz else out
        return True

    def readinto(self, b) -> int:
        while len(self.buf) < len(b) and not self.done and self._pull():
            pass
        n = min(len(b), len(self.buf))
        b[:n] = self.buf[:n]
        del self.buf[:n]
        return n

    def close(self) -> None:
        if self.file:
            self.file.close()
        super().close()


def fuse_metadata(vols: FuseVolumes, jobs) -> dict[str, dict]:
    index_path = vols.dir / "fuse-meta-index.jsonl"
    if not index_path.exists():
        def ready(v):
            return vols.finish(v, jobs.get(v, [])) if v in FUSE_META_VOLS else None
        raw = Lzma2Stream(ready, FUSE_META_START, FUSE_META_SIZE, gunzip=False)
        gz_crc, kept = 0, 0
        gz_bytes = io.BufferedReader(raw, 1 << 20)
        reader = zlib.decompressobj(31)
        tmp = index_path.with_name(index_path.name + ".tmp")
        pending = b""
        with tmp.open("w", encoding="utf-8", newline="\n") as out:
            while block := gz_bytes.read(1 << 20):
                gz_crc = zlib.crc32(block, gz_crc)
                pending += reader.decompress(block)
                *lines, pending = pending.split(b"\n")
                for line in lines:
                    if line.strip():
                        out.write(json.dumps(meta_record(json.loads(line))) + "\n")
                        kept += 1
            if pending.strip():
                out.write(json.dumps(meta_record(json.loads(pending))) + "\n")
                kept += 1
        if gz_crc != FUSE_META_CRC:
            tmp.unlink()
            raise SystemExit("CRC mismatch on fuse-bin.analysis.dedup.json.gz")
        tmp.replace(index_path)
        log("fuse: metadata records", kept)
    index = {}
    for line in index_path.read_text("utf-8").splitlines():
        rec = json.loads(line)
        for key in rec.pop("ids"):
            index[key] = rec
    return index


def meta_record(doc: dict) -> dict:
    tika = doc.get("Tika") or {}
    env = ((doc.get("Content") or {}).get("Envelope") or {})
    warc = env.get("WARC-Header-Metadata") or {}
    http = ((env.get("Payload-Metadata") or {}).get("HTTP-Response-Metadata") or {})
    container = (doc.get("Content") or {}).get("Container") or {}
    ids = {doc.get("WARC-Record-ID"), doc.get("WARC-Refers-To"), warc.get("WARC-Record-ID"),
           tika.get("WARC-Record-ID")}
    return {
        "ids": sorted(i.strip("<>").removeprefix("urn:uuid:") for i in ids if i),
        "url": doc.get("WARC-Target-URI") or warc.get("WARC-Target-URI"),
        "crawl_date": doc.get("WARC-Date"),
        "sha1": (tika.get("Digest") or "").removeprefix("sha1:") or None,
        "tika_type": tika.get("Tika-Content-Type"),
        "content_disposition": (http.get("Headers") or {}).get("Content-Disposition"),
        "warc_file": container.get("Filename"),
        "warc_offset": container.get("Offset"),
    }


def fetch_fuse(root: Path, n_bin_vols: int, workers: int, download_only: bool = False) -> dict:
    vols = FuseVolumes(root, workers)
    last = min(FUSE_LAST_VOL, FUSE_FIRST_BIN_VOL + n_bin_vols - 1)
    bin_vols = list(range(FUSE_FIRST_BIN_VOL, last + 1))
    jobs = vols.schedule([*FUSE_META_VOLS, *bin_vols])
    if download_only:
        for v, futs in jobs.items():
            vols.finish(v, futs)
        vols.pool.shutdown()
        return {}
    meta = fuse_metadata(vols, jobs)
    w = Writer(root, "fuse")

    def ready(v):
        return vols.finish(v, jobs.get(v, [])) if v <= last else None

    stream = Lzma2Stream(ready, FUSE_BIN_START, None, gunzip=True)
    members, truncated, unmatched = 0, False, 0
    try:
        with tarfile.open(fileobj=io.BufferedReader(stream, 1 << 20), mode="r|") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                uid = m.name.rsplit("/", 1)[-1]
                if m.size > MAX_BYTES:
                    w.examined += 1
                    w.reject("too-large")
                    continue
                data = tar.extractfile(m).read()
                if len(data) != m.size:
                    truncated = True
                    break
                members += 1
                info = meta.get(uid) or {}
                unmatched += not info
                w.offer(data, [uid[:2], uid], {
                    "original": m.name, "fuse_id": uid, "source_url": info.get("url"),
                    "crawl_date": info.get("crawl_date"), "fuse_sha1": info.get("sha1"),
                    "content_disposition": info.get("content_disposition"),
                    "warc_file": info.get("warc_file"), "warc_offset": info.get("warc_offset"),
                    "source_archive": "fuse.zip:FUSE.7z/fuse-cc-binaries.tar.gz",
                    "source_doi": "10.5281/zenodo.581678",
                })
    except (tarfile.ReadError, EOFError, lzma.LZMAError, zlib.error) as exc:
        truncated = True
        log("fuse: stream ended inside last fetched volume:", type(exc).__name__)
    stream.close()
    vols.pool.shutdown()
    volume_hashes = {vols.entries[v]["name"]: file_digest(vols.path(v), "sha256")
                     for v in [*FUSE_META_VOLS, *bin_vols]}
    return w.finish({
        "tar_members_read": members, "last_member_truncated": truncated,
        "members_without_metadata": unmatched, "binary_volumes": [bin_vols[0], bin_vols[-1]],
        "binary_fraction_read": round(min(1.0, (bin_vols[-1] * VOL - FUSE_BIN_START)
                                          / FUSE_BIN_PACKED), 4),
        "zip_md5": FUSE_ZIP_MD5, "volume_sha256": volume_hashes,
    })


def verify(root: Path) -> None:
    """Re-hash every kept file against its manifest and write SHA256SUMS."""
    source = root / "source"
    lines, bad = [], 0
    for name in DATASETS:
        manifest = source / f"manifest-{name}.jsonl"
        if not manifest.exists():
            continue
        for line in manifest.read_text("utf-8").splitlines():
            rec = json.loads(line)
            path = source / rec["path"]
            if not path.is_file() or file_digest(path, "sha256") != rec["sha256"]:
                bad += 1
                log("mismatch", rec["path"])
            lines.append(f"{rec['sha256']} *{rec['path']}")
    (source / "SHA256SUMS").write_text("\n".join(lines) + "\n", "utf-8")
    log("verify:", len(lines), "files,", bad, "mismatches")
    if bad:
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset", choices=[*DATASETS, "all", "verify"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--fuse-volumes", type=int, default=60,
                        help="binary volumes to read, starting at FUSE.7z.020")
    parser.add_argument("--workers", type=int, default=8, help="parallel FUSE range requests")
    parser.add_argument("--download-only", action="store_true",
                        help="fuse: fetch and verify volumes without building the dataset")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    (root / "source").mkdir(parents=True, exist_ok=True)
    if args.dataset == "verify":
        verify(root)
        return
    for name in DATASETS if args.dataset == "all" else (args.dataset,):
        log("start", name)
        if name == "enron":
            fetch_enron(root)
        elif name == "euses":
            fetch_euses(root)
        else:
            fetch_fuse(root, args.fuse_volumes, args.workers, args.download_only)
    if args.dataset == "all":
        verify(root)


if __name__ == "__main__":
    sys.exit(main())
