"""Resumable static import of a large .xls/.xlsx corpus into decoded, deduplicated books.

    python -m miscell.bulk --source outputs/scale/source --out outputs/scale/cache

Workbooks are decoded by the SHA-pinned SheetJS parser (assets/bulk.mjs) in
persistent Node children, one per worker process; Excel is never started.
Every unique formula-bearing workbook is stored once as
books/<id[:2]>/<id>.json.gz, where id is the SHA-256 of its decoded content, so
byte-different files that decode to the same cells share one record.

    manifest.jsonl  one row per unique workbook, sorted by layout then id:
                    {"id", "source", "layout", "path", "formulas", "cells"}
    files.jsonl     one row per source file (status, raw hash); the resume log
    summary.json    counts by status, duplicates, unique ids and layouts

Re-running skips files whose size and mtime are unchanged. load_book(cache,
record) returns the {(sheet, A1): value} Book used by miscell.corpus.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from .benchmark_data import PARSER, PARSER_SHA, _obtain
from .corpus import Book, fingerprint
from .engine import ASSETS

SUFFIXES = {".xls", ".xlsx", ".xlsm"}
MAGIC = (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", b"PK\x03\x04")
FAILED = {"error", "timeout", "crash", "encrypted"}


def load_book(cache: Path, record: dict) -> Book:
    with gzip.open(Path(cache) / record["path"], "rt", encoding="utf-8") as f:
        data = json.load(f)
    return {(s, a): v for s, a, v in data["cells"]}


def records(cache: Path) -> list[dict]:
    with open(Path(cache) / "manifest.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------- worker processes


class _Node:
    """A persistent Node decoder, restarted after a timeout or crash."""

    def __init__(self, argv: list[str]):
        self.argv = argv
        self.proc = None

    def _start(self):
        self.proc = subprocess.Popen(
            self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        self.lines = queue.Queue()
        threading.Thread(target=_pump, args=(self.proc.stdout, self.lines), daemon=True).start()

    def kill(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc = None

    def ask(self, path: str, timeout: float) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        try:
            self.proc.stdin.write((json.dumps({"path": path}) + "\n").encode())
            self.proc.stdin.flush()
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            self.kill()
            return {"ok": False, "status": "timeout"}
        except OSError:
            line = None
        if line is None:
            self.kill()
            return {"ok": False, "status": "crash"}
        return json.loads(line)


def _pump(stream, lines):
    for line in stream:
        lines.put(line)
    lines.put(None)


_node: _Node | None = None
_timeout = 0.0


def _init(argv: list[str], timeout: float):
    global _node, _timeout
    _node, _timeout = _Node(argv), timeout


def _decode(path: str) -> dict:
    try:
        return _decode_one(path)
    except Exception as exc:  # one bad workbook must not stop the import
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"[:300]}


def _decode_one(path: str) -> dict:
    reply = _node.ask(path, _timeout)
    if not reply["ok"]:
        return {"status": reply["status"], "detail": reply.get("detail")}
    formulas = reply.pop("formulas")
    if not formulas:
        return {"status": "no_formulas", "cells": reply["cells"]}
    book = {(str(i), a): f for i, a, f in formulas}
    return {
        "status": "ok",
        "id": reply["id"],
        "layout": fingerprint(book),
        "path": reply["path"],
        "formulas": len(book),
        "cells": reply["cells"],
    }


# --------------------------------------------------------------------------- main process


def _walk(source: Path):
    for root, dirs, names in os.walk(source):
        dirs.sort()
        for name in sorted(names):
            if Path(name).suffix.lower() in SUFFIXES:
                path = Path(root, name)
                yield path.relative_to(source).as_posix(), path


def training_sources(files):
    """Keep EUSES out of pretraining and prefer original FUSE files over resaves."""
    original = {p.stem.casefold() for rel, p in files if rel.startswith("fuse/")}
    kept, skipped = [], Counter()
    for rel, p in files:
        if rel.startswith("euses/"):
            skipped["reserved_euses"] += 1
        elif (
            rel.startswith("sheetpedia/fuse/")
            and p.stem.casefold().removeprefix("fuse_") in original
        ):
            skipped["shared_fuse_id"] += 1
        else:
            kept.append((rel, p))
    return kept, dict(skipped)


def _sha(path: Path) -> tuple[str, bytes]:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        head = f.read(1 << 20)
        h.update(head)
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest(), head[:8]


def _read_log(path: Path) -> dict[str, dict]:
    entries = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn final line from an interrupted run
                entries[e["source"]] = e
    return entries


def _write_atomic(path: Path, lines):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line + "\n")
    os.replace(tmp, path)


def run(
    source: Path,
    out: Path,
    *,
    workers: int | None = None,
    parser: Path = Path("outputs/research/xlsx.mjs"),
    max_bytes: int = 64 << 20,
    max_cells: int = 1_000_000,
    timeout: float = 120.0,
    heap_mb: int = 2048,
    retry_failed: bool = False,
    progress: bool = True,
    training_only: bool = False,
) -> dict:
    source, out = Path(source), Path(out)
    if not source.is_dir():
        raise FileNotFoundError(f"Missing source directory {source}")
    parser = _obtain(Path(parser), PARSER, PARSER_SHA, fetch=False)
    out.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    argv = [
        "node",
        f"--max-old-space-size={heap_mb}",
        str(ASSETS / "bulk.mjs"),
        str(parser),
        str(out.resolve()),
        str(max_cells),
    ]

    log_path = out / "files.jsonl"
    done = _read_log(log_path)
    files = list(_walk(source))
    excluded = {}
    if training_only:
        files, excluded = training_sources(files)
    current = {rel for rel, _ in files}
    by_sha: dict[str, dict] = {}  # raw hash -> finished entry of its first file
    waiting: dict[str, list[dict]] = defaultdict(list)  # raw hash -> files awaiting a decode
    todo = []
    for rel, path in files:
        st = path.stat()
        e = done.get(rel)
        fresh = (
            e is not None
            and (e["size"], e["mtime"]) == (st.st_size, st.st_mtime_ns)
            and not (retry_failed and e["status"] in FAILED)
            and (e["status"] != "ok" or (out / e["path"]).exists())
        )
        if fresh:
            if e.get("sha") and not e.get("dup"):
                by_sha.setdefault(e["sha"], e)
        else:
            todo.append((rel, path, st))

    log = open(log_path, "a", encoding="utf-8", newline="\n")
    started, processed, last = time.time(), Counter(), 0.0

    def record(entry):
        done[entry["source"]] = entry
        log.write(json.dumps(entry) + "\n")
        processed[entry["status"]] += 1

    def finish(base, result):
        entry = {**base, **result}
        record(entry)
        by_sha[base["sha"]] = entry
        for w in waiting.pop(base["sha"], []):
            record({**entry, **w, "dup": True})

    def report(force=False):
        nonlocal last
        now = time.time()
        if progress and (force or now - last > 10):
            last = now
            n = sum(processed.values())
            rate = n / max(now - started, 1e-9)
            stats = ", ".join(f"{k} {v}" for k, v in sorted(processed.items()))
            print(f"[bulk] {n}/{len(todo)} files, {rate:.1f}/s ({stats})", file=sys.stderr)

    pending = {}
    try:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(argv, timeout)) as pool:
            for rel, path, st in todo:
                base = {"source": rel, "size": st.st_size, "mtime": st.st_mtime_ns}
                if st.st_size == 0:
                    record({**base, "status": "empty"})
                    continue
                if st.st_size > max_bytes:
                    record({**base, "status": "too_large"})
                    continue
                try:
                    sha, head = _sha(path)
                except OSError as exc:
                    record({**base, "status": "unreadable", "detail": str(exc)[:300]})
                    continue
                base["sha"] = sha
                if sha in by_sha:
                    record({**by_sha[sha], **base, "dup": True})
                    continue
                if sha in waiting:
                    waiting[sha].append(base)
                    continue
                if not head.startswith(MAGIC):
                    finish(base, {"status": "not_spreadsheet"})
                    continue
                waiting[sha] = []
                pending[pool.submit(_decode, str(path.resolve()))] = base
                while len(pending) >= workers * 4:
                    ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in ready:
                        finish(pending.pop(fut), fut.result())
                    log.flush()
                    report()
            while pending:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in ready:
                    finish(pending.pop(fut), fut.result())
                log.flush()
                report()
    finally:
        log.close()
    report(force=True)
    return _finish(out, {s: e for s, e in done.items() if s in current}, processed, excluded)


def _finish(out: Path, entries: dict[str, dict], processed: Counter, excluded: dict) -> dict:
    _write_atomic(out / "files.jsonl", (json.dumps(entries[s]) for s in sorted(entries)))
    books: dict[str, dict] = {}
    for s in sorted(entries):
        e = entries[s]
        if e["status"] == "ok" and e["id"] not in books:
            books[e["id"]] = {k: e[k] for k in ("id", "source", "layout", "path")} | {
                "formulas": e["formulas"],
                "cells": e["cells"],
            }
    rows = sorted(books.values(), key=lambda r: (r["layout"], r["id"]))
    _write_atomic(out / "manifest.jsonl", (json.dumps(r) for r in rows))

    status = Counter(e["status"] for e in entries.values())
    raw_dups = sum(1 for e in entries.values() if e.get("dup"))
    ok_dups = sum(1 for e in entries.values() if e.get("dup") and e["status"] == "ok")
    datasets = Counter(s.split("/")[0] for s in entries if "/" in s)
    layouts = Counter(r["layout"] for r in rows)
    summary = {
        "files": len(entries),
        "source_exclusions": excluded,
        "status": dict(sorted(status.items())),
        "raw_duplicates": raw_dups,
        "content_duplicates": status["ok"] - ok_dups - len(rows),
        "workbooks": len(rows),
        "layouts": len(layouts),
        "layouts_shared": sum(1 for n in layouts.values() if n > 1),
        "formulas": sum(r["formulas"] for r in rows),
        "cells": sum(r["cells"] for r in rows),
        "datasets": dict(sorted(datasets.items())),
        "processed_this_run": dict(sorted(processed.items())),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m miscell.bulk", description=__doc__.split("\n")[0])
    p.add_argument("--source", type=Path, default=Path("outputs/scale/source"))
    p.add_argument("--out", type=Path, default=Path("outputs/scale/cache"))
    p.add_argument("--parser", type=Path, default=Path("outputs/research/xlsx.mjs"))
    p.add_argument("--workers", type=int, help="decoder processes (default: min(8, cpus/2))")
    p.add_argument("--max-mb", type=float, default=64, help="skip larger files")
    p.add_argument("--max-cells", type=int, default=1_000_000, help="skip larger workbooks")
    p.add_argument("--timeout", type=float, default=120, help="seconds per workbook")
    p.add_argument("--heap-mb", type=int, default=2048, help="Node heap limit per worker")
    p.add_argument("--retry-failed", action="store_true", help="redo error/timeout/crash files")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--training-sources", action="store_true", help="exclude EUSES and overlapping FUSE IDs"
    )
    a = p.parse_args(argv)
    summary = run(
        a.source,
        a.out,
        workers=a.workers,
        parser=a.parser,
        max_bytes=int(a.max_mb * (1 << 20)),
        max_cells=a.max_cells,
        timeout=a.timeout,
        heap_mb=a.heap_mb,
        retry_failed=a.retry_failed,
        progress=not a.quiet,
        training_only=a.training_sources,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
