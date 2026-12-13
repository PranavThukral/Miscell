"""Revisit a deterministic sample of the original training layouts with full table context."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import bulk, challenge, scale
from .augmented import TABLE, extract
from .corpus import fingerprint


def select(records, excluded, count):
    if count < 1:
        raise ValueError("Replay count must be positive")
    chosen = []
    seen = set()
    for r in sorted(records, key=lambda b: scale._digest("replay/" + b["id"])):
        layout = r["actual_layout"]
        if layout != r["layout"] or layout in excluded or scale.reserved(layout):
            raise ValueError("Replay input includes a held-out or mismatched layout")
        if r["cells"] <= 2500 and layout not in seen:
            chosen.append(r)
            seen.add(layout)
            if len(chosen) == count:
                return chosen
    raise ValueError("Too few distinct small training layouts for replay")


def example(book, seed):
    fault = challenge.inject(book, seed)
    if fault is None:
        return None
    key, kind, value = fault
    changed = dict(book)
    changed[key] = value
    clean = extract(book, keys={key}, extended=TABLE).get(key)
    bad = extract(changed, keys={key}, extended=TABLE).get(key)
    if not (clean and bad and clean.supported and bad.supported):
        return None
    return kind, clean.values, bad.values


def _job(job):
    cache, record = job
    book = bulk.load_book(cache, record)
    if len(book) != record["cells"] or fingerprint(book) != record["actual_layout"]:
        raise ValueError("Replay workbook changed since pretraining")
    return example(book, scale._seed("replay-fault/" + record["id"]))


def build(source, excluded, count, workers):
    original = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    cache = Path(original["manifest"]).parent
    _, _, digest = scale.read_manifest(cache)
    if original["manifest_sha256"] != digest or not original["reserved_challenge"]:
        raise ValueError("Replay needs the original training manifest and a reserved test group")
    records = select(original["books"], excluded, count)
    jobs = [(cache, r) for r in records]
    x, used = [], {}
    same = 0
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        results = pool.map(_job, jobs, chunksize=4) if pool else map(_job, jobs)
        for record, pair in zip(records, results, strict=True):
            if pair is None:
                continue
            kind, clean, bad = pair
            if clean == bad:
                same += 1
                continue
            used[record["id"]] = kind
            x.extend((clean, bad))
    if not used:
        raise ValueError("No usable replay pairs")
    return (
        np.asarray(x),
        np.tile([0.0, 1.0], len(used)),
        dict(
            selected=len(records),
            used=len(used),
            identical=same,
            unscorable=len(records) - len(used) - same,
            by_kind=dict(Counter(used.values())),
            books=used,
        ),
    )
