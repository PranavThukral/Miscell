"""Measure added cross-sheet coverage and the cost of new flags at fixed settings.

Each generator supplies a clean original, a corrupted copy and all changed cells.
Score both from scratch. A target flagged in the original receives no new-hit credit.
Real labels use the full denominator. No workbook or source details leave this script.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from miscell import block_faults, contrast, pipeline

BASE = Path("checkpoints/clean-101/model.json")
SEED = 392801
COUNT = 256
STRESS = 392802


@lru_cache(maxsize=1)
def _model():
    return pipeline.load_auditor(BASE)


def flags(book):
    from miscell.consolidation import findings

    net, cut, mode = _model()
    scores = pipeline.predict(contrast.extract(book, extended=mode), net)
    return {k for k, p in scores.items() if p is not None and p >= cut}, set(findings(book))


def paired(clean, bad, targets):
    """Return both absolute flags and changes relative to the matching clean book."""
    c = Counter(cases=1, faulty_cases=int(bool(targets)), targets=len(targets))
    b0, d0 = clean
    b1, d1 = bad
    for name, before, after in (
        ("base", b0, b1),
        ("check", d0, d1),
        ("union", b0 | d0, b1 | d1),
    ):
        fresh = after - before
        for key, value in {
            "clean_alarms": bool(before),
            "clean_flags": len(before),
            "hits": len(after & targets),
            "flags": len(after),
            "new_hits": len(fresh & targets),
            "new_cases": bool(fresh & targets),
            "new_flags": len(fresh),
        }.items():
            c[f"{name}_{key}"] += int(value)
    c["base_missed"] = int(bool(targets) and not ((b1 - b0) & targets))
    c["recovered"] = c["base_missed"] * c["union_new_cases"]
    c["added_clean_alarms"] = int(bool(d0) and not b0)
    return c


def _score(job):
    clean, bad, targets, kind, family, axis = job
    changed = {k for k in clean.keys() | bad.keys() if clean.get(k) != bad.get(k)}
    if changed != targets:
        raise ValueError("The target set does not match the altered cells")
    original = flags(clean)
    return paired(original, flags(bad) if targets else original, targets), kind, family, axis


def aggregate(rows):
    total = Counter()
    kinds = defaultdict(Counter)
    families = defaultdict(Counter)
    axes = defaultdict(Counter)
    for row, kind, family, axis in rows:
        total.update(row)
        kinds[kind].update(row)
        families[family].update(row)
        axes[axis].update(row)
    return dict(
        counts=total,
        by_kind=dict(sorted(kinds.items())),
        by_family=dict(sorted(families.items())),
        by_axis=dict(sorted(axes.items())),
    )


def _real(job):
    book, errors, sheets, incidents = job
    base, extra = flags(book)
    if sheets is not None:
        base = {k for k in base if k[0] in sheets}
        extra = {k for k in extra if k[0] in sheets}
    added = extra - base
    return Counter(
        books=1,
        labels=len(errors),
        base_hits=len(base & errors),
        base_flags=len(base),
        flagged_books=bool(extra),
        flags=len(extra),
        hits=len(extra & errors),
        added_flags=len(added),
        added_hits=len(added & errors),
        new_incidents=sum(bool(added & s) and not base & s for s in incidents),
    )


def real(pool):
    from miscell.benchmark_data import read_labeled
    from tools.external_labels import read_external

    research = Path("outputs/research")
    books = read_labeled(research)
    test = json.loads((research / "locked-split.json").read_bytes())["test"]
    tasks = {
        "zhang": [
            (books[n].book, set(books[n].errors), books[n].sheets, [])
            for names in test.values()
            for n in names
        ]
    }
    for name in ("enron-errors", "info1"):
        tasks[name] = [
            (i.book, set(i.errors), None, [set(v.cells) for v in i.incidents])
            for i in read_external(name).values()
        ]
    answer = {}
    for name, jobs in tasks.items():
        counts = Counter()
        for row in pool.map(_real, jobs):
            counts.update(row)
        answer[name] = dict(counts)
    for name, expected in {
        "zhang": (14, 1028, 842),
        "enron-errors": (29, 724, 29),
        "info1": (80, 4992, 5),
    }.items():
        if tuple(answer[name][k] for k in ("books", "labels", "base_hits")) != expected:
            raise ValueError(f"{name} reference counts differ from archived clean-101")
    return answer


def hashes():
    return {
        str(p.as_posix()): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in [
            BASE,
            Path("miscell/consolidation.py"),
            Path("tools/consolidation_cases.py"),
            Path("miscell/block_faults.py"),
            Path("tools/study_consolidation.py"),
        ]
    }


def run(out, workers):
    from tools.consolidation_cases import generate

    if out.exists():
        raise FileExistsError(out)
    stamp = hashes()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        controls = (
            (c.clean, c.book, set(c.targets), c.kind, c.family, c.axis or "clean")
            for c in generate(SEED, COUNT)
        )
        generated = aggregate(pool.map(_score, controls, chunksize=4))
        if generated["counts"]["cases"] != COUNT:
            raise ValueError("Incomplete generated set")
        blocks = (
            (b.case.clean, b.book, set(b.keys), b.case.kind, b.case.family, "repeated")
            for b in block_faults.generate(STRESS, 512)
        )
        stress = aggregate(pool.map(_score, blocks, chunksize=4))
        reported = real(pool)
    if hashes() != stamp:
        raise ValueError("Study files changed while scoring")
    result = dict(
        sha256=stamp,
        independent_seed=SEED,
        stress_seed=STRESS,
        protocol="Each new hit is a changed cell absent from that detector's clean flags. Real corpora are familiar and incompletely labeled.",
        generated=generated,
        repeated=stress,
        reported=reported,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    for v in (generated["counts"], stress["counts"], reported):
        print(dict(v))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.out, a.workers)
