"""Retrospective comparison of the narrow rollups command on the same study cases."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from miscell import benchmark_data, block_faults, pretrain, rollups
from tools import consolidation_cases, external_labels, real_reference_study, study_consolidation


def audit(book):
    return set(rollups.review(book)[1])


def counts(book, changed, targets, original=None):
    original = audit(book) if original is None else original
    found = audit(changed) if targets else original
    new = found - original
    return Counter(
        cases=1,
        targets=len(targets),
        faulty_cases=int(bool(targets)),
        original_alarms=int(bool(original)),
        original_flags=len(original),
        flags=len(found),
        hits=len(found & targets),
        new_hits=len(new & targets),
        new_cases=int(bool(new & targets)),
        new_flags=len(new),
    )


def _public(job):
    trial = real_reference_study.select(job)
    if trial is None:
        return None
    book, edits, key, _ = trial
    original = audit(book)
    return (
        counts(book, book | {key: edits[key]}, {key}, original),
        counts(book, book | edits, set(edits), original),
    )


def _annotated(items, restrict=False):
    c = Counter()
    for item in items:
        found = audit(item.book)
        if restrict:
            found = {k for k in found if k[0] in item.sheets}
        c.update(
            books=1, labels=len(item.errors), hits=len(found & item.errors.keys()), flags=len(found)
        )
    return c


def run(out, workers):
    if out.exists():
        raise FileExistsError(out)
    result = dict(
        protocol="After diagnosis on the same cases. Reuse established originals, no new holdout. Original flags on public and labeled books have unknown status.",
        frozen=study_consolidation.hashes(),
        rollups_sha256=pretrain.digest(Path(rollups.__file__)),
    )
    groups = real_reference_study.candidates()
    public = [Counter(), Counter()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        future = pool.map(_public, groups, chunksize=2)
        generated = Counter()
        for c in consolidation_cases.generate(study_consolidation.SEED, study_consolidation.COUNT):
            generated.update(counts(c.clean, c.book, set(c.targets)))
        repeated = Counter()
        for b in block_faults.generate(study_consolidation.STRESS, 512):
            repeated.update(counts(b.case.clean, b.book, set(b.keys)))
        research = Path("outputs/research")
        test = json.loads((research / "locked-split.json").read_bytes())["test"]
        books = benchmark_data.read_labeled(research)
        zhang = _annotated((books[n] for names in test.values() for n in names), restrict=True)
        reported = {
            name: _annotated(external_labels.read_external(name).values())
            for name in ("enron-errors", "info1")
        }
        reported["zhang"] = zhang
        for row in future:
            if row:
                for dest, delta in zip(public, row, strict=True):
                    dest.update(delta)
    result.update(
        generated=generated,
        repeated=repeated,
        reported=reported,
        public_single=public[0],
        public_repeated=public[1],
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(generated, repeated, reported, public)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.out, a.workers)
