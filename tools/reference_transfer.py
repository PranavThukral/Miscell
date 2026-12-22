"""Evaluate frozen source-mapping checks on public layouts with planted reference edits.

The initial 92-layout exercise uses only the modulo-ten reserve. This comparison uses
the other layouts outside clean-101 pretraining, the Zhang splits and external labels.
Real layouts do not make injected edits real labels. No outcome changes eligibility.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from miscell import consolidation, pretrain, rollups
from tools import real_reference_study as study
from tools.study_consolidation import BASE

FILES = (
    BASE,
    Path("miscell/mapping.py"),
    Path("miscell/consolidation.py"),
    Path("miscell/rollups.py"),
    Path("tools/real_reference_study.py"),
    Path("tools/reference_transfer.py"),
)


def hashes():
    return {
        p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in FILES
    }


def _choose(job):
    layout, recs = job
    for rec in sorted(recs, key=lambda r: r["id"]):
        trial = study.select((layout, [rec]))
        if trial is not None:
            return layout, rec["id"]
    return None


def prepare(out, workers):
    provenance = json.loads(study.PROVENANCE.read_bytes())
    if provenance["manifest_sha256"] != pretrain.digest(study.CACHE / "manifest.jsonl"):
        raise ValueError("Original cache manifest changed")
    groups = study.candidates(reserved=False)
    if set(dict(groups)) & set(dict(study.candidates())):
        raise ValueError("Development and transfer layouts overlap")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        keep = dict(x for x in pool.map(_choose, groups, chunksize=4) if x)
    result = dict(
        screened=len(groups),
        selected=keep,
        manifest=provenance["manifest_sha256"],
        training=pretrain.digest(study.PROVENANCE),
        locked=pretrain.digest(study.SPLIT),
    )
    _save(out, result)
    print(len(groups), "screened", len(keep), "selected")


def _independent_flags(book):
    from miscell.mapping import findings

    raw = set(consolidation.findings(book))
    narrow = set(rollups.candidates(book)) & raw
    mapping = set(findings(book))
    return dict(broad=raw, rollups=narrow, mapping=mapping, combined=mapping | narrow)


def paired(before, after, targets):
    new = after - before
    return Counter(
        trials=1,
        targets=len(targets),
        original_alarms=int(bool(before)),
        original_flags=len(before),
        total_flags=len(after),
        hits=len(targets & after),
        new_hits=len(new & targets),
        new_cases=int(bool(new & targets)),
        new_flags=len(new),
        other_new_flags=len(new - targets),
        full_recovery=int(targets <= new),
    )


def _score(job):
    trial = study.select(job)
    if trial is None:
        raise ValueError("Source or eligibility changed")
    book, edits, key, kind = trial
    clean = _independent_flags(book)
    result = {}
    for name, changed in (("single", {key: edits[key]}), ("repeated", edits)):
        found = _independent_flags(book | changed)
        result[name] = {m: paired(clean[m], f, set(changed)) for m, f in found.items()}
    return result, kind


def _save(out, data):
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def reported_faults():
    from miscell import benchmark_data, mapping
    from tools import external_labels

    books = benchmark_data.read_labeled(study.SPLIT.parent)
    groups = json.loads(study.SPLIT.read_bytes())["test"]
    datasets = {"zhang": [books[name] for names in groups.values() for name in names]}
    for dataset in ("enron-errors", "info1"):
        datasets[dataset] = external_labels.read_external(dataset).values()
    results = {}
    for dataset, items in datasets.items():
        c = Counter()
        for item in items:
            cells = set(mapping.findings(item.book))
            if dataset == "zhang":
                cells = {k for k in cells if k[0] in item.sheets}
            c.update(
                books=1,
                flagged_books=int(bool(cells)),
                labels=len(item.errors),
                hits=len(cells & item.errors.keys()),
                flags=len(cells),
            )
        results[dataset] = c
    return results


def run(selection, out, workers):
    stamp = hashes()
    saved = json.loads(selection.read_bytes())
    for key, path in [
        ("manifest", study.CACHE / "manifest.jsonl"),
        ("training", study.PROVENANCE),
        ("locked", study.SPLIT),
    ]:
        if pretrain.digest(path) != saved[key]:
            raise ValueError(f"Selection input {key} no longer matches")
    eligible = dict(study.candidates(reserved=False))
    groups = [
        (k, [next(rec for rec in eligible[k] if rec["id"] == uid)])
        for k, uid in saved["selected"].items()
    ]
    totals = defaultdict(lambda: defaultdict(Counter))
    sources = defaultdict(lambda: defaultdict(Counter))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = pool.map(_score, groups, chunksize=2)
        reported = reported_faults()
        for (scores, kind), (_, records) in zip(rows, groups, strict=True):
            dataset = records[0]["source"].replace("\\", "/").split("/")[0]
            if dataset not in ("enron", "fuse", "sheetpedia", "euses"):
                dataset = "other"
            for name, methods in scores.items():
                for m, c in methods.items():
                    totals[name][m].update(c)
                    totals[name + "_" + kind][m].update(c)
                    if name == "repeated":
                        sources[dataset][m].update(c)
    if hashes() != stamp:
        raise ValueError("Detector changed")
    result = dict(
        protocol=__doc__,
        sha256=stamp,
        selection_digest=pretrain.digest(selection),
        screened=saved["screened"],
        selected=len(groups),
        mapping_on_known_errors=reported,
        repeated_by_source=sources,
        results=totals,
    )
    _save(out, result)
    for name in ("single", "repeated"):
        print(name, dict(totals[name]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--selection", type=Path, default=Path("outputs/consolidation/unused-layouts.json")
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--out", type=Path, default=Path("outputs/consolidation/transfer.json"))
    a = p.parse_args()
    if a.prepare:
        prepare(a.selection, a.workers)
    else:
        run(a.selection, a.out, a.workers)
