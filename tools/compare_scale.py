"""Independent comparison using the frozen, previously reported EUSES test split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cellf import benchmark, engine
from cellf.benchmark_data import REV, read_labeled
from cellf.features import EXTENDED_NAMES


def compare(books, split, original, candidate):
    """Score at each saved cutoff. Check sensitivity to removing one layout at a time."""
    if split["source_commit"] != REV:
        raise ValueError("The source changed since the original benchmark")
    batch = benchmark.prepare(books, split["groups"]["test"])
    results = {}
    for key, path in (("previous", original), ("expanded", candidate)):
        net, cutoff = engine.Network.load(path, EXTENDED_NAMES)
        results[key] = benchmark.report(batch, benchmark.score(batch, net), cutoff)
    sensitivity = {}
    for layout, names in split["groups"]["test"].items():
        row = {}
        for key, m in results.items():
            subset = [c for name, c in m["by_book"].items() if name not in names]
            tp, fp, fn = (sum(c[k] for c in subset) for k in ("tp", "fp", "fn"))
            row[key] = dict(
                precision=benchmark.ratio(tp, tp + fp),
                recall=benchmark.ratio(tp, tp + fn),
                f1=benchmark.ratio(2 * tp, 2 * tp + fp + fn),
            )
        sensitivity[layout] = row
    return dict(**results, leave_one_layout_out=sensitivity)


def verify_workbook(model):
    """Verify that the deployed matrices came from the adjacent Excel workbook."""
    net, _ = engine.Network.load(model, EXTENDED_NAMES)
    saved, _, _ = engine._read_excel(
        model.with_name("Cellf.xlsx"), len(EXTENDED_NAMES), len(net.w), 32, 1
    )
    for a, b in ((net.w, saved.w), (net.v, saved.v)):
        if not np.array_equal(a, b):
            raise ValueError("Workbook and exported model disagree")


def verify_provenance(run, split):
    """Reconcile the published workbook count against the frozen inputs and Excel job."""

    def read(name):
        return json.loads((run / name).read_text(encoding="utf-8"))

    source = read("provenance.json")
    train = read("training.json")
    frozen = read("frozen.json")
    if hashlib.sha256((run / "model.json").read_bytes()).hexdigest() != frozen["model_sha256"]:
        raise ValueError("Frozen model hash mismatch")
    manifest = Path(source["manifest"]).read_bytes()
    if hashlib.sha256(manifest).hexdigest() != source["manifest_sha256"]:
        raise ValueError("Training manifest changed")
    raw = {r["id"]: r for r in map(json.loads, manifest.splitlines())}
    excluded = {layout for groups in split["groups"].values() for layout in groups}
    rows = source["books"]
    ids = {b["id"] for b in rows}
    if (
        len(rows) != len(ids)
        or len(ids) != source["bulk_books_used"]
        or len(ids) < source["target"]
    ):
        raise ValueError("Workbook count mismatch")
    for b in rows:
        layout = b["actual_layout"]
        if layout in excluded or (source["reserved_challenge"] and int(layout, 16) % 10 == 0):
            raise ValueError("Holdout leakage")
        if any(b[k] != v for k, v in raw[b["id"]].items()) or b["layout"] != layout:
            raise ValueError("Workbook metadata mismatch")
        if min(b["controls"], b["faults"]) < 1:
            raise ValueError("Workbook missing a control or an injected mistake")
    counts = [sum(b[k] for b in rows) for k in ("controls", "faults")]
    if (
        counts != train["mixture"]["bulk_rows"]
        or sum(counts) + sum(train["mixture"]["strong_rows"]) != train["excel"]["examples"]
    ):
        raise ValueError("Excel training examples do not reconcile")
    return dict(
        books=len(ids),
        layouts=len({b["layout"] for b in rows}),
        controls=counts[0],
        faults=counts[1],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--previous", type=Path, default=Path("outputs/real"))
    p.add_argument("--cache", type=Path, default=Path("outputs/research"))
    args = p.parse_args()
    verify_workbook(args.candidate)
    split = json.loads((args.previous / "split.json").read_text(encoding="utf-8"))
    result = compare(read_labeled(args.cache), split, args.previous / "model.json", args.candidate)
    result["verified"] = verify_provenance(args.candidate.parent, split)
    print("Verified", result["verified"])
    known = json.loads((args.previous / "report.json").read_text(encoding="utf-8"))["test"]
    if result["previous"]["by_book"] != known["by_book"]:
        raise ValueError("Previous results did not reproduce on the locked split")
    reported = json.loads(args.candidate.with_name("report.json").read_text(encoding="utf-8"))
    if result["expanded"]["by_book"] != reported["test"]["by_book"]:
        raise ValueError("Expanded results did not reproduce")
    for key in ("previous", "expanded"):
        m = result[key]
        print(
            key, {k: m[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1", "serious_hits")}
        )
    engine.dump(args.candidate.with_name("comparison.json"), result)


if __name__ == "__main__":
    main()
