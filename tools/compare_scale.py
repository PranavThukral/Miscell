"""Independent comparison using the frozen, previously reported EUSES test split."""

import argparse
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--previous", type=Path, default=Path("outputs/real"))
    p.add_argument("--cache", type=Path, default=Path("outputs/research"))
    args = p.parse_args()
    verify_workbook(args.candidate)
    split = json.loads((args.previous / "split.json").read_text(encoding="utf-8"))
    result = compare(read_labeled(args.cache), split, args.previous / "model.json", args.candidate)
    known = json.loads((args.previous / "report.json").read_text(encoding="utf-8"))["test"]
    if result["previous"]["by_book"] != known["by_book"]:
        raise ValueError("Previous results did not reproduce on the locked split")
    for key in ("previous", "expanded"):
        m = result[key]
        print(
            key, {k: m[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1", "serious_hits")}
        )
    engine.dump(args.candidate.with_name("comparison.json"), result)


if __name__ == "__main__":
    main()
