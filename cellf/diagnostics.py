"""Distinguish class imbalance, threshold choices and identical input vectors."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .benchmark import ratio


def collisions(batch):
    """Optimistic recall bound if a model could memorize each feature vector.

    Include unreachable labels as misses. For 90% precision, TP - 9*FP >= 0.
    Relax all-or-nothing decisions per vector and spend the allowed FP budget
    on vectors with the fewest negatives per positive first.
    """
    groups = Counter()
    hits = Counter()
    labels = 0
    for b in batch:
        labels += len(b.item.errors)
        for x, y in zip(b.x, b.y, strict=True):
            key = tuple(x)
            groups[key] += 1
            if y:
                hits[key] += 1
    bins = sorted(((groups[k] - p, p) for k, p in hits.items()), key=lambda t: t[0] / t[1])
    limit = slack = 0.0
    for n, p in bins:
        cost = 9 * n - p
        fraction = 1 if cost <= 0 else min(1, max(slack, 0) / cost)
        limit += fraction * p
        slack -= fraction * cost
    return dict(
        labels=labels,
        covered=sum(hits.values()),
        distinct_vectors=len(groups),
        ambiguous_vectors=sum(n > 0 for n, p in bins),
        ambiguous_labels=sum(p for n, p in bins if n > 0),
        minimum_wrong=labels - sum(hits.values()) + sum(min(n, p) for n, p in bins),
        optimistic_recall_at_90_precision=ratio(limit, labels),
    )


def quality(m):
    """Cells scored and any labeled misses outside the scored population."""
    n = m["scored"] + m["labels"] - m["covered"]
    return dict(
        universe=n,
        accuracy=ratio(n - m["fp"] - m["fn"], n),
        never_flag_accuracy=ratio(n - m["labels"], n),
        precision=m["precision"],
        recall=m["recall"],
        meets_goal=all((m[k] or 0) >= 0.90 for k in ("precision", "recall")),
    )


def at_precision(batch, scores, goal=0.90):
    """Validation only. Highest recall at a minimum precision; score ties are inseparable."""
    n = sum(len(b.item.errors) for b in batch)
    y = np.concatenate([b.y for b in batch])
    p = np.concatenate(scores)
    if not n or not p.size:
        return None
    order = np.argsort(-p)
    p = p[order]
    ends = np.flatnonzero(np.r_[p[:-1] != p[1:], True])
    hits = np.cumsum(y[order])[ends].astype(int)
    good = np.flatnonzero(hits / (ends + 1) >= goal)
    if not len(good):
        return None
    j = good[np.argmax(hits[good])]
    tp, flags = int(hits[j]), int(ends[j]) + 1
    return dict(
        threshold=float(p[ends[j]]), tp=tp, fp=flags - tp, precision=tp / flags, recall=tp / n
    )


def diagnose(model, cache):
    from . import benchmark, pipeline, scale
    from .benchmark_data import read_labeled

    net, cut, mode = pipeline.load_auditor(model)
    books = read_labeled(cache)
    split = scale.locked_split(cache)[0]
    if pipeline.groups({name: item.book for name, item in books.items()}, scale.SEED) != split:
        raise ValueError("Benchmark split changed")
    result = {}
    for name, groups in split.items():
        batch = benchmark.prepare(books, groups, extended=mode)
        scores = benchmark.score(batch, net)
        m = benchmark.report(batch, scores, cut)
        result[name] = dict(gaps=collisions(batch), quality=quality(m))
        if name == "validation":
            result[name]["at_90"] = at_precision(batch, scores)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--cache", type=Path, default=Path("outputs/research"))
    args = p.parse_args()
    print(json.dumps(diagnose(args.model, args.cache), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
