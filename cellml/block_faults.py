"""Compare one bad formula with the exact same mistake filled through a run.

The target and all non-run cells stay fixed. This is a diagnostic on known synthetic
families. The stress score is not a generalization estimate for uploaded workbooks.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import contrast, corpus, engine, formulas, pipeline, pretrain, synthetic


@dataclass(frozen=True)
class Block:
    case: synthetic.Exercise
    keys: tuple[tuple[str, str], ...]
    book: dict


def _shape(book, key):
    value = book.get(key)
    if isinstance(value, str) and value.startswith("="):
        info = formulas.parse(value, *formulas.split_address(key[1]))
        if info.supported:
            return info.template
    return None


def expand(case):
    """Extend a single mutation along the longest contiguous clean fill through its target."""
    sheet, origin = case.target
    r, c = formulas.split_address(origin)
    before, after = _shape(case.clean, case.target), _shape(case.book, case.target)
    if not before or not after or before == after or case.target in case.checks | case.exceptions:
        return None

    def side(dr, dc):
        found = []
        i, j = r + dr, c + dc
        while i > 0 and j > 0:
            k = (sheet, formulas.address(i, j))
            if k in case.exceptions or k in case.checks or _shape(case.clean, k) != before:
                break
            found.append(k)
            i, j = i + dr, j + dc
        return found

    keys = max(
        (side(-a, -b)[::-1] + [case.target] + side(a, b) for a, b in ((1, 0), (0, 1))),
        key=len,
    )
    if len(keys) < 3:
        return None
    book = case.book.copy()
    for k in keys:
        if k != case.target:
            book[k] = formulas.translate(case.book[case.target], origin, k[1])
        if _shape(book, k) != after:
            return None
    # Keep only computable exercises. In particular reject circular copies and
    # divisions by zero. Do not require a value change, since silent errors matter.
    if any(corpus.evaluate(b, k) is None for k in keys for b in (case.clean, book)):
        return None
    return Block(case, tuple(keys), book)


def generate(seed=27461, attempts=512):
    seen = set()
    for case in synthetic.generate(seed, attempts):
        block = expand(case)
        if block:
            signature = frozenset(block.book.items())
            if signature not in seen:
                seen.add(signature)
                yield block


def _score(job):
    block, models = job
    case = block.case
    # Each view includes the whole workbook. No label or known correction is an input.
    inputs = [
        contrast.extract(book, extended=contrast.MODE)
        for book in (case.clean, case.book, block.book)
    ]
    result = {}
    for name, (model, cutoff, mode) in models.items():
        if mode == contrast.MODE:
            width = len(contrast.FEATURES)
        elif contrast.names(mode) == contrast.BASE:
            width = len(contrast.BASE)
        else:
            raise ValueError("Expected the patterns or contrast architecture")

        def flags(view):
            keys = [k for k, row in view.items() if row.supported]
            x = np.array([view[k].values[:width] for k in keys])
            scores = model.forward(x)[2]
            return {k for k, p in zip(keys, scores, strict=True) if p >= cutoff}

        clean, single, group = map(flags, inputs)
        target = case.target
        unchanged = {
            k for k in block.keys if inputs[0][k].values[:width] == inputs[2][k].values[:width]
        }
        cells = set(block.keys)
        result[name] = Counter(
            trials=1,
            changed_cells=len(cells),
            clean_target=int(target in clean),
            single_target=int(target in single),
            block_target=int(target in group),
            single_new=int(target in single - clean),
            block_new=int(target in group - clean),
            single_only=int(target in single - group),
            block_only=int(target in group - single),
            block_any=int(bool(group & cells)),
            block_any_new=int(bool((group - clean) & cells)),
            block_hits=len(group & cells),
            same_input_cells=len(unchanged),
            same_input_targets=int(target in unchanged),
            same_input_entire_run=int(unchanged == cells),
        )
    return case.family, case.kind, result


def run(paths, out, workers=4, seed=27461, attempts=512):
    if out.exists():
        raise FileExistsError("Existing test result")
    models = {p.parent.name: pipeline.load_auditor(p) for p in paths}
    if not models or len(models) != len(paths):
        raise ValueError("Provide models in distinctly named folders")
    hashes = {p.parent.name: pretrain.digest(p) for p in paths}
    summary = {name: dict(all=Counter(), by_family={}, by_kind={}) for name in models}
    jobs = ((block, models) for block in generate(seed, attempts))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for family, kind, results in pool.map(_score, jobs, chunksize=4):
            for name, counts in results.items():
                record = summary[name]
                record["all"].update(counts)
                record["by_family"].setdefault(family, Counter()).update(counts)
                record["by_kind"].setdefault(kind, Counter()).update(counts)
    if not all(row["all"]["trials"] for row in summary.values()):
        raise ValueError("No valid formula runs")
    if hashes != {p.parent.name: pretrain.digest(p) for p in paths}:
        raise ValueError("Checkpoint changed during stress test")
    engine.dump(out, dict(seed=seed, attempts=attempts, model_sha256=hashes, results=summary))
    for name in summary:
        print(name, summary[name]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=27461)
    p.add_argument("--attempts", type=int, default=512)
    args = p.parse_args()
    run(args.models, args.out, args.workers, args.seed, args.attempts)
