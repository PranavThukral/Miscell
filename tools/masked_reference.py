"""Can a ranker recover one hidden operand column across a whole copied formula run?

Offline feasibility study only. Stored formulas are weak labels. Use the operator
study's training and validation layouts, never its test or external labels.
"""

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from miscell import bulk, engine, formulas, operator_study, pretrain

RADIUS = 8
OFFSETS = tuple(i for i in range(-RADIUS, RADIUS + 1) if i)
LIMIT = 16
RIDGE = 0.001


@dataclass
class Task:
    candidates: tuple[int, ...]
    correct: int
    features: np.ndarray


def header(grid, start, col):
    for row in range(start - 1, max(0, start - 65), -1):
        value = grid.get((row, col))
        if isinstance(value, str) and not value.startswith("=") and len(value) <= 100:
            return set(re.findall(r"\w+", value.casefold()))
    return set()


def material(value):
    if isinstance(value, str) and value.startswith("="):
        return "formula"
    if type(value) in (float, int):
        return "number"
    return ""


def make_task(grid, start, end, col, parsed):
    """Mask the first plain moving reference on this row. Drop repeated answers."""
    refs = parsed.refs
    slot = next(
        (
            i
            for i, r in enumerate(refs)
            if r.sheet is None
            and r.area == 1
            and r.r1 == start
            and not r.abs_r1
            and not r.abs_c1
            and r.c1 != col
        ),
        None,
    )
    if slot is None:
        return None, "no_operand"
    answer = refs[slot].c1
    others = refs[:slot] + refs[slot + 1 :]
    if any(r.sheet is None and r.contains(start, answer) for r in others):
        return None, "reused_operand"
    # Every candidate is built from the remaining operands, independent of the answer.
    sibling = next(
        (r.c1 for r in others if r.sheet is None and r.r1 == start and r.area == 1), None
    )
    target = header(grid, start, col)
    peer = header(grid, start, sibling) if sibling else set()
    samples = (start, (start + end) // 2, end)
    candidates, values = [], []
    for d in OFFSETS:
        c = col + d
        if c < 1 or any(r.sheet is None and r.contains(start, c) for r in others):
            continue
        types = [material(grid.get((row, c))) for row in samples]
        if not all(types):
            continue
        words = header(grid, start, c)
        # No values, results, links, or formula text from any copy of the target.
        delta = c - sibling if sibling else 0
        beside = int(bool(sibling) and abs(delta) == 1)
        context = [
            types.count("formula") / 3,
            len(set(types)) == 1,
            bool(words),
            bool(words & target),
            bool(words & peer),
            bool(words and words == peer),
            bool(words and words == target),
            beside,
            delta == -1,
            delta == 1,
            bool(sibling and min(sibling, col) < c < max(sibling, col)),
            bool(sibling and min(col, c) < sibling < max(col, c)),
            bool(sibling and (col - c) == 2 * (col - sibling)),
            bool(sibling and 2 * (col - c) == (col - sibling)),
            bool(len(refs) == 1 and d == -1),
            bool(parsed.functions and d == -1),
        ]
        candidates.append(d)
        values.append([float(d == j) for j in OFFSETS] + context)
    if answer - col not in candidates:
        return None, "answer_outside_candidates"
    if len(values) < 2:
        return None, "no_competitor"
    return Task(
        tuple(candidates), candidates.index(answer - col), np.asarray(values, float)
    ), "eligible"


def tasks(book, layout):
    grids = defaultdict(dict)
    columns = defaultdict(list)
    counts = Counter()
    for (s, a), value in book.items():
        r, c = formulas.split_address(a)
        grids[s][r, c] = value
        if material(value) == "formula":
            columns[s, c].append(r)
    pool = []
    for (s, c), rows in columns.items():
        grid = grids[s]
        previous, start, last = None, -1, -1
        for row in sorted(rows) + [None]:
            expr = formulas.parse(grid[row, c], row, c) if row is not None else None
            if (
                previous is not None
                and row == last + 1
                and expr.supported
                and expr.template == previous.template
            ):
                last = row
                continue
            if previous is not None and last - start >= 2:
                task, reason = make_task(grid, start, last, c, previous)
                counts[reason] += 1
                if task is not None:
                    order = hashlib.sha256(repr((layout, s, c, start)).encode()).digest()
                    pool.append((order, task))
            previous = expr if expr and expr.supported else None
            start = last = row
    return [task for _, task in sorted(pool, key=lambda p: p[0])[:LIMIT]], counts


def collect(job):
    cache, record = job
    layout = record["actual_layout"]
    sampled, counts = tasks(bulk.load_book(cache, record), layout)
    return operator_study.part(layout), sampled, counts


def fit(books, width):
    """Pairwise ridge regression. One vote per layout, split across runs then rivals."""
    lhs = np.zeros((width, width))
    rhs = np.zeros(width)
    for book in books:
        for t in book:
            x = t.features[:, :width]
            diff = x[t.correct] - np.delete(x, t.correct, axis=0)
            scale = 1 / (len(book) * len(diff))
            lhs += scale * (diff.T @ diff)
            rhs += scale * diff.sum(axis=0)
    return np.linalg.solve(lhs + np.eye(width) * RIDGE * len(books), rhs)


def credit(t, scores):
    top = np.isclose(scores, np.max(scores), atol=1e-12, rtol=0.0)
    return float(top[t.correct] / top.sum())


def compare(train, validation):
    location = fit(train, len(OFFSETS))
    full = fit(train, train[0][0].features.shape[1])
    scores = []
    for book in validation:
        results = []
        for t in book:
            results.append(
                [
                    1 / len(t.candidates),
                    credit(t, -np.abs(t.candidates)),
                    credit(t, t.features[:, : len(OFFSETS)] @ location),
                    credit(t, t.features @ full),
                ]
            )
        scores.append(np.array(results))
    names = ("chance", "nearest", "offset_only", "context")
    pooled = np.concatenate(scores)
    per_book = np.array([s.mean(axis=0) for s in scores])
    diff = per_book[:, 3] - per_book[:, 2]
    rng = np.random.default_rng(17)
    boot = rng.choice(diff, (2000, len(diff))).mean(axis=1)
    return dict(
        pooled=dict(zip(names, pooled.mean(axis=0).tolist())),
        layout_mean=dict(zip(names, per_book.mean(axis=0).tolist())),
        layout_gain=float(diff.mean()),
        bootstrap_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        layouts_better=int((diff > 1e-12).sum()),
        layouts_worse=int((diff < -1e-12).sum()),
    )


def run(source, out, workers):
    if out.exists():
        raise FileExistsError("Choose a fresh output path")
    cache, records, provenance = operator_study._books(source)
    jobs = [
        (cache, b)
        for b in records
        if operator_study.part(b["actual_layout"]) in ("train", "validation")
    ]
    data = {"train": [], "validation": []}
    stats = {k: Counter() for k in data}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, sampled, counts in pool.map(collect, jobs, chunksize=6):
            stats[split].update(counts)
            stats[split].update(
                layouts=1, contributing_layouts=int(bool(sampled)), sampled=len(sampled)
            )
            if sampled:
                data[split].append(sampled)
    if not all(data.values()):
        raise ValueError("Missing eligible layouts")
    result = dict(
        protocol="Recover the stored column of the first moving same-row reference in each vertical "
        "run of at least three. Condition on at least two candidates including the original. "
        "Fractional credit for ties. Bootstrap whole validation layouts, 2000 draws with seed 17. "
        "Stored references are weak labels. No fault detection metric or external test.",
        provenance_sha256=provenance,
        source_sha256=pretrain.digest(Path(__file__)),
        radius=RADIUS,
        cap=LIMIT,
        ridge=RIDGE,
        counts=stats,
        validation=compare(data["train"], data["validation"]),
    )
    engine.dump(out, result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("outputs/robust/clean-start"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    run(args.source, args.out, args.workers)
