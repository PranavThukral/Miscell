"""Rank training recipes by workbook-grouped out-of-fold performance."""

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

from . import benchmark as b
from . import continue_training, improve


@dataclass(frozen=True)
class Recipe:
    name: str
    sampler: str
    epochs: int = 8
    rate: float = 0.08
    cap: int = 64
    balance: bool = False
    drop: float = 0.0
    noise: float = 0.0
    refinement: int = 0


RECIPES = (
    Recipe("uniform", "uniform"),
    Recipe("mix", "mix"),
    Recipe("mix-balanced", "mix", balance=True),
    Recipe("unique", "unique", balance=True),
    Recipe("regularized", "mix", rate=0.05, drop=0.08),
    Recipe("jitter", "mix", rate=0.05, noise=0.04),
    Recipe("refine", "uniform", refinement=3),
    Recipe("coverage", "unique", cap=128, refinement=3),
)


def _select(x, p, ids, limit, scheme, rng, target):
    if scheme not in ("mix", "uniform", "unique", "highest"):
        raise ValueError("Unknown sampling strategy")
    ids = rng.permutation(ids)
    if scheme == "unique" and len(ids) > 1:
        # Preserve some extra weight on repeated patterns without letting copies
        # consume all slots. The class is fixed, so conflicting labels survive.
        _, first, count = np.unique(x[ids], axis=0, return_index=True, return_counts=True)
        ids = np.repeat(ids[first], np.minimum(2, count))
        rng.shuffle(ids)
    if len(ids) <= limit or scheme == "uniform":
        return ids[:limit]
    if scheme == "highest":
        return ids[np.argsort(-p[ids], kind="stable")[:limit]]
    # Keep a uniform half even on sheets with many confident errors.
    n = limit // 2
    rest = ids[n:]
    rank = np.argsort(p[rest] if target else -p[rest], kind="stable")
    return np.r_[ids[:n], rest[rank[: limit - n]]]


def examples(train, start, replay, recipe, seed, *, sample_width=None, sampling_scores=None):
    rng = np.random.default_rng(seed)
    xs, ys, kinds = [], [], []
    if sampling_scores is None:
        sampling_scores = b.score(train, start)
    for book, scores in zip(train, sampling_scores, strict=True):
        for c in (1, 0):
            ids = np.flatnonzero(book.y == c)
            keep = _select(
                book.x[:, :sample_width], scores, ids, recipe.cap, recipe.sampler, rng, c
            )
            xs.append(book.x[keep])
            ys.append(book.y[keep])
            kinds.extend(book.item.errors.get(book.keys[i], "") for i in keep)
    x, y = np.vstack(xs), np.concatenate(ys)
    if recipe.balance:
        x, y = improve.balance(x, y, np.array(kinds), rng)
    x, y = improve.regularize(x, y, rng, drop=recipe.drop, noise=recipe.noise)
    return np.vstack([x, replay[0]]), np.concatenate([y, replay[1]])


def stages(recipe):
    yield recipe
    if recipe.refinement:
        yield Recipe("refinement", "highest", epochs=recipe.refinement, rate=0.02, balance=True)


def simulate(train, start, replay, recipe, seed):
    net = continue_training.widen(start, train[0].x.shape[1])
    for index, stage in enumerate(stages(recipe)):
        x, y = examples(train, net, replay, stage, seed + index)
        net, _ = improve.rehearse(
            net, x, y, seed=seed + index, epochs=stage.epochs, rate=stage.rate
        )
    return net


def average_precision(y, scores, labels):
    """Area of precision steps at each distinct score. Include uncovered errors as misses."""
    if not labels:
        return None
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores)
    ranked = scores[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    tp = np.cumsum(y[order])[ends]
    return float((np.diff(np.r_[0, tp]) @ (tp / (ends + 1))) / labels)


def assess(batch, scores, thresholds):
    totals = Counter()
    by_group = {}
    for book, p, t in zip(batch, scores, thresholds, strict=True):
        c = b._counts(book, p, t)
        totals.update(c)
        by_group.setdefault(book.layout, []).append((book, p, c))
    ap, f1 = [], []
    for group in by_group.values():
        c = sum((row[2] for row in group), Counter())
        if c["labels"]:
            ap.append(
                average_precision(
                    np.concatenate([book.y for book, _, _ in group]),
                    np.concatenate([s for _, s, _ in group]),
                    c["labels"],
                )
            )
            f1.append(b.metrics(c)["f1"])
    if not ap:
        raise ValueError("Need labeled groups for assessment")
    m = b.metrics(totals)
    return dict(
        **{
            k: m[k]
            for k in (
                "tp",
                "fp",
                "fn",
                "labels",
                "precision",
                "recall",
                "f1",
                "formula_hits",
                "missing_hits",
                "clean_book_alarms",
                "clean_books",
                "clean_sheet_alarms",
            )
        },
        mean_layout_ap=float(np.mean(ap)),
        mean_layout_f1=float(np.mean(f1)),
        lower_quartile_f1=float(np.quantile(f1, 0.25)),
        layouts=len(by_group),
    )


def cross_validate(batch, replay, initial, recipe, seed, *, fit=simulate):
    """Fit, calibrate and score on three disjoint groups for every fold."""
    held, scores, cuts, details = [], [], [], []
    for train, val, test in b.folds(batch):
        if not all([train, val, test]):
            raise ValueError("At least five distinct layouts required")
        net = fit(train, initial, replay, recipe, seed)
        cut = b.threshold(val, b.score(val, net), beta=0.5)
        out = b.score(test, net)
        held.extend(test)
        scores.extend(out)
        cuts.extend([cut] * len(test))
        details.append(
            dict(
                test_layouts=sorted({x.layout for x in test}),
                cut=cut,
                metrics=assess(test, out, [cut] * len(test)),
            )
        )
    return dict(seed=seed, recipe=asdict(recipe), metrics=assess(held, scores, cuts), folds=details)


def rank(results):
    """Reward both ranking and detection, without sacrificing smaller layouts."""

    def points(r):
        m = r["metrics"]
        return (m["f1"] + m["mean_layout_f1"] + m["mean_layout_ap"]) / 3

    return min(points(r) for r in results)
