"""Whole-workbook training & evaluation with multi-error ground truth."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import engine, pipeline
from .benchmark_data import REV, Labeled, read_labeled
from .contrast import extract, names
from .corpus import demo_books
from .evaluation import evaluate
from .features import EXTENDED_NAMES, FEATURE_NAMES

SEED = 17


@dataclass
class Prepared:
    item: Labeled
    layout: str
    keys: list
    unsupported: set
    x: np.ndarray
    y: np.ndarray


def prepare(books, groups, *, extended=True):
    # Keep every book in a split. Unannotated sheets supply context only.
    batch = []
    width = len(names(extended))
    for layout, members in groups.items():
        for name in members:
            item = books[name]
            rows = extract(item.book, extended=extended)
            keys = [k for k, v in rows.items() if k[0] in item.sheets and v.supported]
            unknown = {k for k, v in rows.items() if k[0] in item.sheets and not v.supported}
            x = np.asarray([rows[k].values for k in keys], float).reshape(-1, width)
            y = np.asarray([k in item.errors for k in keys], float)
            batch.append(Prepared(item, layout, keys, unknown, x, y))
    return batch


def training_data(batch, *, cap=64, extended=True):
    """Limit domination by large spreadsheets and mix in controlled faults."""
    rng = np.random.default_rng(SEED)
    xs, ys = [], []
    for b in batch:
        for label in (1, 0):
            ix = np.flatnonzero(b.y == label)
            if len(ix) > cap:
                ix = rng.choice(ix, cap, replace=False)
            xs.append(b.x[ix])
            ys.append(b.y[ix])
    demo = demo_books(SEED)
    split = pipeline.groups(demo, SEED)
    x, y, kinds = pipeline.training_rows(
        pipeline.cases(demo, split["train"], SEED), extended=extended
    )
    return (
        np.vstack([*xs, x]),
        np.concatenate([*ys, y]),
        dict(
            cap_per_book_per_class=cap,
            real_examples=sum(map(len, ys)),
            real_positives=int(sum(np.sum(a) for a in ys)),
            synthetic_by_kind=kinds,
        ),
    )


def threshold(batch, scores, beta=0.5, *, min_precision=0, min_recall=0):
    """Optimize pooled F-beta, returning the unconstrained best for diagnosis if infeasible."""
    total = sum(len(b.item.errors) for b in batch)
    y = np.concatenate([b.y for b in batch])
    p = np.concatenate(scores)
    if p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid validation scores")
    if not y.any():
        raise ValueError("No scorable validation errors")
    idx = np.argsort(-p)
    p = p[idx]
    ends = np.flatnonzero(np.r_[p[:-1] != p[1:], True])
    tp = np.cumsum(y[idx])[ends]
    f = (1 + beta**2) * tp / (beta**2 * total + ends + 1)
    feasible = (tp / (ends + 1) >= min_precision) & (tp / total >= min_recall)
    if feasible.any():
        f = np.where(feasible, f, -1)
    return float(p[ends[np.argmax(f)]])


def score(batch, net):
    return [net.forward(b.x)[2] for b in batch]


def _counts(b, scores, cut):
    truth = b.item.errors
    flags = {k for k, p in zip(b.keys, scores, strict=True) if p >= cut}
    hits = flags.intersection(truth)
    labeled_sheets = {s for s, a in truth}
    clean = b.item.sheets - labeled_sheets
    c = Counter(
        books=1,
        sheets=len(b.item.sheets),
        labels=len(truth),
        tp=len(hits),
        fp=len(flags) - len(hits),
        fn=len(truth) - len(hits),
        covered=int(b.y.sum()),
        scored=len(b.keys),
        unsupported=len(b.unsupported),
        unsupported_labels=len(b.unsupported.intersection(truth)),
        error_books=int(bool(truth)),
        books_hit=int(bool(hits)),
        clean_books=int(not truth),
        clean_book_alarms=int(not truth and bool(flags)),
        clean_sheets=len(clean),
        clean_sheet_alarms=len(clean.intersection(s for s, a in flags)),
    )
    for kind, keys in (
        ("formula", {k for k, v in truth.items() if v == "formula"}),
        ("missing", {k for k, v in truth.items() if v == "missing"}),
        ("serious", b.item.serious),
    ):
        c[kind + "_labels"] = len(keys)
        c[kind + "_covered"] = len(keys.intersection(b.keys))
        c[kind + "_hits"] = len(keys.intersection(hits))
    return c


def ratio(n, d):
    return n / d if d else None


def metrics(c):
    return dict(
        c,
        precision=ratio(c["tp"], c["tp"] + c["fp"]),
        recall=ratio(c["tp"], c["labels"]),
        f1=ratio(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]),
        coverage=ratio(c["covered"], c["labels"]),
        clean_sheet_alarm_rate=ratio(c["clean_sheet_alarms"], c["clean_sheets"]),
        clean_book_alarm_rate=ratio(c["clean_book_alarms"], c["clean_books"]),
    )


def intervals(groups):
    """Percentile bootstrap resampling whole layouts, keeping related books together."""
    counts = np.array([[c["tp"], c["fp"], c["fn"]] for c in groups], float)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(counts), size=(2000, len(counts)))
    tp, fp, fn = counts[draws].sum(axis=1).T
    result = {}
    for name, num, den in (
        ("precision", tp, tp + fp),
        ("recall", tp, tp + fn),
        ("f1", 2 * tp, 2 * tp + fp + fn),
    ):
        values = num[den > 0] / den[den > 0]
        result[name] = np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None
    return result


def report(batch, scores, cut):
    total = Counter()
    by_book = {}
    by_layout = defaultdict(Counter)
    cuts = cut if isinstance(cut, list) else [cut] * len(batch)
    for b, p, t in zip(batch, scores, cuts, strict=True):
        c = _counts(b, p, t)
        total.update(c)
        by_layout[b.layout].update(c)
        by_book[b.item.name] = metrics(c)
    return dict(
        metrics(total),
        threshold=None if isinstance(cut, list) else cut,
        by_book=by_book,
        layouts=len(by_layout),
        bootstrap_95=intervals(by_layout.values()),
    )


def folds(batch):
    """Rotate disjoint groups through fitting, calibration and evaluation once each."""
    layouts = sorted({b.layout for b in batch})
    np.random.default_rng(SEED).shuffle(layouts)
    index = {name: i % 5 for i, name in enumerate(layouts)}
    for i in range(5):
        j = (i + 1) % 5
        yield (
            [b for b in batch if index[b.layout] not in (i, j)],
            [b for b in batch if index[b.layout] == j],
            [b for b in batch if index[b.layout] == i],
        )


def cross_validate(cache, out, baseline, *, extended=True):
    """Diagnostic only. Never fit or score on the main test workbooks here."""
    books = read_labeled(cache)
    split = pipeline.groups({n: t.book for n, t in books.items()}, SEED)
    development = {**split["train"], **split["validation"]}
    prior, prior_cut = engine.Network.load(baseline, FEATURE_NAMES)
    old = prepare(books, development, extended=False)
    out.mkdir(parents=True, exist_ok=False)
    batch = prepare(books, development, extended=extended)
    schema = names(extended)
    held, predictions, cuts, details = [], [], [], []
    for i, (train, val, check) in enumerate(folds(batch), 1):
        print(f"Excel fold {i}/5", flush=True)
        x, y, _ = training_data(train, extended=extended)
        folder = out / f"fold-{i}"
        folder.mkdir()
        net, log = engine.train(x, y, schema, folder / "Miscell.xlsx", seed=SEED, epochs=12)
        cut = threshold(val, score(val, net))
        engine.dump(folder / "model.json", net.export(schema, cut))
        engine.dump(folder / "training.json", log)
        scores = score(check, net)
        held.extend(check)
        predictions.extend(scores)
        cuts.extend([cut] * len(check))
        details.append(
            dict(
                fold=i,
                training=log,
                validation_books=[b.item.name for b in val],
                evaluation=report(check, scores, cut),
            )
        )
    result = dict(
        source_commit=REV,
        seed=SEED,
        features=schema,
        development=development,
        baseline=report(old, score(old, prior), prior_cut),
        baseline_sha256=sha256(baseline.read_bytes()).hexdigest(),
        folds=details,
        pooled=report(held, predictions, cuts),
    )
    engine.dump(out / "report.json", result)
    return result


def discrepancies(batch, scores, cut):
    for b, p in zip(batch, scores, strict=True):
        values = dict(zip(b.keys, p.tolist(), strict=True))
        flagged = {k for k, v in values.items() if v >= cut}
        for key in sorted(flagged.symmetric_difference(b.item.errors)):
            if key in flagged:
                reason = "unmatched"
            elif key in b.unsupported:
                reason = "unsupported"
            elif key in values:
                reason = "below_threshold"
            else:
                reason = "not_candidate"
            yield dict(
                book=b.item.name,
                sheet=key[0],
                cell=key[1],
                label=b.item.errors.get(key),
                serious=key in b.item.serious,
                score=values.get(key),
                reason=reason,
            )


def benchmark(cache, out, baseline, *, fetch=False):
    start = perf_counter()
    prior, old_cut = engine.Network.load(baseline, FEATURE_NAMES)
    books = read_labeled(cache, fetch=fetch)
    splits = pipeline.groups({n: t.book for n, t in books.items()}, SEED)
    out.mkdir(parents=True, exist_ok=False)
    engine.dump(out / "split.json", dict(source_commit=REV, seed=SEED, groups=splits))
    train = prepare(books, splits["train"])
    val = prepare(books, splits["validation"])
    old_val = prepare(books, splits["validation"], extended=False)
    prior_val = score(old_val, prior)
    recalibrated = threshold(old_val, prior_val)
    x, y, sampling = training_data(train)
    print(f"Prepared {len(y)} examples. Starting Excel training.", flush=True)
    ready = perf_counter()
    net, log = engine.train(x, y, EXTENDED_NAMES, out / "Miscell.xlsx", seed=SEED, epochs=12)
    trained = perf_counter()
    val_scores = score(val, net)
    cut = threshold(val, val_scores)
    engine.dump(out / "model.json", net.export(EXTENDED_NAMES, cut))
    net, cut = engine.Network.load(out / "model.json", EXTENDED_NAMES)
    test = prepare(books, splits["test"])
    old = prepare(books, splits["test"], extended=False)
    test_scores = score(test, net)
    old_scores = score(old, prior)
    demo = demo_books(SEED)
    cases = pipeline.cases(demo, pipeline.groups(demo, SEED)["test"], SEED)
    trials, _, _ = pipeline.score_trials(cases, net, extended=True)
    results = dict(
        source_commit=REV,
        training=dict(log, **sampling),
        validation_objective="F0.5",
        baseline_sha256=sha256(baseline.read_bytes()).hexdigest(),
        validation=report(val, val_scores, cut),
        baseline_validation=report(old_val, prior_val, old_cut),
        baseline=report(old, old_scores, old_cut),
        baseline_retuned=report(old, old_scores, recalibrated),
        test=report(test, test_scores, cut),
        synthetic=evaluate(trials, cut),
        seconds=dict(
            prepare=ready - start,
            excel_and_verification=trained - ready,
            total=perf_counter() - start,
        ),
    )
    engine.dump(out / "test-failures.json", list(discrepancies(test, test_scores, cut)))
    engine.dump(out / "validation-failures.json", list(discrepancies(val, val_scores, cut)))
    engine.dump(out / "report.json", results)
    pipeline.audit(engine.ASSETS / "Campus.xlsx", out / "model.json", out)
    return results
