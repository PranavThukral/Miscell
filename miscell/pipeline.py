"""Group originals before mutation. Only numeric features and binary training labels reach Excel."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from . import engine
from .augmented import PATTERNS, ROLES, TABLE, names
from .contrast import FEATURES as CONTRAST_FEATURES
from .contrast import MODE, Contrast, extract
from .corpus import demo_books, fingerprint, mutate
from .evaluation import Trial, choose_threshold, evaluate, failures
from .features import EXTENDED_NAMES, FEATURE_NAMES
from .formulas import address, parse, split_address
from .xlsx import highlight, read_book


def groups(books, seed):
    """One representative per layout. Split before looking at any mutation."""
    families = defaultdict(list)
    for name, book in sorted(books.items()):
        families[fingerprint(book)].append(name)
    keys = sorted(families)
    if len(keys) < 5:
        raise ValueError("Need at least five distinct workbook families to split")
    random.Random(seed).shuffle(keys)
    size = max(1, round(0.2 * len(keys)))
    ordering = {"train": keys[2 * size :], "validation": keys[size : 2 * size], "test": keys[:size]}
    return {part: {key: families[key] for key in keys} for part, keys in ordering.items()}


@dataclass
class Case:
    id: str
    family: str
    kind: str
    book: dict
    target: tuple[str, str] | None = None
    silent: bool | None = None
    original: object = None


def cases(books, families, seed):
    for key, members in families.items():
        name = members[0]
        original = books[name]
        yield Case(name + "#0", name, "clean", original)
        group_seed = int.from_bytes(hashlib.sha256(f"{seed}/{key}".encode()).digest()[:4], "big")
        for i, m in enumerate(mutate(original, seed=group_seed), 1):
            if original.get(m.key) == m.book.get(m.key):
                raise ValueError("Mutation did not change the advertised cell")
            yield Case(f"{name}#{i}", name, m.kind, m.book, m.key, m.silent, m.before)


def training_rows(items, *, extended=False):
    """Include clean originals plus controls adjacent to injected faults."""
    xs, ys = [], []
    kinds = Counter()
    for item in items:
        keep = None
        if item.target:
            sheet, addr = item.target
            r, c = split_address(addr)
            # Re-evaluate the affected neighborhood, including hard negatives.
            keep = {
                (sheet, address(i, j))
                for i, j in [(r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
                if i > 0 and j > 0
            }
        rows = extract(item.book, keys=keep, extended=extended)
        for key, row in sorted(rows.items()):
            if not row.supported:
                continue
            hit = key == item.target
            xs.append(row.values)
            ys.append(int(hit))
            kinds[item.kind if hit else "control"] += 1
    return np.asarray(xs, float), np.asarray(ys, float), dict(kinds)


def predict(rows, network):
    keys = [k for k, row in rows.items() if row.supported]
    scores = dict.fromkeys(rows)
    if keys:
        x = np.array([rows[k].values for k in keys], dtype=float)
        scores.update(zip(keys, network.forward(x)[2].tolist()))
    return scores


def neighbor_rule(book, scores):
    """Does a cell disagree with matching immediate neighbors on either axis?"""
    templates = {}
    for k, value in book.items():
        if isinstance(value, str) and value.startswith("="):
            templates[k] = parse(value, *split_address(k[1])).template
    flags = {}
    for key, score in scores.items():
        if score is None:
            flags[key] = None
            continue
        sheet, cell = key
        r, c = split_address(cell)
        flags[key] = 0.0
        for dr, dc in [(1, 0), (0, 1)]:
            if r <= dr or c <= dc:
                continue
            before = templates.get((sheet, address(r - dr, c - dc)))
            after = templates.get((sheet, address(r + dr, c + dc)))
            if before and before == after and templates.get(key) != before:
                flags[key] = 1.0
    return flags


def score_trials(items, network, *, extended=False):
    trials, baseline, evidence = [], [], {}
    for item in items:
        scores = predict(extract(item.book, extended=extended), network)
        args = (item.id, item.family, item.kind, item.target)
        trials.append(Trial(*args, scores))
        baseline.append(Trial(*args, neighbor_rule(item.book, scores)))
        if item.target is not None:
            evidence[item.id] = dict(
                before=item.original, after=item.book.get(item.target), silent=item.silent
            )
    return trials, baseline, evidence


def read_corpus(folder):
    books = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".xlsx" and not path.name.startswith("~$"):
            books[path.relative_to(folder).as_posix()] = read_book(path)
    return books


def run(folder, out, *, seed=17, epochs=12):
    if folder is not None and (
        out.resolve() == folder.resolve() or folder.resolve() in out.resolve().parents
    ):
        raise ValueError("Keep training output outside the corpus")
    start = perf_counter()
    books = demo_books(seed=seed) if folder is None else read_corpus(folder)
    splits = groups(books, seed)
    out.mkdir(parents=True, exist_ok=False)
    origin = "generated" if folder is None else "local / unverified originals"
    engine.dump(out / "split.json", dict(seed=seed, source=origin, groups=splits))
    ready = perf_counter()
    x, y, kinds = training_rows(cases(books, splits["train"], seed))
    prepared = perf_counter()
    network, training = engine.train(
        x, y, FEATURE_NAMES, out / "Miscell.xlsx", seed=seed, epochs=epochs
    )
    trained = perf_counter()
    training["rows_by_kind"] = kinds
    val, _, val_info = score_trials(cases(books, splits["validation"], seed), network)
    if not any(t.target and t.scores.get(t.target) is not None for t in val):
        raise ValueError("No scorable validation faults. Use a more diverse corpus.")
    threshold = choose_threshold(val)
    engine.dump(out / "model.json", network.export(FEATURE_NAMES, threshold))
    # Use the exact exported artifact on test, after freezing the validation threshold.
    network, threshold = engine.Network.load(out / "model.json", FEATURE_NAMES)
    validated = perf_counter()
    test, rule, test_info = score_trials(cases(books, splits["test"], seed), network)
    if not any(t.target for t in test):
        raise ValueError("No test mutations available for this corpus")
    report = dict(
        source=origin,
        training=training,
        validation=evaluate(val, threshold),
        test=evaluate(test, threshold),
        neighbor_rule=evaluate(rule, 1.0),
    )
    silent = [t for t in test if t.target and test_info[t.id]["silent"] is True]
    report["silent_test"] = evaluate(silent, threshold)
    report["seconds"] = dict(
        load_and_split=ready - start,
        training_data=prepared - ready,
        excel_and_verification=trained - prepared,
        validation=validated - trained,
        test=perf_counter() - validated,
        total_to_metrics=perf_counter() - start,
    )
    engine.dump(out / "report.json", report)
    for part, trials, info in [("validation", val, val_info), ("test", test, test_info)]:
        engine.dump(out / f"{part}-failures.json", failures(trials, threshold))
        engine.dump(
            out / f"{part}-trials.json",
            [
                dict(
                    id=t.id,
                    family=t.family,
                    kind=t.kind,
                    target=t.target,
                    change=info.get(t.id),
                    scores=[[s, a, p] for (s, a), p in sorted(t.scores.items())],
                )
                for t in trials
            ],
        )
    return report


def load_auditor(model):
    """Dispatch on the serialized schema, preserving original demo models."""
    schema = json.loads(Path(model).read_text(encoding="utf-8"))["features"]
    if schema == list(CONTRAST_FEATURES):
        return *Contrast.read(model), MODE
    if len(schema) > len(EXTENDED_NAMES):
        for mode in (TABLE, PATTERNS, ROLES):
            if schema == list(names(mode)):
                net, cut = engine.Network.load(model, names(mode))
                return net, cut, mode
        raise ValueError("Model and feature schema differ")
    network, threshold = engine.Network.load(model, FEATURE_NAMES, alternate=EXTENDED_NAMES)
    return network, threshold, network.w.shape[1] == len(EXTENDED_NAMES) + 1


def audit(source, model, out, operator_model=None):
    network, threshold, extended = load_auditor(model)
    if operator_model is not None:
        from .operators import load

        operator_net, operator_cut = load(Path(operator_model))
    book = read_book(source)
    rows = extract(book, extended=extended)
    scores = predict(rows, network)
    flagged = sorted(
        (k for k, v in scores.items() if v is not None and v >= threshold),
        key=lambda k: (-scores[k], k),
    )
    findings = [
        dict(
            sheet=k[0],
            address=k[1],
            score=scores[k],
            evidence=rows[k].reasons,
            dependents=rows[k].dependents,
            observed=book.get(k),
            neighbor_formula=rows[k].expected,
        )
        for k in flagged
    ]
    unknown = [
        dict(sheet=k[0], address=k[1], reason=r.reasons) for k, r in rows.items() if not r.supported
    ]
    result = dict(
        source=source.name,
        threshold=threshold,
        candidates=len(rows),
        scored=len(rows) - len(unknown),
        unsupported=unknown,
        findings=findings,
    )
    marked_keys = flagged
    if operator_model is not None:
        from .operator_review import Coverage, review

        coverage = Coverage()
        extra = review(book, operator_net, operator_cut, coverage=coverage)
        base_keys = set(flagged)
        result["operator"] = dict(
            coverage=dict(coverage.counts),
            threshold=operator_cut,
            findings=[
                dict(
                    sheet=k[0],
                    address=k[1],
                    observed=book.get(k),
                    **extra[k],
                    base_score=scores.get(k),
                    base_flagged=k in base_keys,
                )
                for k in sorted(extra, key=lambda k: (-extra[k]["score"], k))
            ],
        )
        marked_keys = sorted(base_keys | set(extra))
    out.mkdir(parents=True, exist_ok=True)
    marked = out / (source.stem + ".review.xlsx")
    report = out / (source.stem + ".json")
    if report.exists() or marked.exists():
        raise FileExistsError("Audit output exists. Choose a new output directory.")
    highlight(source, marked, marked_keys)
    if read_book(marked) != book:
        raise ValueError("Unexpected formula or value change in highlighted copy")
    engine.dump(report, result)
    return result
