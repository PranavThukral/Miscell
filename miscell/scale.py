"""Scale Excel training to thousands of real workbooks without touching the locked benchmark.

    python -m miscell.scale --cache outputs/scale/cache --out outputs/scale/run --workers 6 --target 7000

Stage one turns manifest workbooks into cached numeric rows, one file per book, in a fixed
layout-diverse order. --prepare-only stops there and any rerun resumes. Stage two rehearses data
mixtures in NumPy on validation, trains the chosen one in desktop Excel, checks it against the
replay, freezes the threshold on disk and only then scores the test workbooks.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from . import benchmark, benchmark_data, corpus, engine, features, pipeline
from .corpus import demo_books, fingerprint
from .evaluation import evaluate
from .features import EXTENDED_NAMES, FEATURE_NAMES

SEED = benchmark.SEED
RATE = 0.15
WIDTH = len(EXTENDED_NAMES)
SCHEMA = json.loads((engine.ASSETS / "extended.json").read_text(encoding="utf-8"))
HALF = SCHEMA["batch"] // 2  # rows of each class in one Excel update
ALPHAS = (0.3, 0.5, 0.7)  # share of each class held by the strong benchmark rows
EPOCHS = (3, 4, 6)
UPDATES = 12_000  # about 95 s at the measured 8 ms per Excel update
SECONDS_PER_UPDATE = 0.008
KEEP = 64  # rows of each class cached per workbook
PER_BOOK = 16  # rows of each class one workbook may give a mixture
MAX_CELLS = 200_000
FIELDS = dict(id=str, source=str, layout=str, path=str, formulas=int, cells=int)
FINAL = (
    "rehearsal.json",
    "Miscell.xlsx",
    "model.json",
    "frozen.json",
    "training.json",
    "provenance.json",
    "report.json",
    "test-failures.json",
    "validation-failures.json",
    "Campus.json",
    "Campus.review.xlsx",
    "feedback.json",
    "rounds",
)
_ID = re.compile(r"[0-9A-Za-z_-]{1,128}")


class Shortfall(RuntimeError):
    pass


def _digest(text):
    return hashlib.sha256(f"{SEED}/{text}".encode()).hexdigest()


def _seed(text):
    return int(_digest(text)[:8], 16)


def locked_split(research):
    path = Path(research) / "locked-split.json"
    if not path.exists():
        path = engine.ASSETS / "locked-split.json"
    split = json.loads(path.read_text(encoding="utf-8"))
    layouts = frozenset(k for part in split.values() for k in part)
    return split, layouts, hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest(cache):
    path = Path(cache) / "manifest.jsonl"
    raw = path.read_bytes()
    records, seen, duplicates = [], set(), 0
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError as e:
            raise ValueError(f"{path}:{n}: {e}") from None
        if (
            not isinstance(r, dict)
            or any(
                not isinstance(r.get(k), t) or isinstance(r.get(k), bool) for k, t in FIELDS.items()
            )
            or not _ID.fullmatch(r["id"])
        ):
            raise ValueError(f"{path}:{n}: malformed manifest record")
        if r["id"] in seen:
            duplicates += 1
            continue
        seen.add(r["id"])
        records.append(r)
    return records, duplicates, hashlib.sha256(raw).hexdigest()


def reserved(layout):
    """Assign whole unseen layout groups to the injected-error challenge."""
    return int(layout, 16) % 10 == 0


def order(records, exclude, max_cells=MAX_CELLS, *, reserve=False):
    """Round-robin over layouts: the k-th book of a layout waits for every layout's (k-1)-th."""
    skipped = Counter()
    families = defaultdict(list)
    for r in records:
        if r["layout"] in exclude:
            skipped["benchmark_layout"] += 1
        elif reserve and not re.fullmatch("[0-9a-f]{16}", r["layout"]):
            skipped["invalid_layout"] += 1
        elif reserve and reserved(r["layout"]):
            skipped["challenge_layout"] += 1
        elif r["formulas"] < 1:
            skipped["no_formulas"] += 1
        elif r["cells"] > max_cells:
            skipped["too_large"] += 1
        else:
            families[r["layout"]].append(r)
    ranked = []
    for members in families.values():
        members.sort(key=lambda r: _digest(r["id"]))
        ranked += [(rank, _digest(r["id"]), r) for rank, r in enumerate(members)]
    ranked.sort(key=lambda t: t[:2])
    return [r for *_, r in ranked], skipped


def _write(path, save):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as stream:
        save(stream)
    os.replace(tmp, path)


def _skip(folder, rid, reason):
    _write(folder / f"{rid}.skip", lambda f: f.write(json.dumps(dict(reason=reason)).encode()))
    return reason


def _state(folder, rid):
    if (folder / f"{rid}.npz").exists():
        return "ok"
    skip = folder / f"{rid}.skip"
    if skip.exists():
        return json.loads(skip.read_text(encoding="utf-8"))["reason"]
    return None


def _extract(job):
    """Worker: one workbook to cached numeric rows, or a recorded reason. Pure in the record."""
    cache, record, folder, loader, maker, exclude = job
    rid = record["id"]
    try:
        book = loader(Path(cache), record)
        layout = fingerprint(book)
        if layout in exclude:
            return _skip(folder, rid, "benchmark_layout")
        xs, ys, kinds, invalid = [], [], [], 0
        for kind, values, target in maker(book, _seed("pairs/" + rid)):
            v = np.asarray(values, dtype=float)
            if v.shape == (WIDTH,) and np.isfinite(v).all() and target in (0, 1):
                xs.append(v)
                ys.append(int(target))
                kinds.append(str(kind))
            else:
                invalid += 1
    except ImportError:
        raise
    except Exception as e:
        return _skip(folder, rid, f"error: {type(e).__name__}: {e}"[:300])
    y = np.asarray(ys, np.int8)
    if not len(y):
        return _skip(folder, rid, "no_rows")
    if not y.any() or y.all():
        return _skip(folder, rid, "no_fault" if not y.any() else "no_control")
    rng = np.random.default_rng(_seed("rows/" + rid))
    keep = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:KEEP] for c in (0, 1)])
    arrays = dict(
        x=np.asarray(xs)[keep],
        y=y[keep],
        kind=np.asarray(kinds)[keep],
        layout=np.asarray(layout),
        available=np.asarray([np.sum(y == 0), np.sum(y == 1)]),
        invalid=np.asarray(invalid),
    )
    _write(folder / f"{rid}.npz", lambda f: np.savez(f, **arrays))
    return "ok"


def _code(*functions):
    from . import context, formulas

    files = {Path(sys.modules[f.__module__].__file__) for f in functions}
    files.update(Path(m.__file__) for m in (corpus, features, context, formulas))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(files)}


def _claim(folder, code):
    """Never mix rows from different extraction code in one cache."""
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(seed=SEED, width=WIDTH, keep=KEEP, code=code)
    path = folder / "meta.json"
    if not path.exists():
        engine.dump(path, meta)
    elif json.loads(path.read_text(encoding="utf-8")) != meta:
        raise ValueError(f"{folder} holds rows from different extraction code. Use a new --out.")


def prepare(
    cache,
    out,
    *,
    target,
    exclude,
    workers=1,
    max_cells=MAX_CELLS,
    retry_failed=False,
    loader=None,
    maker=None,
    reserve=False,
):
    """Cache rows until the first `target` usable workbooks in priority order are known.

    The selection depends only on the manifest and the per-book results, never on timing."""
    if loader is None:
        from .bulk import load_book as loader
    if maker is None:
        from .pairs import examples as maker
    cache, out = Path(cache), Path(out)
    folder = out / "rows"
    records, duplicates, digest = read_manifest(cache)
    queue, skipped = order(records, exclude, max_cells, reserve=reserve)
    code = _code(loader, maker)
    _claim(folder, code)
    if retry_failed:
        for path in folder.glob("*.skip"):
            if json.loads(path.read_text(encoding="utf-8"))["reason"].startswith("error"):
                path.unlink()
    usable, reasons, i = [], Counter(), 0
    pool = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with pool:
        while True:
            while i < len(queue) and len(usable) < target:
                state = _state(folder, queue[i]["id"])
                if state is None:
                    break
                if state == "ok":
                    usable.append(queue[i])
                else:
                    reasons[state.split(":")[0]] += 1
                i += 1
            if len(usable) >= target or i == len(queue):
                break
            need = target - len(usable)
            window = queue[i : i + max(8 * workers, need + need // 5)]
            jobs = [
                (cache, r, folder, loader, maker, exclude)
                for r in window
                if _state(folder, r["id"]) is None
            ]
            print(f"Extracting {len(jobs)} workbooks, {len(usable)}/{target} usable", flush=True)
            began = perf_counter()
            results = pool.map(_extract, jobs, chunksize=4) if workers > 1 else map(_extract, jobs)
            for n, _ in enumerate(results, 1):
                if n % 500 == 0:
                    print(f"  {n}/{len(jobs)}  {n / (perf_counter() - began):.1f}/s", flush=True)
    plan = dict(
        target=target,
        seed=SEED,
        manifest_sha256=digest,
        code=code,
        manifest=len(records),
        duplicates=duplicates,
        skipped=dict(skipped),
        eligible=len(queue),
        reserved_challenge=reserve,
        examined=i,
        unusable=dict(reasons),
        usable=len(usable),
        layouts=len({r["layout"] for r in usable}),
        shortfall=len(usable) < target,
        selected=[r["id"] for r in usable],
    )
    engine.dump(out / "plan.json", plan)
    if plan["shortfall"]:
        raise Shortfall(
            f"Only {len(usable)} usable workbooks of {target} after all {len(queue)} eligible "
            f"(unusable {dict(reasons)}, skipped {dict(skipped)}). Rows in {folder} are kept: "
            "add workbooks to the manifest, use --retry-failed or lower --target, then rerun."
        )
    return dict(plan, selected=usable)


@dataclass
class Rows:
    record: dict
    layout: str
    x: np.ndarray
    y: np.ndarray
    kind: np.ndarray
    available: list


def load_rows(folder, record, cap=PER_BOOK):
    """Cached rows are already shuffled per book. Keep the first `cap` of each class."""
    with np.load(Path(folder) / f"{record['id']}.npz") as d:
        y = d["y"]
        keep = np.concatenate([np.flatnonzero(y == c)[:cap] for c in (0, 1)])
        return Rows(
            record,
            str(d["layout"]),
            d["x"][keep],
            y[keep],
            d["kind"][keep],
            d["available"].tolist(),
        )


def waterfill(counts, budget, cap=PER_BOOK):
    """Spread a row budget over books as evenly as possible. Earlier books take leftovers."""
    counts = np.minimum(np.asarray(counts, int), cap)
    if counts.sum() <= budget:
        return counts
    lo, hi = 0, int(counts.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if np.minimum(counts, mid).sum() <= budget else (lo, mid - 1)
    take = np.minimum(counts, lo)
    take[np.flatnonzero(counts > lo)[: budget - take.sum()]] += 1
    return take


def synthetic_training(count, *, seed=SEED, extended=True):
    """One positive, its exact control, and hard negatives from each generated exercise."""
    from .augmented import PATTERNS, ROLES
    from .contrast import extract
    from .synthetic import generate

    xs, ys = [], []
    kinds, families = Counter(), Counter()
    silent = 0
    seen = set()
    for case in generate(seed=seed, count=count):
        changed = {
            k for k in case.clean.keys() | case.book.keys() if case.clean.get(k) != case.book.get(k)
        }
        if changed != {case.target}:
            raise ValueError("An exercise must change only its stated target")
        digest = hashlib.sha256(repr(sorted(case.book.items())).encode()).digest()
        if digest in seen:
            raise ValueError("Duplicate generated exercise")
        seen.add(digest)
        clean = extract(case.clean, extended=extended)
        # Choose the same controls in a paired comparison. Extra evidence in the
        # wider schema must not change which labeled examples enter either fit.
        selection = extract(case.clean, extended=PATTERNS) if extended == ROLES else clean
        bad = extract(case.book, keys={case.target}, extended=extended)
        if any(case.target not in rows or not rows[case.target].supported for rows in (clean, bad)):
            raise ValueError(f"Unsupported generated target in {case.family}")
        xs.extend((bad[case.target].values, clean[case.target].values))
        ys.extend((1, 0))
        # Include plausible exceptions and actual input numbers as controls.
        others = [(k, r) for k, r in clean.items() if k != case.target and r.supported]
        rng = np.random.default_rng(_seed("exercise/" + digest.hex()))
        for is_formula in (True, False):
            options = [(k, r) for k, r in others if (r.kind == "formula") == is_formula]
            exceptions = [r for k, r in options if k in case.exceptions]
            prefer = [r for k, r in options if selection[k].reasons or r.get("aggregate")]
            pool = exceptions or prefer or [r for _, r in options]
            if pool:
                xs.append(pool[rng.integers(len(pool))].values)
                ys.append(0)
        kinds[case.kind] += 1
        families[case.family] += 1
        silent += int(case.silent)
    if len(seen) != count:
        raise ValueError("Unexpected exercise count")
    return (
        np.asarray(xs, float),
        np.asarray(ys, float),
        dict(
            exercises=count,
            silent=silent,
            examples=len(ys),
            positives=sum(ys),
            by_kind=dict(kinds),
            by_family=dict(families),
            seed=seed,
        ),
    )


def mixture(strong, bulk, alpha, epochs, updates=UPDATES):
    """Fill each class up to the update budget. Strong rows repeat to hold share alpha.

    Bulk rows are spread across workbooks so each one contributes, without drowning labels."""
    if not 0 < alpha < 1:
        raise ValueError("Mixing share must lie in (0, 1)")
    sx, sy = strong
    budget = HALF * (updates // epochs)
    xs, ys, copies = [], [], []
    take = np.zeros((len(bulk), 2), int)
    for c in (0, 1):
        s = sx[sy == c]
        k = max(1, round(alpha * budget / len(s)))
        room = max(0, budget - k * len(s))
        take[:, c] = waterfill([int(np.sum(b.y == c)) for b in bulk], room)
        used = int(take[:, c].sum())
        if used < room:  # scarce bulk rows: keep the strong share near alpha
            k = max(1, round(alpha / (1 - alpha) * used / len(s)))
        copies.append(k)
        xs.append(np.tile(s, (k, 1)))
        xs += [b.x[b.y == c][:n] for b, n in zip(bulk, take[:, c]) if n]
        ys.append(np.full(k * len(s) + used, float(c)))
    x, y = np.vstack(xs), np.concatenate(ys)
    sizes = [int(np.sum(y == c)) for c in (0, 1)]
    strong_rows = [copies[c] * int(np.sum(sy == c)) for c in (0, 1)]
    used = take.sum(axis=1) > 0
    updates_ = epochs * -(-max(sizes) // HALF)
    info = dict(
        alpha=alpha,
        epochs=epochs,
        class_budget=budget,
        strong_copies=copies,
        strong_rows=strong_rows,
        bulk_rows=take.sum(axis=0).tolist(),
        strong_share=[round(strong_rows[c] / sizes[c], 4) for c in (0, 1)],
        books_used=int(used.sum()),
        books_with_both=int((take > 0).all(axis=1).sum()),
        layouts_used=len({b.layout for b, u in zip(bulk, used) if u}),
        planned_updates=updates_,
        estimated_seconds=round(updates_ * SECONDS_PER_UPDATE),
    )
    return x, y, info, take


def rehearse(x, y, epochs, seed=SEED, rate=RATE):
    """The exact NumPy reference engine.train checks Excel against, without Excel."""
    rng = np.random.default_rng(seed)
    batches = engine.make_batches(x, y, SCHEMA["batch"], rng)
    net = engine.initial(x.shape[1], SCHEMA["hidden"], rng)
    order_ = [rng.permutation(len(batches)).tolist() for _ in range(epochs)]
    losses = [float(np.mean([net.step(*batches[i], rate) for i in ep])) for ep in order_]
    return net, losses


def _brief(m):
    tp, fp, fn = m["tp"], m["fp"], m["fn"]
    keys = ("threshold", "tp", "fp", "fn", "labels", "precision", "recall", "f1")
    return dict({k: m[k] for k in keys}, f05=1.25 * tp / (1.25 * tp + 0.25 * fn + fp or 1))


def _passes(m, floors):
    return all(m[k] is not None and m[k] >= floors[k] for k in ("precision", "recall"))


def validation_cut(batch, scores, floors):
    """Prefer an attainable F0.5 optimum within the specified precision/recall region."""
    return benchmark.threshold(
        batch, scores, min_precision=floors["precision"], min_recall=floors["recall"]
    )


def run(
    cache,
    out,
    *,
    research,
    baseline,
    target,
    workers=1,
    updates=UPDATES,
    alphas=ALPHAS,
    epochs=EPOCHS,
    min_precision=0.8,
    min_recall=0.2,
    max_cells=MAX_CELLS,
    retry_failed=False,
    loader=None,
    maker=None,
    reserve=False,
    exercises=0,
    rounds=1,
    patience=3,
):
    start = perf_counter()
    out = Path(out)
    clash = [n for n in FINAL if (out / n).exists()]
    if clash:
        raise FileExistsError(f"{out} already holds results ({', '.join(clash)}). Use a new --out.")
    locked, exclude, split_sha = locked_split(research)
    prior, prior_cut = engine.Network.load(baseline, EXTENDED_NAMES, alternate=FEATURE_NAMES)
    prior_extended = prior.w.shape[1] == WIDTH + 1
    plan = prepare(
        cache,
        out,
        target=target,
        exclude=exclude,
        workers=workers,
        max_cells=max_cells,
        retry_failed=retry_failed,
        loader=loader,
        maker=maker,
        reserve=reserve,
    )
    staged = perf_counter()
    bulk = [load_rows(out / "rows", r) for r in plan["selected"]]
    if any(b.layout in exclude for b in bulk):
        raise ValueError("A benchmark layout reached the bulk rows")
    if reserve and any(reserved(b.layout) for b in bulk):
        raise ValueError("A challenge layout reached the bulk rows")
    books = benchmark_data.read_labeled(research)
    split = pipeline.groups({n: t.book for n, t in books.items()}, SEED)
    if split != locked:
        raise ValueError("Benchmark split differs from locked-split.json")
    train = benchmark.prepare(books, split["train"])
    val = benchmark.prepare(books, split["validation"])
    sx, sy, sampling = benchmark.training_data(train)
    if exercises:
        xx, yy, detail = synthetic_training(exercises)
        sampling["additional_exercises"] = detail
        sx, sy = np.vstack([sx, xx]), np.concatenate([sy, yy])
    old_val = (
        val if prior_extended else benchmark.prepare(books, split["validation"], extended=False)
    )
    prior_val = benchmark.score(old_val, prior)
    base_val = benchmark.report(old_val, prior_val, prior_cut)
    floors = dict(precision=min_precision, recall=min_recall)
    print(
        f"{len(bulk)} bulk workbooks, {len(sy)} strong rows. Baseline validation "
        f"precision {base_val['precision']}, recall {base_val['recall']}",
        flush=True,
    )
    table, nets = [], {}
    for e in epochs:
        for a in alphas:
            x, y, info, _ = mixture((sx, sy), bulk, a, e, updates)
            net, losses = rehearse(x, y, e)
            scores = benchmark.score(val, net)
            m = _brief(benchmark.report(val, scores, validation_cut(val, scores, floors)))
            feasible = (
                info["books_with_both"] >= target and info["planned_updates"] <= 1.1 * updates
            )
            table.append(dict(info, **m, feasible=feasible, passes=feasible and _passes(m, floors)))
            table[-1]["loss"] = losses
            nets[a, e] = net
            print(
                f"  alpha {a} epochs {e}: precision {m['precision']:.3f} recall {m['recall']:.3f} "
                f"F0.5 {m['f05']:.3f} books {info['books_used']} updates {info['planned_updates']}",
                flush=True,
            )
    rehearsed = perf_counter()
    partial = out / "partial"
    if partial.exists():
        partial.rename(out / f"previous-attempt-{uuid4().hex}")
    partial.mkdir(parents=True)
    engine.dump(
        partial / "rehearsal.json",
        dict(floors=floors, baseline_validation=_brief(base_val), configs=table),
    )
    passing = [r for r in table if r["passes"]]
    if not passing and rounds > 1:
        # A subpar start can be refined, but still needs to pass before export.
        passing = [r for r in table if r["feasible"]]
    if not passing:
        raise ValueError(f"No mixture met the validation floors {floors}. See {partial}")
    best = max(passing, key=lambda r: (r["f05"], -r["epochs"], r["alpha"]))
    a, e = best["alpha"], best["epochs"]
    x, y, info, take = mixture((sx, sy), bulk, a, e, updates)
    if info["books_with_both"] < target:
        raise Shortfall(f"Only {info['books_with_both']} of {target} books supplied both classes")
    print(
        f"Excel: alpha {a}, {e} epochs, {len(y)} rows, {info['planned_updates']} updates, "
        f"about {info['estimated_seconds']} s",
        flush=True,
    )
    ready = perf_counter()
    net, log = engine.train(
        x, y, EXTENDED_NAMES, partial / "Miscell.xlsx", seed=SEED, epochs=e, rate=RATE
    )
    ref = nets[a, e]
    replay = {
        name: float(np.max(np.abs(np.asarray(p) - np.asarray(q))))
        for name, p, q in (
            ("hidden", net.w, ref.w),
            ("output", net.v, ref.v),
            ("loss", log["loss"], best["loss"]),
        )
    }
    if any(not np.isfinite(v) or v > 1e-6 for v in replay.values()):
        raise ArithmeticError(f"Excel model differs from the rehearsal replay: {replay}")
    feedback_summary = None
    if rounds > 1:
        from .feedback import refine

        net, history = refine(
            partial,
            net,
            log,
            train,
            val,
            (x, y),
            rounds=rounds,
            patience=patience,
            floors=floors,
            seed=SEED,
        )
        feedback_summary = {k: v for k, v in history.items() if k != "rounds"}
        feedback_summary["rounds_run"] = len(history["rounds"])
    trained = perf_counter()
    val_scores = benchmark.score(val, net)
    cut = validation_cut(val, val_scores, floors)
    validation = benchmark.report(val, val_scores, cut)
    if not _passes(validation, floors):
        raise ArithmeticError("Excel model failed validation floors that its replay passed")
    engine.dump(partial / "model.json", net.export(EXTENDED_NAMES, cut))
    net, cut = engine.Network.load(partial / "model.json", EXTENDED_NAMES)
    if not all(np.array_equal(p, q) for p, q in zip(benchmark.score(val, net), val_scores)):
        raise ArithmeticError("Saved model does not reproduce validation scores")
    frozen = dict(
        threshold=cut,
        model_sha256=hashlib.sha256((partial / "model.json").read_bytes()).hexdigest(),
        alpha=a,
        epochs=e,
        objective="validation F0.5",
        floors=floors,
        validation=_brief(validation),
        feedback=feedback_summary,
    )
    engine.dump(partial / "frozen.json", frozen)
    # Test workbooks are scored only now, against the threshold already on disk.
    test = benchmark.prepare(books, split["test"])
    test_scores = benchmark.score(test, net)
    old = test if prior_extended else benchmark.prepare(books, split["test"], extended=False)
    old_scores = benchmark.score(old, prior)
    demo = demo_books(SEED)
    cases = pipeline.cases(demo, pipeline.groups(demo, SEED)["test"], SEED)
    trials, _, _ = pipeline.score_trials(cases, net, extended=True)
    results = dict(
        test=benchmark.report(test, test_scores, cut),
        baseline=benchmark.report(old, old_scores, prior_cut),
        baseline_retuned=benchmark.report(old, old_scores, benchmark.threshold(old_val, prior_val)),
    )
    kinds = Counter()
    for b, n in zip(bulk, take):
        for c in (0, 1):
            kinds.update(b.kind[b.y == c][: n[c]].tolist())
    used = [
        dict(
            {k: b.record[k] for k in FIELDS},
            actual_layout=b.layout,
            controls=int(n[0]),
            faults=int(n[1]),
            available=b.available,
        )
        for b, n in zip(bulk, take)
        if n.any()
    ]
    data = dict(
        bulk_books_used=len(used),
        books_with_both=info["books_with_both"],
        reserved_challenge=reserve,
        source_counts=dict(
            Counter(
                "/".join(b["source"].split("/")[:2])
                if b["source"].startswith("sheetpedia/")
                else b["source"].split("/")[0]
                for b in used
            )
        ),
        target=target,
        distinct_layouts=len({b["actual_layout"] for b in used}),
        manifest_layout_mismatches=sum(b["layout"] != b["actual_layout"] for b in used),
        bulk_rows_by_kind=dict(kinds),
        strong=sampling,
    )
    engine.dump(
        partial / "provenance.json",
        dict(
            manifest=str(Path(cache) / "manifest.jsonl"),
            manifest_sha256=plan["manifest_sha256"],
            locked_split_sha256=split_sha,
            benchmark_source_commit=benchmark_data.REV,
            excluded_benchmark_layouts=len(exclude),
            code=plan["code"],
            selection={k: plan[k] for k in ("eligible", "examined", "skipped", "unusable")},
            strong_source=dict(split="locked train", books=split["train"], **sampling),
            **data,
            books=used,
        ),
    )
    engine.dump(
        partial / "training.json",
        dict(
            excel=log,
            replay_max_abs_difference=replay,
            mixture=info,
            chosen=best,
            feedback=feedback_summary,
        ),
    )
    report = dict(
        source_commit=benchmark_data.REV,
        seed=SEED,
        frozen=frozen,
        feedback=feedback_summary,
        training=dict({k: v for k, v in log.items() if k != "loss"}, mixture=info, replay=replay),
        data=data,
        baseline_sha256=hashlib.sha256(Path(baseline).read_bytes()).hexdigest(),
        validation=validation,
        baseline_validation=base_val,
        **results,
        versus_baseline={
            k: (
                None
                if results["test"][k] is None or results["baseline"][k] is None
                else results["test"][k] - results["baseline"][k]
            )
            for k in ("precision", "recall", "f1")
        },
        synthetic=evaluate(trials, cut),
        seconds=dict(
            stage_one=staged - start,
            benchmark_and_rehearsal=ready - staged,
            rehearsal=rehearsed - staged,
            excel_and_verification=trained - ready,
            total=perf_counter() - start,
        ),
    )
    engine.dump(
        partial / "test-failures.json", list(benchmark.discrepancies(test, test_scores, cut))
    )
    engine.dump(
        partial / "validation-failures.json", list(benchmark.discrepancies(val, val_scores, cut))
    )
    engine.dump(partial / "report.json", report)
    pipeline.audit(engine.ASSETS / "Campus.xlsx", partial / "model.json", partial)
    files = sorted(partial.iterdir())
    if any((out / f.name).exists() for f in files):
        raise FileExistsError(f"Results appeared in {out} during the run. Kept them in {partial}")
    for f in files:
        f.rename(out / f.name)
    partial.rmdir()
    return report


def status(cache, out, research, max_cells=MAX_CELLS):
    _, exclude, _ = locked_split(research)
    records, duplicates, _ = read_manifest(cache)
    plan = Path(out) / "plan.json"
    saved = json.loads(plan.read_text(encoding="utf-8")) if plan.exists() else {}
    queue, skipped = order(
        records, exclude, max_cells, reserve=saved.get("reserved_challenge", True)
    )
    folder = Path(out) / "rows"
    states = Counter((_state(folder, r["id"]) or "pending").split(":")[0] for r in queue)
    print(
        f"manifest {len(records)} workbooks, {duplicates} duplicates, {len(queue)} eligible, "
        f"skipped {dict(skipped)}"
    )
    print(
        f"rows {states.pop('ok', 0)} usable, {states.pop('pending', 0)} pending, "
        f"unusable {dict(states)}"
    )
    if saved:
        p = saved
        print(
            f"plan {p['usable']}/{p['target']} selected over {p['layouts']} layouts"
            + (" SHORTFALL" if p["shortfall"] else "")
        )
    if (Path(out) / "report.json").exists():
        r = json.loads((Path(out) / "report.json").read_text(encoding="utf-8"))
        for key in ("baseline", "test"):
            m = r[key]
            print(f"{key}  {m['tp']}/{m['labels']} labels, {m['fp']} unmatched flags")
    elif (Path(out) / "partial").exists():
        print("training incomplete: partial/ holds the last attempt")
    else:
        print("not trained")


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m miscell.scale", description="Excel training on many real workbooks"
    )
    p.add_argument("--cache", type=Path, required=True, help="folder with manifest.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--rounds", type=int, default=1, help="total Excel rounds including feedback")
    p.add_argument(
        "--patience", type=int, default=3, help="stop after this many validation non-improvements"
    )
    p.add_argument("--target", type=int, default=7000, help="distinct workbooks to train on")
    p.add_argument(
        "--exercises", type=int, default=0, help="additional independent synthetic training cases"
    )
    p.add_argument("--research", type=Path, default=Path("outputs/research"))
    p.add_argument("--baseline", type=Path, default=Path("outputs/real/model.json"))
    p.add_argument("--updates", type=int, default=UPDATES, help="Excel update budget, ~8 ms each")
    p.add_argument("--min-precision", type=float, default=0.8)
    p.add_argument("--min-recall", type=float, default=0.2)
    p.add_argument("--max-cells", type=int, default=MAX_CELLS)
    p.add_argument("--retry-failed", action="store_true", help="redo workbooks that raised")
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--prepare-only", action="store_true", help="cache rows, then stop")
    stage.add_argument("--status", action="store_true")
    args = p.parse_args(argv)
    if args.rounds < 1 or args.patience < 1:
        p.error("rounds and patience must be positive")
    if args.exercises < 0 or args.workers < 1 or args.target < 1 or args.updates < max(EPOCHS):
        p.error("workers, target and updates must be positive")
    try:
        if args.status:
            return status(args.cache, args.out, args.research, args.max_cells)
        if args.prepare_only:
            plan = prepare(
                args.cache,
                args.out,
                target=args.target,
                exclude=locked_split(args.research)[1],
                workers=args.workers,
                max_cells=args.max_cells,
                retry_failed=args.retry_failed,
                reserve=True,
            )
            print(f"Ready: {plan['usable']} workbooks over {plan['layouts']} layouts in {args.out}")
            return
        r = run(
            args.cache,
            args.out,
            research=args.research,
            baseline=args.baseline,
            target=args.target,
            workers=args.workers,
            updates=args.updates,
            min_precision=args.min_precision,
            min_recall=args.min_recall,
            max_cells=args.max_cells,
            retry_failed=args.retry_failed,
            reserve=True,
            exercises=args.exercises,
            rounds=args.rounds,
            patience=args.patience,
        )
        for key in ("baseline", "test"):
            m = r[key]
            print(
                f"{key}  {m['tp']}/{m['labels']} labels found, {m['fp']} unmatched flags, "
                f"precision {m['precision']}"
            )
        d = r["data"]
        print(f"Trained on {d['bulk_books_used']} workbooks over {d['distinct_layouts']} layouts.")
        print(f"Output in {args.out}. The default model is unchanged.")
    except Shortfall as e:
        p.exit(2, f"miscell.scale: {e}\n")
    except (
        OSError,
        ValueError,
        KeyError,
        ImportError,
        ArithmeticError,
        BrokenProcessPool,
        subprocess.SubprocessError,
    ) as e:
        p.exit(1, f"miscell.scale: {e}\n")


if __name__ == "__main__":
    main()
