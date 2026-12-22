"""Search sampling and regularization strategies for one warm-started Excel network.

    python -m miscell.improve --source outputs/scale/context-final --out outputs/scale/improve89

Each round mines the locked training split with the incumbent's scores, rehearses every
strategy in NumPy and scores only the locked validation split. A candidate must raise recall at
90% precision under every seed without losing formula or missing hits, layouts or the gain when
any one layout is dropped. Excel then retrains the accepted path from the same rows, seeds and
rates, and the run stops unless every round matches its rehearsal. Test workbooks stay unscored.
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from . import benchmark, continue_training, diagnostics, engine, pipeline, scale
from .augmented import PATTERNS, TABLE, modules, names
from .benchmark_data import read_labeled
from .corpus import demo_books

GOAL = 0.90  # validation precision floor for every operating point
TYPES = ("formula", "missing")
SEED = 8900
REGULARIZERS = ({}, dict(noise=0.05), dict(drop=0.1), dict(replay=1.0), dict(balance=True))
SCHEDULES = tuple((rate, epochs) for rate in (0.002, 0.005, 0.01, 0.02) for epochs in (2, 4))


@dataclass
class Pool:
    """Training-split rows with the incumbent's scores. Labels come only from annotations."""

    x: list
    y: list
    kind: list
    layout: list
    scores: list
    cut: float
    replay: tuple


def mining_cut(train, scores):
    """Define training failures from the training split alone."""
    point = diagnostics.at_precision(train, scores, GOAL)
    return point["threshold"] if point else benchmark.threshold(train, scores)


def pool(train, net, replay):
    scores = benchmark.score(train, net)
    return Pool(
        [b.x for b in train],
        [b.y for b in train],
        [np.array([b.item.errors.get(k, "") for k in b.keys], dtype=object) for b in train],
        [b.layout for b in train],
        scores,
        mining_cut(train, scores),
        replay,
    )


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _wrong(p, i, c):
    return np.flatnonzero((p.y[i] == c) & ((p.scores[i] >= p.cut) != c))


def hard(p, rng, cap=128):
    """Per-book quota. Half the slots go to the most confident mistakes."""
    picks = []
    for i in range(len(p.x)):
        for c in (0, 1):
            members = np.flatnonzero(p.y[i] == c)
            count = min(len(members), cap)
            wrong = rng.permutation(_wrong(p, i, c))
            order = np.argsort((1 if c else -1) * p.scores[i][wrong], kind="stable")
            first = wrong[order[: (count + 1) // 2]]
            rest = rng.permutation(np.setdiff1d(members, first))[: count - len(first)]
            picks.append((i, np.concatenate([first, rest])))
    return picks


def boundary(p, rng, cap=96):
    """Rows nearest the mining threshold on either side, where decisions change."""
    edge = _logit(p.cut)
    picks = []
    for i in range(len(p.x)):
        for c in (0, 1):
            idx = rng.permutation(np.flatnonzero(p.y[i] == c))
            gap = np.abs(_logit(p.scores[i][idx]) - edge)
            picks.append((i, idx[np.argsort(gap, kind="stable")[:cap]]))
    return picks


def topneg(p, rng, cap=64):
    """Push down the highest-scoring controls while keeping each book's strongest labels."""
    picks = []
    for i in range(len(p.x)):
        for c in (0, 1):
            idx = rng.permutation(np.flatnonzero(p.y[i] == c))
            picks.append((i, idx[np.argsort(-p.scores[i][idx], kind="stable")[:cap]]))
    return picks


def _interleave(lists, count):
    """Round-robin across books so no single layout fills a quota."""
    out = []
    depth = 0
    while len(out) < count and any(depth < len(a) for a in lists):
        out.extend((i, a[depth]) for i, a in enumerate(lists) if depth < len(a))
        depth += 1
    return out[:count]


def types(p, rng, quota=384, cap=48):
    """Equal quotas for formula and missing labels, misses first, spread across books."""
    picks = []
    for kind in ("formula", "missing"):
        lists = []
        for i in range(len(p.x)):
            idx = np.flatnonzero(p.kind[i] == kind)
            hit = p.scores[i][idx] >= p.cut
            lists.append(np.concatenate([rng.permutation(idx[~hit]), rng.permutation(idx[hit])]))
        picks.extend((i, np.array([j])) for i, j in _interleave(lists, quota))
    for i in range(len(p.x)):
        neg = np.flatnonzero(p.y[i] == 0)
        top = neg[np.argsort(-p.scores[i][neg], kind="stable")[: cap // 2]]
        picks.append((i, np.concatenate([top, rng.permutation(np.setdiff1d(neg, top))])[:cap]))
    return picks


def layouts(p, rng, quota=24, repeat=4):
    """The same quota per layout and class. Small layouts repeat up to a limit."""
    members = defaultdict(list)
    for i, name in enumerate(p.layout):
        members[name].append(i)
    picks = []
    for books in members.values():
        for c in (0, 1):
            wrong = [(i, j) for i in books for j in _wrong(p, i, c)]
            seen = set(wrong)
            right = [
                (i, j) for i in books for j in np.flatnonzero(p.y[i] == c) if (i, j) not in seen
            ]
            order = [wrong[k] for k in rng.permutation(len(wrong))]
            order += [right[k] for k in rng.permutation(len(right))]
            for k in range(min(quota, repeat * len(order))):
                picks.append((order[k % len(order)][0], np.array([order[k % len(order)][1]])))
    return picks


def focal(p, rng, count=2048, gamma=2.0):
    """Sample each class in proportion to its squared error, damping large workbooks."""
    picks = []
    for c in (0, 1):
        rows, weights = [], []
        for i in range(len(p.x)):
            idx = np.flatnonzero(p.y[i] == c)
            rows.extend((i, j) for j in idx)
            weights.append(np.abs(c - p.scores[i][idx]) ** gamma / np.sqrt(max(len(idx), 1)))
        w = np.concatenate(weights) + 1e-12
        for k in rng.choice(len(rows), min(count, len(rows)), replace=False, p=w / w.sum()):
            picks.append((rows[k][0], np.array([rows[k][1]])))
    return picks


SAMPLERS = dict(
    hard=hard, boundary=boundary, topneg=topneg, types=types, layouts=layouts, focal=focal
)


def _rows(p, picks):
    idx = defaultdict(list)
    for i, j in picks:
        idx[i].extend(np.asarray(j, int).tolist())
    keys = sorted(k for k, v in idx.items() if v)
    return tuple(np.concatenate([a[i][idx[i]] for i in keys]) for a in (p.x, p.y, p.kind))


def balance(x, y, kind, rng):
    """Repeat the rarer label type's positives until both types are equally common."""
    groups = [np.flatnonzero(kind == k) for k in TYPES]
    if not all(len(g) for g in groups):
        return x, y
    n = max(map(len, groups))
    extra = np.concatenate([np.resize(rng.permutation(g), n - len(g)) for g in groups])
    keep = np.concatenate([np.arange(len(y)), extra.astype(int)])
    return x[keep], y[keep]


def regularize(x, y, rng, *, noise=0.0, drop=0.0):
    """Append perturbed copies. Noise leaves columns that only hold -1, 0 or 1 unchanged."""
    xs, ys = [x], [y]
    if noise:
        binary = np.all(np.isin(x, (-1, 0, 1)), axis=0)
        xs.append(np.clip(x + rng.normal(scale=noise, size=x.shape) * ~binary, -1, 1))
        ys.append(y)
    if drop:
        xs.append(x * (rng.random(x.shape) >= drop))
        ys.append(y)
    return np.vstack(xs), np.concatenate(ys)


def assemble(p, spec, seed, *, perturb=regularize):
    """One candidate's rows. The same pool, spec and seed always give the same arrays."""
    rng = np.random.default_rng(seed)
    x, y, kind = _rows(p, SAMPLERS[spec["sampler"]](p, rng))
    annotated, positives = len(y), int(y.sum())
    if spec.get("balance"):
        x, y = balance(x, y, kind, rng)
    x, y = perturb(x, y, rng, noise=spec.get("noise", 0.0), drop=spec.get("drop", 0.0))
    xs, ys = [x], [y]
    rx, ry = p.replay
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(ry == c))[
            : int(spec.get("replay", 0.5) * (y == c).sum())
        ]
        xs.append(rx[idx])
        ys.append(ry[idx])
    x, y = np.vstack(xs), np.concatenate(ys)
    stats = dict(annotated=annotated, annotated_positives=positives, examples=len(y))
    return x, y, dict(stats, positives=int(y.sum()), replay=len(y) - len(xs[0]))


def rehearse(net, x, y, *, seed, epochs, rate, batch=32):
    """Repeat engine.train's batches, order and updates exactly in NumPy."""
    rng = np.random.default_rng(seed)
    batches = engine.make_batches(x, y, batch, rng)
    ref = type(net)(net.w.copy(), net.v.copy())
    order = [rng.permutation(len(batches)).tolist() for _ in range(epochs)]
    losses = [float(np.mean([ref.step(*batches[i], rate) for i in epoch])) for epoch in order]
    return ref, dict(updates=len(batches) * epochs, loss=losses)


def operating(batch, scores, goal=GOAL):
    """Highest validation recall with precision at least the goal, by label type and layout."""
    point = diagnostics.at_precision(batch, scores, goal)
    if point is None:
        return None
    m = benchmark.report(batch, scores, point["threshold"])
    layout = defaultdict(lambda: [0, 0])
    for b in batch:
        c = m["by_book"][b.item.name]
        layout[b.layout][0] += c["tp"]
        layout[b.layout][1] += c["labels"]
    labeled = {k: v for k, v in sorted(layout.items()) if v[1]}
    return dict(
        threshold=point["threshold"],
        **{k: m[k] for k in ("tp", "fp", "labels", "precision", "recall")},
        **{f"{k}_hits": m[f"{k}_hits"] for k in ("formula", "missing", "serious")},
        formula_recall=benchmark.ratio(m["formula_hits"], m["formula_labels"]),
        missing_recall=benchmark.ratio(m["missing_hits"], m["missing_labels"]),
        layouts_hit=sum(tp > 0 for tp, _ in labeled.values()),
        layout_recall=float(np.mean([tp / n for tp, n in labeled.values()])),
        by_layout=labeled,
    )


def objections(c, inc, floors, min_gain):
    """Reasons a validation result cannot replace the incumbent. Empty means admissible."""
    if c is None:
        return ["precision"]
    out = [k for k, floor in floors.items() if c[f"{k}_hits"] < floor]
    if c["layouts_hit"] < inc["layouts_hit"] or c["layout_recall"] < inc["layout_recall"]:
        out.append("layouts")
    gains = [c["by_layout"][k][0] - inc["by_layout"][k][0] for k in inc["by_layout"]]
    if c["tp"] - inc["tp"] - max(gains) < min_gain:
        out.append("gain")
    return out


def held_out(batch, scores, goal=GOAL):
    """Choose each layout's threshold on the other layouts, then pool the held-out counts."""
    total = Counter()
    for layout in sorted({b.layout for b in batch}):
        rest = [(b, s) for b, s in zip(batch, scores, strict=True) if b.layout != layout]
        point = diagnostics.at_precision([b for b, _ in rest], [s for _, s in rest], goal)
        cut = point["threshold"] if point else np.inf
        for b, s in zip(batch, scores, strict=True):
            if b.layout == layout:
                total.update(benchmark._counts(b, s, cut))
    return dict(
        tp=total["tp"],
        fp=total["fp"],
        precision=benchmark.ratio(total["tp"], total["tp"] + total["fp"]),
        recall=benchmark.ratio(total["tp"], total["labels"]),
    )


def grid():
    return [
        dict(sampler=s, **reg, rate=rate, epochs=epochs)
        for s in SAMPLERS
        for reg in REGULARIZERS
        for rate, epochs in SCHEDULES
    ]


def _brief(o):
    return {k: v for k, v in o.items() if k != "by_layout"} if o else None


def search(
    start, train, val, replay, *, rounds=8, seeds=3, min_gain=2, slack=2, specs=None, seed=SEED
):
    """NumPy only. Returns the accepted path and every validation decision.

    Each label type may fall at most `slack` hits below its best count on the accepted path,
    so small seed-level fluctuations pass but losses cannot accumulate across rounds.
    """
    if {b.layout for b in train} & {b.layout for b in val}:
        raise ValueError("Training and validation share a layout")
    specs = grid() if specs is None else specs
    net = start
    inc = operating(val, benchmark.score(val, net))
    if inc is None:
        raise ValueError("The starting network never reaches the precision goal on validation")
    best = {k: inc[f"{k}_hits"] for k in TYPES}
    path, history = [], []
    for r in range(1, rounds + 1):
        floors = {k: v - slack for k, v in best.items()}
        p = pool(train, net, replay)
        base = seed + 10 * r
        data = {}
        trials = []
        for spec in specs:
            rows = {k: v for k, v in spec.items() if k not in ("rate", "epochs")}
            runs = []
            for k in range(seeds):
                key = (json.dumps(rows, sort_keys=True), k)
                if key not in data:
                    data[key] = assemble(p, rows, base + k)
                x, y, stats = data[key]
                fit, log = rehearse(
                    net, x, y, seed=base + k, epochs=spec["epochs"], rate=spec["rate"]
                )
                runs.append((fit, operating(val, benchmark.score(val, fit)), log))
            found = sorted({o for _, c, _ in runs for o in objections(c, inc, floors, min_gain)})
            rank = (
                (
                    min(c["tp"] for _, c, _ in runs),
                    min(c["layout_recall"] for _, c, _ in runs),
                    -max(c["fp"] for _, c, _ in runs),
                )
                if all(c for _, c, _ in runs)
                else (-1, -1, 0)
            )
            trials.append((spec, runs, found, rank))
        admissible = [t for t in trials if not t[2]]
        record = dict(
            round=r,
            seed=base,
            mining_threshold=p.cut,
            incumbent=_brief(inc),
            type_floors=floors,
            candidates=[
                dict(spec=s, objections=f, validation=[_brief(c) for _, c, _ in runs])
                for s, runs, f, _ in trials
            ],
            admissible=len(admissible),
            objections=dict(Counter(o for *_, f, _ in trials for o in f)),
        )
        if not admissible:
            record["decision"] = "stop: no strategy improved validation under every guard"
            history.append(record)
            print(f"Round {r}: no admissible strategy among {len(trials)}", flush=True)
            break
        spec, runs, _, rank = max(admissible, key=lambda t: t[3])
        fit, chosen, log = runs[0]
        rows = {k: v for k, v in spec.items() if k not in ("rate", "epochs")}
        x, y, stats = data[(json.dumps(rows, sort_keys=True), 0)]
        record.update(decision="accept", chosen=spec, rank=list(rank), rows=stats, rehearsal=log)
        history.append(record)
        path.append(dict(round=r, spec=spec, seed=base, x=x, y=y, net=fit, validation=chosen))
        print(
            f"Round {r}: {spec} -> recall {chosen['recall']:.3f} "
            f"(formula {chosen['formula_hits']}, missing {chosen['missing_hits']}, "
            f"{len(admissible)}/{len(trials)} admissible)",
            flush=True,
        )
        net, inc = fit, chosen
        best = {k: max(v, inc[f"{k}_hits"]) for k, v in best.items()}
    return path, history


def decisions(batch, scores, cut):
    return np.concatenate([s >= cut for s in scores])


def reproduce(start, path, schema, val, folder):
    """Retrain the accepted path in Excel from each previous Excel checkpoint."""
    folder.mkdir()
    net = start
    parity = []
    for step in path:
        name = folder / f"round-{step['round']:02}"
        np.savez_compressed(name.with_suffix(".npz"), x=step["x"], y=step["y"])
        spec = step["spec"]
        print(f"Excel round {step['round']}: {len(step['y'])} rows, {spec}", flush=True)
        net, log = engine.train(
            step["x"],
            step["y"],
            schema,
            name.with_suffix(".xlsx"),
            seed=step["seed"],
            epochs=spec["epochs"],
            rate=spec["rate"],
            start_from=net,
        )
        scores = benchmark.score(val, net)
        excel = operating(val, scores)
        rehearsed = step["validation"]
        same = excel is not None and all(
            excel[k] == v for k, v in rehearsed.items() if k != "threshold"
        )
        same = same and np.array_equal(
            decisions(val, scores, excel["threshold"]),
            decisions(val, benchmark.score(val, step["net"]), rehearsed["threshold"]),
        )
        gap = max(
            float(np.max(np.abs(net.w - step["net"].w))),
            float(np.max(np.abs(net.v - step["net"].v))),
        )
        parity.append(
            dict(
                round=step["round"],
                excel=log,
                max_abs_difference_from_rehearsal=gap,
                same_validation_decisions=bool(same),
                validation=excel,
            )
        )
        if not same or gap > 1e-6:
            raise ArithmeticError(f"Excel round {step['round']} differs from its rehearsal")
        engine.dump(name.with_suffix(".json"), net.export(schema, excel["threshold"]))
    return net, parity


def start_network(source, schema):
    """Load the frozen parent and zero any new columns so its scores are unchanged."""
    model = source / "model.json"
    frozen = json.loads((source / "frozen.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if frozen["model_sha256"] != digest:
        raise ValueError("Starting checkpoint differs from its frozen model")
    old, cut, mode = pipeline.load_auditor(model)
    previous = names(mode)
    if tuple(schema[: len(previous)]) != tuple(previous):
        raise ValueError("Cannot warm-start changed input columns")
    return old, continue_training.widen(old, len(schema)), cut, frozen, digest


def check_start(old, start, cut, frozen, val):
    """The parent must reproduce its frozen validation result before any search."""
    scores = benchmark.score(val, start)
    width = old.w.shape[1] - 1
    # Verify the original shape separately. Zero padding can change the last bit of
    # a dot product, and a validation cell can be exactly on the saved threshold.
    parent = [old.forward(np.ascontiguousarray(b.x[:, :width]))[2] for b in val]
    actual = scale._brief(benchmark.report(val, parent, cut))
    if any(frozen["validation"].get(k) != v for k, v in actual.items()):
        raise ValueError("The starting checkpoint no longer reproduces on validation")
    for a, b in zip(scores, parent, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    return scores


def feature_code(extended):
    from . import augmented, contrast

    if extended == contrast.MODE:
        from .neighborhoods import pack

        return scale._code(
            augmented.extract, contrast.extract, pack, *(m.signals for m in modules(PATTERNS))
        )

    return scale._code(augmented.extract, *(m.signals for m in modules(extended)))


def replay_pool(extended):
    sx, sy, details = scale.synthetic_training(384, seed=continue_training.SEED, extended=extended)
    demo = demo_books(scale.SEED)
    cases = pipeline.cases(demo, pipeline.groups(demo, scale.SEED)["train"], scale.SEED)
    dx, dy, _ = pipeline.training_rows(cases, extended=extended)
    return (np.vstack([sx, dx]), np.concatenate([sy, dy])), details


def optimize(out, start, schema, train, val, replay, meta, *, specs=None, **options):
    """Search in NumPy, retrain the accepted path in Excel and freeze the validation threshold."""
    begin = perf_counter()
    scores = benchmark.score(val, start)
    meta = dict(
        meta,
        features=list(schema),
        goal_precision=GOAL,
        **options,
        strategies=specs or grid(),
        selection=(
            "highest minimum over seeds of validation hits at >=90% precision; every seed keeps "
            "formula and missing hits within slack of their best on the path, keeps layouts hit "
            "and mean layout recall, and gains min_gain hits without its best layout"
        ),
    )
    path, history = search(start, train, val, replay, specs=specs, **options)
    engine.dump(out / "search.json", dict(meta, start=operating(val, scores), rounds=history))
    if not path:
        print("No validation improvement. Nothing was trained in Excel.", flush=True)
        return dict(improved=False)
    net, parity = reproduce(start, path, schema, val, out / "rounds")
    engine.dump(out / "parity.json", parity)
    final = parity[-1]["validation"]
    shutil.copyfile(out / "rounds" / f"round-{path[-1]['round']:02}.xlsx", out / "Miscell.xlsx")
    engine.dump(out / "model.json", net.export(schema, final["threshold"]))
    net, threshold = engine.Network.load(out / "model.json", schema)
    validation = benchmark.report(val, benchmark.score(val, net), threshold)
    if (validation["tp"], validation["fp"]) != (final["tp"], final["fp"]):
        raise ValueError("Saved model differs from the Excel checkpoint")
    engine.dump(out / "continuation.json", meta)
    frozen = dict(
        model_sha256=hashlib.sha256((out / "model.json").read_bytes()).hexdigest(),
        parent_sha256=meta.get("parent_sha256"),
        chosen_round=path[-1]["round"],
        rounds=[dict(round=s["round"], spec=s["spec"], seed=s["seed"]) for s in path],
        threshold=threshold,
        goal=dict(precision=GOAL, recall=0.90),
        selection="validation recall at >=90% precision with label type and layout guards",
        validation=scale._brief(validation),
        start=operating(val, scores),
        final=final,
        held_out_threshold=dict(
            start=held_out(val, scores), final=held_out(val, benchmark.score(val, net))
        ),
        seconds=perf_counter() - begin,
    )
    if "feature_code" in meta and feature_code(meta["extended"]) != meta["feature_code"]:
        raise ValueError("The feature code changed during training. Checkpoint not frozen.")
    engine.dump(out / "frozen.json", frozen)
    print(
        f"Validation recall {final['recall']:.3f} at precision {final['precision']:.3f}, "
        f"from {frozen['start']['recall']:.3f}. Test workbooks were not scored.",
        flush=True,
    )
    return dict(improved=True, frozen=frozen, parity=parity)


def run(source, out, research, *, extended=None, rounds=8, seeds=3, min_gain=2, slack=2):
    """Check the frozen parent and the locked development groups, then optimize."""
    extended = extended or pipeline.load_auditor(source / "model.json")[2]
    schema = names(extended)
    code = feature_code(extended)
    old, start, cut, frozen, parent = start_network(source, schema)
    books = read_labeled(research)
    split, _, split_sha = scale.locked_split(research)
    if pipeline.groups({k: b.book for k, b in books.items()}, scale.SEED) != split:
        raise ValueError("Benchmark split differs from original")
    out.mkdir(parents=True, exist_ok=False)
    print(
        f"Preparing {len(schema)} inputs for the locked training and validation groups", flush=True
    )
    train = benchmark.prepare(books, split["train"], extended=extended)
    val = benchmark.prepare(books, split["validation"], extended=extended)
    check_start(old, start, cut, frozen, val)
    gaps = {k: diagnostics.collisions(b) for k, b in (("train", train), ("validation", val))}
    engine.dump(out / "diagnostics.json", gaps)
    replay, synthetic = replay_pool(extended)
    if (source / "provenance.json").exists():
        shutil.copyfile(source / "provenance.json", out / "provenance.json")
    meta = dict(
        parent=str(source),
        parent_sha256=parent,
        extended=extended,
        locked_split_sha256=split_sha,
        training_groups=split["train"],
        validation_groups=split["validation"],
        feature_code=code,
        synthetic=synthetic,
        replay_rows=len(replay[1]),
    )
    print(f"Searching {len(grid())} strategies x {seeds} seeds per round in NumPy", flush=True)
    options = dict(rounds=rounds, seeds=seeds, min_gain=min_gain, slack=slack)
    result = optimize(out, start, schema, train, val, replay, meta, **options)
    if feature_code(extended) != code:
        raise ValueError(
            "The feature code changed during training. Rerun with a new output folder."
        )
    return result


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--source", type=Path, default=Path("outputs/scale/context-final"))
    p.add_argument("--out", type=Path, default=Path("outputs/scale/improve89"))
    p.add_argument("--research", type=Path, default=Path("outputs/research"))
    p.add_argument("--extended", choices=(TABLE, PATTERNS), help="defaults to the source schema")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--min-gain", type=int, default=2)
    p.add_argument("--slack", type=int, default=2, help="hits a label type may lose")
    a = p.parse_args(argv)
    if min(a.rounds, a.seeds, a.min_gain) < 1 or a.slack < 0:
        p.error("rounds, seeds and min-gain must be positive and slack nonnegative")
    options = dict(rounds=a.rounds, seeds=a.seeds, min_gain=a.min_gain, slack=a.slack)
    run(a.source, a.out, a.research, extended=a.extended, **options)


if __name__ == "__main__":
    main()
