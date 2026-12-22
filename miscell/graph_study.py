"""Controlled experiment on learned contrasts with shared encoder weights.

The same five group splits, selected rows, replay examples, seeds and batch order
are used by the cell-only control and the peer/reference ablations.
"""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import (
    benchmark,
    continue_training,
    contrast,
    engine,
    generalize,
    improve,
    pipeline,
    pretrain,
    scale,
    stability,
)
from .benchmark_data import read_labeled

VARIANTS = ("cell", "peers", "references", "both")
P = len(contrast.BASE)
RECIPE = stability.Recipe("unique", "unique", balance=True)


def views(x, variant):
    if variant not in VARIANTS or x.ndim != 2 or x.shape[1] != P * 3:
        raise ValueError("Unexpected graph input")
    if variant == "cell":
        return np.ascontiguousarray(x[:, :P])
    if variant == "both":
        return x
    out = x.copy()
    start = P if variant == "references" else 2 * P
    out[:, start : start + P] = x[:, :P]
    return out


def subset(batch, variant):
    return [replace(b, x=views(b.x, variant)) for b in batch]


def starting(initial, graph):
    base = continue_training.widen(initial, P)
    return contrast.Contrast.from_parent(base) if graph else base


def paired_examples(train, net, replay, recipe, seed):
    # Sampling by each arm's full width would silently change the duplicate cap.
    if not isinstance(net, contrast.Contrast):
        return stability.examples(train, net, replay, recipe, seed)
    own = engine.Network(net.w.copy(), net.v[: len(net.w) + 1].copy())
    narrow = subset(train, "cell")
    # Score ties must break identically. The wider matrix product can otherwise
    # introduce rounding differences, even with zero initial contrast weights.
    x, y = stability.examples(
        train,
        net,
        replay,
        recipe,
        seed,
        sample_width=P,
        sampling_scores=benchmark.score(narrow, own),
    )
    ref, labels = stability.examples(
        narrow, own, (views(replay[0], "cell"), replay[1]), recipe, seed
    )
    if not np.array_equal(y, labels) or not np.array_equal(x[:, :P], ref):
        raise ValueError("The paired fits selected different cells")
    return x, y


def fit(train, initial, replay, recipe, seed):
    net = starting(initial, train[0].x.shape[1] > P)
    x, y = paired_examples(train, net, replay, recipe, seed)
    return improve.rehearse(net, x, y, seed=seed, epochs=recipe.epochs, rate=recipe.rate)[0]


def _init(train, initial, replay):
    global _inputs
    _inputs = train, initial, replay


def _trial(job):
    train, initial, replay = _inputs
    variant, seed = job
    return stability.cross_validate(
        subset(train, variant),
        (views(replay[0], variant), replay[1]),
        initial,
        RECIPE,
        seed,
        fit=fit,
    )


def compare(train, initial, replay, out, workers):
    jobs = [(arm, seed) for arm in VARIANTS for seed in generalize.SEEDS]
    summary = {}
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init, initargs=(train, initial, replay)
    ) as executor:
        results = executor.map(_trial, jobs)
        for arm in VARIANTS:
            trials = [next(results) for _ in generalize.SEEDS]
            summary[arm] = dict(rank=stability.rank(trials), trials=trials)
            print(
                arm,
                summary[arm]["rank"],
                [round(t["metrics"]["f1"], 3) for t in trials],
                flush=True,
            )
    engine.dump(out / "folds.json", summary)
    # Evaluate the strongest graph variant even when the original wins. Promotion
    # is a separate question, and requires beating the control.
    choice = max(VARIANTS[1:], key=lambda k: summary[k]["rank"])
    engine.dump(
        out / "choice.json",
        dict(
            variant=choice,
            beat_control=summary[choice]["rank"] > summary["cell"]["rank"],
            scores={k: r["rank"] for k, r in summary.items()},
        ),
    )
    return choice


def train(source, control, out, research, workers):
    groups, exclude, sha = scale.locked_split(research)
    initial, meta = generalize.start(source, sha, exclude)
    code = improve.feature_code(contrast.MODE)
    books = read_labeled(research)
    if pipeline.groups({n: item.book for n, item in books.items()}, scale.SEED) != groups:
        raise ValueError("Benchmark groups changed")
    out.mkdir(parents=True, exist_ok=False)
    print("Building graph inputs from the training layouts", flush=True)
    data = benchmark.prepare(books, groups["train"], extended=contrast.MODE)
    replay, _ = improve.replay_pool(contrast.MODE)
    choice = compare(data, initial, replay, out, workers)
    # Confirm that the control is the previously frozen Excel model, not an
    # approximation of it. No new threshold choices are made on the test groups.
    expected = generalize._read(control / "folds.json")
    previous = next(
        r for r in expected if r["mode"] == "patterns" and r["recipe"]["name"] == RECIPE.name
    )
    if generalize._read(out / "folds.json")["cell"]["trials"] != previous["trials"]:
        raise ValueError("The cell-only control changed in the paired experiment")
    net = starting(initial, True)
    seed = generalize.SEEDS[0]
    x, y = paired_examples(
        subset(data, choice), net, (views(replay[0], choice), replay[1]), RECIPE, seed
    )
    settings = dict(epochs=RECIPE.epochs, rate=RECIPE.rate, seed=seed)
    ref, _ = improve.rehearse(
        starting(initial, False), np.ascontiguousarray(x[:, :P]), y, **settings
    )
    old, old_cut, _ = pipeline.load_auditor(control / "base/model.json")
    generalize.verify(control / "base", old)
    for u, v in ((ref.w, old.w), (ref.v, old.v)):
        np.testing.assert_allclose(u, v, rtol=0, atol=1e-9)
    print("Paired baseline reproduced. Training graph in Excel.", flush=True)
    net, log = engine.train(
        x, y, contrast.FEATURES, out / "Miscell.xlsx", start_from=net, **settings
    )
    engine.dump(out / "training.json", log)
    generalize.verify(out, net)
    val = benchmark.prepare(books, groups["validation"], extended=contrast.MODE)
    scores = benchmark.score(val, net)
    point = improve.operating(val, scores)
    if point is None:
        raise ValueError("No validation threshold at the precision floor")
    cut = point["threshold"]
    baseline = generalize.robust_point(subset(val, "cell"), old, old_cut)
    actual = generalize.robust_point(val, net, cut)
    if improve.feature_code(contrast.MODE) != code:
        raise ValueError("Feature code changed during training")
    shutil.copyfile(source / "provenance.json", out / "provenance.json")
    engine.dump(out / "model.json", net.export(contrast.FEATURES, cut))
    model, cut, _ = pipeline.load_auditor(out / "model.json")
    if generalize.robust_point(val, model, cut) != actual:
        raise ValueError("Graph scores changed after export")
    engine.dump(
        out / "frozen.json",
        dict(
            model_sha256=pretrain.digest(out / "model.json"),
            parent_sha256=meta["model_sha256"],
            parent=str(source),
            provenance_sha256=meta["provenance_sha256"],
            control_sha256=pretrain.digest(control / "base/model.json"),
            split_sha256=sha,
            feature_code=code,
            threshold=cut,
            calibrated=True,
            extended=contrast.MODE,
            variant=choice,
            validation=actual,
            control_validation=baseline,
            objections=generalize.objections(baseline, actual),
        ),
    )
    print("Frozen graph validation", actual, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("outputs/robust/clean-start"))
    p.add_argument("--control", type=Path, default=Path("outputs/robust/final"))
    p.add_argument("--research", type=Path, default=Path("outputs/research"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    train(args.source, args.control, args.out, args.research, args.workers)
