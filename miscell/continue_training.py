"""Extend one trained Excel checkpoint with whole-table context and labeled feedback."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from . import benchmark, diagnostics, engine, feedback, pipeline, scale
from .augmented import TABLE, names
from .benchmark_data import read_labeled
from .corpus import demo_books
from .evaluation import evaluate
from .features import EXTENDED_NAMES

SEED = 891


def widen(network, width):
    """Zero new columns so the initial function is unchanged."""
    extra = width + 1 - network.w.shape[1]
    if extra < 0:
        raise ValueError("Cannot remove input columns")
    return engine.Network(np.pad(network.w, ((0, 0), (0, extra))), network.v.copy())


def _rehearse(net, x, y, epochs, rate):
    rng = np.random.default_rng(SEED)
    batches = engine.make_batches(x, y, 32, rng)
    ref = engine.Network(net.w.copy(), net.v.copy())
    for _ in range(epochs):
        for i in rng.permutation(len(batches)):
            ref.step(*batches[i], rate)
    return ref


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_code():
    from . import augmented, structure, tables

    return scale._code(augmented.extract, structure.signals, tables.signals)


def reference_score(reference, parent_hash, val):
    """Measure the incumbent from frozen weights using validation only."""
    frozen = json.loads((reference / "frozen.json").read_text(encoding="utf-8"))
    model = reference / "model.json"
    if frozen["parent_sha256"] != parent_hash or frozen["model_sha256"] != _digest(model):
        raise ValueError("Reference is not a frozen continuation of the same network")
    net, cut = engine.Network.load(model, names(TABLE))
    result = scale._brief(benchmark.report(val, benchmark.score(val, net), cut))
    if result != frozen["validation"]:
        raise ValueError("Reference no longer reproduces on validation")
    return result


def run(source, out, research, rounds, *, replay_books=0, workers=6, reference=None):
    model_path = source / "model.json"
    parent = json.loads((source / "frozen.json").read_text(encoding="utf-8"))
    if parent["model_sha256"] != _digest(model_path):
        raise ValueError("Starting checkpoint differs from frozen model")
    old, old_cut = engine.Network.load(model_path, EXTENDED_NAMES)
    schema = names(TABLE)
    code = feature_code()
    if schema[: len(EXTENDED_NAMES)] != EXTENDED_NAMES:
        raise ValueError("Cannot warm-start changed input columns")
    net = widen(old, len(schema))
    books = read_labeled(research)
    split, excluded, _ = scale.locked_split(research)
    if pipeline.groups({k: b.book for k, b in books.items()}, scale.SEED) != split:
        raise ValueError("Benchmark split differs from original")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Preparing {len(schema)} inputs across the locked development groups", flush=True)
    train = benchmark.prepare(books, split["train"], extended=TABLE)
    val = benchmark.prepare(books, split["validation"], extended=TABLE)
    prior = reference_score(reference, parent["model_sha256"], val) if reference else None
    gaps = {
        k: diagnostics.collisions(batch) for k, batch in (("train", train), ("validation", val))
    }
    engine.dump(out / "diagnostics.json", gaps)
    # Rebuild validation predictions from exactly the original feature columns.
    for b in val:
        np.testing.assert_allclose(
            net.forward(b.x)[2], old.forward(b.x[:, : len(EXTENDED_NAMES)])[2], atol=1e-12
        )
    sx, sy, details = scale.synthetic_training(384, seed=SEED, extended=TABLE)
    demo = demo_books(scale.SEED)
    demo_split = pipeline.groups(demo, scale.SEED)
    dx, dy, _ = pipeline.training_rows(
        pipeline.cases(demo, demo_split["train"], scale.SEED), extended=TABLE
    )
    replay = (np.vstack([sx, dx]), np.concatenate([sy, dy]))
    limit = 1536
    if replay_books:
        from .replay import build

        print(f"Revisiting {replay_books} training workbooks with full context", flush=True)
        rx, ry, sources = build(source, excluded, replay_books, workers)
        engine.dump(out / "replay.json", sources)
        replay = np.vstack([replay[0], rx]), np.concatenate([replay[1], ry])
        limit = len(replay[1])
    x, y, mining = feedback.mine(train, replay, net, old_cut, SEED, cap=128, replay_per_class=limit)
    floors = dict(precision=0.9, recall=0.0)
    trials = []
    for rate, epochs in ((0.015, 4), (0.04, 6), (0.08, 8)):
        ref = _rehearse(net, x, y, epochs, rate)
        scores = benchmark.score(val, ref)
        cut = scale.validation_cut(val, scores, floors)
        m = scale._brief(benchmark.report(val, scores, cut))
        trials.append(dict(m, rate=rate, epochs=epochs))
    best = max(trials, key=lambda t: (t["precision"] >= 0.9, t["f05"]))
    engine.dump(out / "rehearsal.json", trials)
    print(
        f"Excel continuation on {len(y)} examples, starting with {best['epochs']} passes",
        flush=True,
    )
    first, log = engine.train(
        x,
        y,
        schema,
        out / "Miscell.xlsx",
        seed=SEED,
        rate=best["rate"],
        epochs=best["epochs"],
        start_from=net,
    )
    winner, history = feedback.refine(
        out,
        first,
        log,
        train,
        val,
        replay,
        rounds=rounds,
        patience=4,
        seed=SEED,
        floors=floors,
        feature_names=schema,
    )
    if feature_code() != code:
        raise ValueError("The feature code changed during training. Rerun with a new output folder.")
    scores = benchmark.score(val, winner)
    cut = scale.validation_cut(val, scores, floors)
    validation = benchmark.report(val, scores, cut)
    engine.dump(out / "model.json", winner.export(schema, cut))
    frozen = dict(
        model_sha256=_digest(out / "model.json"),
        parent_sha256=parent["model_sha256"],
        chosen_round=history["chosen_round"],
        threshold=cut,
        goal=dict(precision=0.90, recall=0.90),
        selection="validation F0.5 at >=90% precision",
        validation=scale._brief(validation),
    )
    engine.dump(out / "frozen.json", frozen)
    shutil.copyfile(source / "provenance.json", out / "provenance.json")
    engine.dump(
        out / "continuation.json",
        dict(
            parent=str(source),
            pretraining_provenance_sha256=_digest(out / "provenance.json"),
            training_groups=split["train"],
            initial_mining=mining,
            replay_books=replay_books,
            feature_code=code,
            synthetic=details,
            features=schema,
            seed=SEED,
        ),
    )
    winner, cut = engine.Network.load(out / "model.json", schema)
    if prior:
        candidate = frozen["validation"]
        passed = candidate["f05"] > prior["f05"] and candidate["recall"] >= prior["recall"]
        decision = dict(reference=prior, candidate=candidate, passed=passed)
        engine.dump(out / "decision.json", decision)
        if not passed:
            print("No validation improvement. Leaving test workbooks unscored.")
            return decision
    test = benchmark.prepare(books, split["test"], extended=TABLE)
    test_scores = benchmark.score(test, winner)
    report = benchmark.report(test, test_scores, cut)
    gaps["test"] = diagnostics.collisions(test)
    engine.dump(out / "diagnostics.json", gaps)
    engine.dump(out / "test-failures.json", list(benchmark.discrepancies(test, test_scores, cut)))
    cases = pipeline.cases(demo, demo_split["test"], scale.SEED)
    synthetic, _, _ = pipeline.score_trials(cases, winner, extended=TABLE)
    pipeline.audit(engine.ASSETS / "Campus.xlsx", out / "model.json", out)
    result = dict(
        frozen=frozen,
        validation=validation,
        test=report,
        quality=diagnostics.quality(report),
        validation_at_90=diagnostics.at_precision(val, scores),
        synthetic=evaluate(synthetic, cut),
        total_updates=history["total_updates"],
    )
    engine.dump(out / "report.json", result)
    print(result["quality"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("outputs/scale/trained"))
    p.add_argument("--out", type=Path, default=Path("outputs/scale/context"))
    p.add_argument("--research", type=Path, default=Path("outputs/research"))
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--replay-books", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--reference", type=Path, help="require validation improvement before testing")
    a = p.parse_args()
    if a.rounds < 1 or a.workers < 1 or a.replay_books < 0:
        p.error("rounds and workers must be positive and replay-books nonnegative")
    run(
        a.source,
        a.out,
        a.research,
        a.rounds,
        replay_books=a.replay_books,
        workers=a.workers,
        reference=a.reference,
    )


if __name__ == "__main__":
    main()
