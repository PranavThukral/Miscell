"""Choose a training recipe on disjoint layouts, calibrate and freeze before any tests."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import (
    augmented,
    benchmark,
    continue_training,
    engine,
    improve,
    pipeline,
    pretrain,
    scale,
    stability,
)
from .benchmark_data import read_labeled

SEEDS = (17, 41, 721)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def start(source, split_sha, excluded):
    meta = _read(source / "frozen.json")
    info = _read(source / "provenance.json")
    log = _read(source / "training.json")
    rows = info["books"]
    layouts = {r["actual_layout"] for r in rows}
    held = set(info["external_exclusions"]["layouts"])
    if (
        meta["model_sha256"] != pretrain.digest(source / "model.json")
        or meta["provenance_sha256"] != pretrain.digest(source / "provenance.json")
        or info["locked_split_sha256"] != split_sha
        or info["annotated_rows"] != 0
        or len(rows) != len(layouts)
        or len(rows) != info["bulk_books_used"]
        or len(layouts) < 7000
        or len(set(r["id"] for r in rows)) != len(rows)
        or any(r["source"].startswith("enron/") or r["actual_layout"] != r["layout"] for r in rows)
        or layouts.intersection(set(excluded) | held)
        or any(map(scale.reserved, layouts))
        or log["examples"] != info["controls"] + info["faults"]
        or log["positives"] != info["faults"]
        or meta.get("calibrated", True)
    ):
        raise ValueError("Expected a frozen injected-only parent with external layouts excluded")
    net, _, mode = pipeline.load_auditor(source / "model.json")
    if mode is not True:
        raise ValueError("Expected the original 63 inputs")
    verify(source, net)
    return net, meta


def verify(folder, net):
    saved, _, _ = engine._read_excel(folder / "Cellf.xlsx", net.w.shape[1] - 1, len(net.w), 32, 1)
    np.testing.assert_array_equal(saved.w, net.w)
    np.testing.assert_array_equal(saved.v, net.v)


def _init_folds(train, replay, initial):
    global _fold_inputs
    _fold_inputs = train, replay, initial


def _trial(job):
    mode, width, recipe, seed = job
    train, replay, initial = _fold_inputs
    data = [replace(b, x=np.ascontiguousarray(b.x[:, :width])) for b in train]
    examples = np.ascontiguousarray(replay[0][:, :width]), replay[1]
    return stability.cross_validate(data, examples, initial, recipe, seed)


def choose(train, replay, initial, options, folder, workers=4):
    """Compare the base schema and any extensions with the same initial weights and folds."""
    results = []
    jobs = [
        (mode, len(augmented.names(mode)), recipe, seed)
        for mode in options
        for recipe in stability.RECIPES
        for seed in SEEDS
    ]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_folds, initargs=(train, replay, initial)
    ) as pool:
        ordered = pool.map(_trial, jobs)
        for mode, _, recipe, _ in jobs[:: len(SEEDS)]:
            trials = [next(ordered) for _ in SEEDS]
            value = stability.rank(trials)
            results.append(dict(mode=mode, recipe=asdict(recipe), rank=value, trials=trials))
            print(mode, recipe.name, round(value, 4), flush=True)
    engine.dump(folder / "folds.json", results)
    winner = max(results, key=lambda d: d["rank"])
    engine.dump(
        folder / "choice.json",
        dict(
            mode=winner["mode"],
            recipe=winner["recipe"],
            rank=winner["rank"],
            seed=SEEDS[0],
            protocol="Maximize worst seed mean of pooled F1, mean layout F1 and mean layout AP",
        ),
    )
    return winner["mode"], stability.Recipe(**winner["recipe"])


def fit(train, val, initial, replay, recipe, schema, folder):
    """Train in Excel and independently replay the chosen path."""
    folder.mkdir()
    logs = []
    net = continue_training.widen(initial, len(schema))
    for step, stage in enumerate(stability.stages(recipe)):
        seed = SEEDS[0] + step
        x, y = stability.examples(train, net, replay, stage, seed)
        settings = dict(epochs=stage.epochs, rate=stage.rate, seed=seed)
        reference, _ = improve.rehearse(net, x, y, **settings)
        path = folder / f"stage-{step}.xlsx"
        net, log = engine.train(x, y, schema, path, start_from=net, **settings)
        np.testing.assert_allclose(net.w, reference.w, atol=1e-9, rtol=0)
        np.testing.assert_allclose(net.v, reference.v, atol=1e-9, rtol=0)
        logs.append(dict(recipe=asdict(stage), seed=seed, training=log))
    shutil.copyfile(path, folder / "Cellf.xlsx")
    scores = benchmark.score(val, net)
    point = improve.operating(val, scores)
    if point is None:
        raise ValueError("No validation threshold at the minimum precision")
    threshold = point["threshold"]
    engine.dump(folder / "training.json", logs)
    engine.dump(folder / "model.json", net.export(schema, threshold))
    engine.dump(
        folder / "frozen.json",
        dict(
            model_sha256=pretrain.digest(folder / "model.json"),
            threshold=threshold,
            validation=scale._brief(benchmark.report(val, scores, threshold)),
        ),
    )
    verify(folder, net)
    return net


def refinements():
    return [
        dict(sampler=s, rate=rate, epochs=epochs, **settings)
        for s in ("topneg", "boundary", "hard")
        for rate, epochs in ((0.005, 2), (0.02, 4))
        for settings in ({}, {"balance": True}, {"noise": 0.05})
    ]


def robust_point(val, net, cut):
    scores = benchmark.score(val, net)
    report = benchmark.report(val, scores, cut)
    cv = improve.held_out(val, scores)
    return dict(
        **scale._brief(report),
        formula_hits=report["formula_hits"],
        missing_hits=report["missing_hits"],
        serious_hits=report["serious_hits"],
        held_out_threshold=cv,
        macro_f1=stability.assess(val, scores, [cut] * len(val))["mean_layout_f1"],
    )


def objections(base, trial):
    reasons = []
    if trial["precision"] < 0.9 or trial["recall"] <= base["recall"]:
        reasons.append("validation")
    for key in ("formula_hits", "missing_hits", "serious_hits", "macro_f1"):
        if trial[key] < base[key]:
            reasons.append(key)
    if (trial["held_out_threshold"]["precision"] or 0) < (
        base["held_out_threshold"]["precision"] or 0
    ):
        reasons.append("held_out_threshold")
    return reasons


def run(source, out, research, mode, workers=4):
    groups, excluded, sha = scale.locked_split(research)
    parent, meta = start(source, sha, excluded)
    code = improve.feature_code(mode)
    books = read_labeled(research)
    if pipeline.groups({k: b.book for k, b in books.items()}, scale.SEED) != groups:
        raise ValueError("Unexpected benchmark layout split")
    out.mkdir(parents=True, exist_ok=False)
    print("Preparing training groups", flush=True)
    train = benchmark.prepare(books, groups["train"], extended=mode)
    replay, synthetic = improve.replay_pool(mode)
    options = list(dict.fromkeys([augmented.PATTERNS, mode]))
    chosen, recipe = choose(train, replay, parent, options, out, workers)
    schema = augmented.names(chosen)
    if chosen != mode:
        train = [replace(b, x=np.ascontiguousarray(b.x[:, : len(schema)])) for b in train]
        replay = np.ascontiguousarray(replay[0][:, : len(schema)]), replay[1]
    # Build validation features only after choosing the training recipe.
    val = benchmark.prepare(books, groups["validation"], extended=chosen)
    base = out / "base"
    net = fit(train, val, parent, replay, recipe, schema, base)
    baseline = robust_point(val, net, _read(base / "frozen.json")["threshold"])
    print("Supervised fit", baseline, flush=True)
    trial = out / "refinement"
    trial.mkdir()
    details = dict(
        parent=str(base),
        parent_sha256=pretrain.digest(base / "model.json"),
        extended=chosen,
        locked_split_sha256=sha,
        training_groups=groups["train"],
        validation_groups=groups["validation"],
        feature_code=improve.feature_code(chosen),
        synthetic=synthetic,
        replay_rows=len(replay[1]),
    )
    result = improve.optimize(
        trial,
        net,
        schema,
        train,
        val,
        replay,
        details,
        specs=refinements(),
        rounds=3,
        seeds=3,
        min_gain=2,
        slack=0,
    )
    folder = base
    validation = baseline
    rule = dict(base=baseline)
    if result["improved"]:
        new, cut, _ = pipeline.load_auditor(trial / "model.json")
        point = robust_point(val, new, cut)
        problems = objections(baseline, point)
        rule.update(refined=point, objections=problems)
        if not problems:
            folder = trial
            validation = point
    if code != improve.feature_code(mode) or meta["provenance_sha256"] != pretrain.digest(
        source / "provenance.json"
    ):
        raise ValueError("Inputs changed during training")
    engine.dump(out / "decision.json", dict(**rule, selected=folder.name))
    for name in ("model.json", "Cellf.xlsx"):
        shutil.copyfile(folder / name, out / name)
    shutil.copyfile(source / "provenance.json", out / "provenance.json")
    net, cut, stored = pipeline.load_auditor(out / "model.json")
    verify(out, net)
    if stored != chosen or robust_point(val, net, cut) != validation:
        raise ValueError("Reloaded validation changed")
    frozen = dict(
        parent=str(source),
        parent_sha256=meta["model_sha256"],
        split_sha256=sha,
        model_sha256=pretrain.digest(out / "model.json"),
        provenance_sha256=meta["provenance_sha256"],
        feature_code=improve.feature_code(chosen),
        threshold=cut,
        calibrated=True,
        extended=chosen,
        selected=folder.name,
        validation=validation,
    )
    engine.dump(out / "frozen.json", frozen)
    print("Frozen without test scoring", frozen["validation"], flush=True)


def evaluate(out, research):
    frozen = _read(out / "frozen.json")
    groups, _, sha = scale.locked_split(research)
    if (out / "report.json").exists():
        raise FileExistsError("Already scored")
    model = out / "model.json"
    net, cut, mode = pipeline.load_auditor(model)
    verify(out, net)
    if (
        sha != frozen["split_sha256"]
        or pretrain.digest(model) != frozen["model_sha256"]
        or not frozen["calibrated"]
        or cut != frozen["threshold"]
        or improve.feature_code(mode) != frozen["feature_code"]
    ):
        raise ValueError("Frozen model, code or benchmark changed")
    books = read_labeled(research)
    val = benchmark.prepare(books, groups["validation"], extended=mode)
    if robust_point(val, net, cut) != frozen["validation"]:
        raise ValueError("Validation did not reproduce")
    test = benchmark.prepare(books, groups["test"], extended=mode)
    scores = benchmark.score(test, net)
    report = benchmark.report(test, scores, cut)
    engine.dump(
        out / "report.json",
        dict(frozen=frozen, test=report, metrics=stability.assess(test, scores, [cut] * len(test))),
    )
    pipeline.audit(engine.ASSETS / "Campus.xlsx", model, out)
    print(scale._brief(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("train", "evaluate"))
    parser.add_argument("--source", type=Path, default=Path("outputs/robust/pretrain"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--research", type=Path, default=Path("outputs/research"))
    parser.add_argument(
        "--extended", choices=(augmented.ROLES, augmented.PATTERNS), default=augmented.PATTERNS
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.task == "train":
        run(args.source, args.out, args.research, args.extended, args.workers)
    else:
        evaluate(args.out, args.research)
