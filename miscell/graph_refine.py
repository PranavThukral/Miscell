"""Replay the cell model's accepted rounds with both workbook neighborhoods attached."""

import argparse
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import (
    benchmark,
    contrast,
    engine,
    generalize,
    graph_study,
    improve,
    pipeline,
    pretrain,
    scale,
)
from .benchmark_data import read_labeled
from .generalize import _read

P = graph_study.P


def perturb(x, y, rng, **options):
    """Keep the exact target perturbations, including neutral self copies."""
    own, labels = improve.regularize(x[:, :P], y, rng, **options)
    repeats = len(labels) // len(x)
    out = np.tile(x, (repeats, 1))
    for start in (P, 2 * P):
        block = out[:, start : start + P]
        same = np.all(block == out[:, :P], axis=1)
        block[same] = own[same]
    out[:, :P] = own
    return out, labels


def verified(folder):
    frozen = _read(folder / "frozen.json")
    net, cut, mode = pipeline.load_auditor(folder / "model.json")
    generalize.verify(folder, net)
    if (
        frozen["model_sha256"] != pretrain.digest(folder / "model.json")
        or frozen["threshold"] != cut
    ):
        raise ValueError("Changed model or cutoff")
    if "feature_code" in frozen and frozen["feature_code"] != improve.feature_code(mode):
        raise ValueError("Changed feature extractor")
    return net, frozen


def export_control(control, out):
    """Attach the parent run's provenance to its pre-refinement checkpoint."""
    _, full = verified(control)
    _, base = verified(control / "base")
    validation = _read(control / "decision.json")["base"]
    if any(validation[k] != v for k, v in base["validation"].items()):
        raise ValueError("Control validation differs")
    if _read(control / "refinement/frozen.json")["parent_sha256"] != base["model_sha256"]:
        raise ValueError("Wrong refinement parent")
    if full["provenance_sha256"] != pretrain.digest(control / "provenance.json"):
        raise ValueError("Wrong provenance")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("model.json", "Miscell.xlsx"):
        shutil.copyfile(control / "base" / name, out / name)
    shutil.copyfile(control / "provenance.json", out / "provenance.json")
    engine.dump(out / "frozen.json", dict({**full, **base}, selected="base", validation=validation))


def refine(graph, control, out, research):
    net, meta = verified(graph)
    old, base = verified(control / "base")
    ref, full = verified(control)
    plan = _read(control / "refinement/frozen.json")
    groups, _, sha = scale.locked_split(research)
    if (
        meta["control_sha256"] != base["model_sha256"]
        or plan["parent_sha256"] != base["model_sha256"]
        or plan["model_sha256"] != full["model_sha256"]
        or meta["split_sha256"] != sha
        or full["split_sha256"] != sha
        or meta["parent_sha256"] != full["parent_sha256"]
        or meta["provenance_sha256"] != full["provenance_sha256"]
        or meta["provenance_sha256"] != pretrain.digest(graph / "provenance.json")
    ):
        raise ValueError("Incompatible runs")
    out.mkdir(parents=True, exist_ok=False)
    books = read_labeled(research)
    if pipeline.groups({k: b.book for k, b in books.items()}, scale.SEED) != groups:
        raise ValueError("Groups changed")
    data = benchmark.prepare(books, groups["train"], extended=contrast.MODE)
    replay, _ = improve.replay_pool(contrast.MODE)
    train = graph_study.subset(data, "cell")
    val = benchmark.prepare(books, groups["validation"], extended=contrast.MODE)
    if generalize.robust_point(val, net, meta["threshold"]) != meta["validation"]:
        raise ValueError("Graph validation changed")
    path = []
    candidate = net
    for entry in plan["rounds"]:
        spec, seed = entry["spec"], entry["seed"]
        pool = improve.pool(train, old, (graph_study.views(replay[0], "cell"), replay[1]))
        wide = replace(pool, x=[b.x for b in data], replay=replay)
        x, y, _ = improve.assemble(wide, spec, seed, perturb=perturb)
        x = graph_study.views(x, meta["variant"])
        path_id = f"round-{entry['round']:02}"
        with np.load(control / "refinement/rounds" / (path_id + ".npz")) as original:
            np.testing.assert_array_equal(original["x"], x[:, :P])
            np.testing.assert_array_equal(original["y"], y)
        cfg = dict(epochs=spec["epochs"], rate=spec["rate"], seed=seed)
        old, _ = improve.rehearse(old, np.ascontiguousarray(x[:, :P]), y, **cfg)
        candidate, _ = improve.rehearse(candidate, x, y, **cfg)
        point = improve.operating(val, benchmark.score(val, candidate))
        if point is None:
            raise ValueError("No admissible threshold for refinement")
        path.append(dict(**entry, net=candidate, x=x, y=y, validation=point))
    for actual, expected in ((old.w, ref.w), (old.v, ref.v)):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
    print("Both training paths use identical target rows and labels.", flush=True)
    result, logs = improve.reproduce(net, path, contrast.FEATURES, val, out / "rounds")
    engine.dump(out / "parity.json", logs)
    last = f"round-{path[-1]['round']:02}"
    for ext, dest in ((".xlsx", "Miscell.xlsx"), (".json", "model.json")):
        shutil.copyfile(out / "rounds" / (last + ext), out / dest)
    shutil.copyfile(graph / "provenance.json", out / "provenance.json")
    generalize.verify(out, result)
    cut = logs[-1]["validation"]["threshold"]
    validation = generalize.robust_point(val, result, cut)
    if improve.feature_code(contrast.MODE) != meta["feature_code"]:
        raise ValueError("Changed feature extractor")
    frozen = dict(
        meta,
        parent=str(graph),
        parent_sha256=meta["model_sha256"],
        model_sha256=pretrain.digest(out / "model.json"),
        control_sha256=full["model_sha256"],
        rounds=plan["rounds"],
        threshold=cut,
        validation=validation,
        control_validation=full["validation"],
        objections=generalize.objections(full["validation"], validation),
    )
    engine.dump(out / "frozen.json", frozen)
    print("Frozen validation", validation, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--control", type=Path, default=Path("outputs/robust/final"))
    p.add_argument("--export-control", type=Path)
    p.add_argument("--research", type=Path, default=Path("outputs/research"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.export_control:
        export_control(args.control, args.export_control)
    refine(args.graph, args.control, args.out, args.research)
