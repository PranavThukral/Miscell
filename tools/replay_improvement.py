"""Rebuild accepted miscell.improve rounds from source data without tuning or scoring test books."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from miscell import augmented, benchmark, improve, pipeline, scale
from miscell.benchmark_data import read_labeled
from tools.compare_scale import verify_workbook


def replay_round(train, net, replay, step, archive):
    # Mining used the preceding NumPy rehearsal. Even a last-bit change from Excel
    # can change the ordering of tied training examples.
    spec, seed = step["spec"], step["seed"]
    x, y, _ = improve.assemble(improve.pool(train, net, replay), spec, seed)
    with np.load(archive, allow_pickle=False) as rows:
        if not np.array_equal(x, rows["x"]) or not np.array_equal(y, rows["y"]):
            raise ValueError(f"Rebuilt training data differs from {archive}")
    return improve.rehearse(net, x, y, seed=seed, epochs=spec["epochs"], rate=spec["rate"])


def verify(run, research):
    frozen = json.loads((run / "frozen.json").read_text(encoding="utf-8"))
    meta = json.loads((run / "continuation.json").read_text(encoding="utf-8"))
    parent = Path(meta["parent"])
    mode = meta["extended"]
    schema = augmented.names(mode)
    old, net, cut, initial, sha = improve.start_network(parent, schema)
    if sha != frozen["parent_sha256"] or sha != meta["parent_sha256"]:
        raise ValueError("Parent changed")
    groups, _, digest = scale.locked_split(research)
    if (
        digest != meta["locked_split_sha256"]
        or groups["train"] != meta["training_groups"]
        or groups["validation"] != meta["validation_groups"]
        or list(schema) != meta["features"]
    ):
        raise ValueError("Development split or input schema changed")
    model = run / "model.json"
    steps = frozen["rounds"]
    if (
        not steps
        or len(steps) != frozen["chosen_round"]
        or hashlib.sha256(model.read_bytes()).hexdigest() != frozen["model_sha256"]
    ):
        raise ValueError("Frozen checkpoint changed")
    verify_workbook(model)
    books = read_labeled(research)
    train = benchmark.prepare(books, groups["train"], extended=mode)
    val = benchmark.prepare(books, groups["validation"], extended=mode)
    improve.check_start(old, net, cut, initial, val)
    replay, _ = improve.replay_pool(mode)
    for index, step in enumerate(steps, 1):
        if step["round"] != index:
            raise ValueError("Out-of-order rounds")
        base = run / "rounds" / f"round-{index:02}"
        net, log = replay_round(train, net, replay, step, base.with_suffix(".npz"))
        saved, cut, actual = pipeline.load_auditor(base.with_suffix(".json"))
        if actual != mode:
            raise ValueError("Wrong round schema")
        for a, b in ((net.w, saved.w), (net.v, saved.v)):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=0, equal_nan=False)
        print(f"{run} round {index} matched, {log['updates']} updates")
    if base.with_suffix(".json").read_bytes() != model.read_bytes() or cut != frozen["threshold"]:
        raise ValueError("Final model does not match the last accepted round")
    result = scale._brief(benchmark.report(val, benchmark.score(val, saved), cut))
    if result != frozen["validation"]:
        raise ValueError("Validation changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--research", type=Path, default=Path("outputs/research"))
    args = parser.parse_args()
    for run in args.runs:
        print(verify(run, args.research))
