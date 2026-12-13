"""Independent comparison using the frozen, previously reported EUSES test split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cellf import benchmark, engine, pipeline
from cellf.benchmark_data import REV, read_labeled


def compare(books, split, original, candidate):
    """Score at each saved cutoff. Check sensitivity to removing one layout at a time."""
    if split["source_commit"] != REV:
        raise ValueError("The source changed since the original benchmark")
    batches = {}
    results = {}
    for key, path in (("previous", original), ("expanded", candidate)):
        net, cutoff, mode = pipeline.load_auditor(path)
        if mode not in batches:
            batches[mode] = benchmark.prepare(books, split["groups"]["test"], extended=mode)
        batch = batches[mode]
        results[key] = benchmark.report(batch, benchmark.score(batch, net), cutoff)
    sensitivity = {}
    for layout, names in split["groups"]["test"].items():
        row = {}
        for key, m in results.items():
            subset = [c for name, c in m["by_book"].items() if name not in names]
            tp, fp, fn = (sum(c[k] for c in subset) for k in ("tp", "fp", "fn"))
            row[key] = dict(
                precision=benchmark.ratio(tp, tp + fp),
                recall=benchmark.ratio(tp, tp + fn),
                f1=benchmark.ratio(2 * tp, 2 * tp + fp + fn),
            )
        sensitivity[layout] = row
    return dict(**results, leave_one_layout_out=sensitivity)


def verify_workbook(model):
    """Verify that the deployed matrices came from the adjacent Excel workbook."""
    net, _, _ = pipeline.load_auditor(model)
    saved, _, _ = engine._read_excel(
        model.with_name("Cellf.xlsx"), net.w.shape[1] - 1, len(net.w), 32, 1
    )
    for a, b in ((net.w, saved.w), (net.v, saved.v)):
        if not np.array_equal(a, b):
            raise ValueError("Workbook and exported model disagree")


def verify_provenance(run, split, *, allow_code_change=False):
    """Reconcile the published workbook count against the frozen inputs and Excel job."""

    def read(name):
        return json.loads((run / name).read_text(encoding="utf-8"))

    source = read("provenance.json")
    changed = []
    frozen = read("frozen.json")
    if hashlib.sha256((run / "model.json").read_bytes()).hexdigest() != frozen["model_sha256"]:
        raise ValueError("Frozen model hash mismatch")
    if "parent_sha256" in frozen:
        meta = read("continuation.json")
        if "feature_code" in meta:
            from cellf.continue_training import feature_code

            current = feature_code()
            changed = sorted(k for k, v in meta["feature_code"].items() if current.get(k) != v)
            if changed and not allow_code_change:
                raise ValueError("The feature extraction code changed since training")
        parent = Path(meta["parent"])
        if (
            hashlib.sha256((parent / "model.json").read_bytes()).hexdigest()
            != frozen["parent_sha256"]
        ):
            raise ValueError("Starting weights changed")
        if (parent / "provenance.json").read_bytes() != (run / "provenance.json").read_bytes():
            raise ValueError("Continued model changed source provenance")
        if meta["training_groups"] != split["groups"]["train"]:
            raise ValueError("Continuation used different training groups")
        train = json.loads((parent / "training.json").read_text(encoding="utf-8"))
    else:
        train = read("training.json")
    manifest = Path(source["manifest"]).read_bytes()
    if hashlib.sha256(manifest).hexdigest() != source["manifest_sha256"]:
        raise ValueError("Training manifest changed")
    raw = {r["id"]: r for r in map(json.loads, manifest.splitlines())}
    excluded = {layout for groups in split["groups"].values() for layout in groups}
    rows = source["books"]
    ids = {b["id"] for b in rows}
    if (
        len(rows) != len(ids)
        or len(ids) != source["bulk_books_used"]
        or len(ids) < source["target"]
    ):
        raise ValueError("Workbook count mismatch")
    if "parent_sha256" in frozen and meta.get("replay_books"):
        replay = read("replay.json")
        if (
            replay["selected"] != meta["replay_books"]
            or replay["used"] != len(replay["books"])
            or not set(replay["books"]).issubset(ids)
        ):
            raise ValueError("Replay used workbooks outside the pretraining sample")
    for b in rows:
        layout = b["actual_layout"]
        if layout in excluded or (source["reserved_challenge"] and int(layout, 16) % 10 == 0):
            raise ValueError("Holdout leakage")
        if any(b[k] != v for k, v in raw[b["id"]].items()) or b["layout"] != layout:
            raise ValueError("Workbook metadata mismatch")
        if min(b["controls"], b["faults"]) < 1:
            raise ValueError("Workbook missing a control or an injected mistake")
    counts = [sum(b[k] for b in rows) for k in ("controls", "faults")]
    if (
        counts != train["mixture"]["bulk_rows"]
        or sum(counts) + sum(train["mixture"]["strong_rows"]) != train["excel"]["examples"]
    ):
        raise ValueError("Excel training examples do not reconcile")
    result = dict(
        books=len(ids),
        layouts=len({b["layout"] for b in rows}),
        controls=counts[0],
        faults=counts[1],
    )
    if changed:
        result["changed_feature_files"] = changed
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--previous", type=Path, default=Path("outputs/real"))
    p.add_argument("--cache", type=Path, default=Path("outputs/research"))
    p.add_argument(
        "--allow-code-change",
        action="store_true",
        help="report code drift while still requiring identical per-book test results",
    )
    args = p.parse_args()
    verify_workbook(args.candidate)
    split = json.loads((args.previous / "split.json").read_text(encoding="utf-8"))
    result = compare(read_labeled(args.cache), split, args.previous / "model.json", args.candidate)
    result["verified"] = verify_provenance(
        args.candidate.parent, split, allow_code_change=args.allow_code_change
    )
    print("Verified", result["verified"])
    known = json.loads((args.previous / "report.json").read_text(encoding="utf-8"))["test"]
    if result["previous"]["by_book"] != known["by_book"]:
        raise ValueError("Previous results did not reproduce on the locked split")
    reported = json.loads(args.candidate.with_name("report.json").read_text(encoding="utf-8"))
    if result["expanded"]["by_book"] != reported["test"]["by_book"]:
        raise ValueError("Expanded results did not reproduce")
    for key in ("previous", "expanded"):
        m = result[key]
        print(
            key, {k: m[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1", "serious_hits")}
        )
    engine.dump(args.candidate.with_name("comparison.json"), result)


if __name__ == "__main__":
    main()
