"""Train the 63-input starting point on injected faults only. No benchmark labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import bulk, engine, pairs, scale
from .features import EXTENDED_NAMES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def external_exclusions(info, path, excluded):
    """Exclude whole Enron source plus matching layouts of faulty and corrected versions."""
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit["inputs"]["manifest_sha256"] != info["manifest_sha256"]:
        raise ValueError("External overlap check is for a different manifest")
    layouts, files = set(), set()
    for corpus in ("enron-errors", "info1"):
        rows = audit[corpus]["rows"]
        if not rows or not any(row["role"] == "faulty" for row in rows):
            raise ValueError("Missing external data")
        layouts.update(row["layout"] for row in rows)
        files.update(row["raw_match"] for row in rows if row.get("raw_match"))
    if layouts & set(excluded):
        raise ValueError("External evaluation and annotated benchmark share a layout")
    kept = [
        row
        for row in info["books"]
        if row["source"].startswith(("fuse/", "sheetpedia/fuse/", "sheetpedia/excelforum/"))
        and row["source"] not in files
        and row["layout"] not in layouts
    ]
    return dict(
        info,
        books=kept,
        bulk_books_used=len(kept),
        target=7000,
        external_exclusions=dict(
            leakage_sha256=digest(path),
            layouts=sorted(layouts),
            removed=len(info["books"]) - len(kept),
        ),
    )


def training_rows(source, split_sha, excluded, *, external=None):
    info = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    if external is not None:
        info = external_exclusions(info, external, excluded)
    if info["locked_split_sha256"] != split_sha or not info["reserved_challenge"]:
        raise ValueError("Missing the original layout exclusions")
    if info["code"] != scale._code(bulk.load_book, pairs.examples):
        raise ValueError("Cached inputs are stale")
    manifest = Path(info["manifest"])
    if digest(manifest) != info["manifest_sha256"]:
        raise ValueError("Manifest changed")
    rows = {v["id"]: v for v in map(json.loads, manifest.read_bytes().splitlines())}
    seen, layouts, xs, ys = set(), set(), [], []
    for entry in info["books"]:
        key = entry["id"]
        group = entry["actual_layout"]
        if (
            key in seen
            or key not in rows
            or group in excluded
            or group in layouts
            or group != entry["layout"]
            or scale.reserved(group)
            or any(entry.get(k) != v for k, v in rows[key].items())
        ):
            raise ValueError("Repeated, mismatched or excluded training workbook")
        seen.add(key)
        layouts.add(group)
        data = scale.load_rows(source / "rows", entry)
        if data.layout != group:
            raise ValueError("Cached feature layout mismatch")
        for label, field in enumerate(("controls", "faults")):
            count = entry[field]
            choices = np.flatnonzero(data.y == label)
            if not 1 <= count <= len(choices):
                raise ValueError("Mismatched cached example count")
            take = choices[:count]
            xs.append(data.x[take])
            ys.append(data.y[take])
    if len(layouts) != info["bulk_books_used"] or len(layouts) < info["target"]:
        raise ValueError("Workbook shortfall")
    x = np.vstack(xs)
    y = np.concatenate(ys)
    # Save the bulk selection, without inheriting the former annotated training mixture.
    spec = {
        k: info[k]
        for k in (
            "manifest",
            "manifest_sha256",
            "locked_split_sha256",
            "code",
            "reserved_challenge",
            "bulk_books_used",
            "books",
            "target",
        )
    }
    spec.update(
        annotated_rows=0,
        distinct_layouts=len(layouts),
        controls=int(sum(y == 0)),
        faults=int(sum(y == 1)),
        inputs_sha256=hashlib.sha256(
            x.astype("<f8").tobytes() + y.astype("<f8").tobytes()
        ).hexdigest(),
    )
    if external is not None:
        spec["external_exclusions"] = info["external_exclusions"]
    return x, y, spec


def run(source, out, research, *, external=None):
    _, excluded, split_sha = scale.locked_split(research)
    out.mkdir(parents=True, exist_ok=False)
    x, y, spec = training_rows(source, split_sha, excluded, external=external)
    print(f"{spec['distinct_layouts']} layouts, {len(y)} rows, zero annotated rows", flush=True)
    engine.dump(out / "provenance.json", spec)
    settings = dict(epochs=2, rate=0.075, seed=17)
    ref, _ = scale.rehearse(x, y, **settings)
    # Save a distinct numerical reference for development while Excel runs.
    engine.dump(out / "rehearsal.json", ref.export(EXTENDED_NAMES, 0.5))
    fit, log = engine.train(x, y, EXTENDED_NAMES, out / "Miscell.xlsx", **settings)
    np.testing.assert_allclose(fit.w, ref.w, atol=1e-9, rtol=0)
    np.testing.assert_allclose(fit.v, ref.v, atol=1e-9, rtol=0)
    if log["positives"] != spec["faults"] or log["examples"] != spec["controls"] + spec["faults"]:
        raise ValueError("Training counts do not reconcile")
    engine.dump(out / "model.json", fit.export(EXTENDED_NAMES, 0.5))
    engine.dump(out / "training.json", log)
    engine.dump(
        out / "frozen.json",
        dict(
            settings=settings,
            model_sha256=digest(out / "model.json"),
            provenance_sha256=digest(out / "provenance.json"),
            threshold=0.5,
            calibrated=False,
        ),
    )
    print(log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("outputs/scale/trained"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--research", type=Path, default=Path("outputs/research"))
    p.add_argument("--exclude-external", type=Path, help="external_labels leakage.json")
    args = p.parse_args()
    run(args.source, args.out, args.research, external=args.exclude_external)
