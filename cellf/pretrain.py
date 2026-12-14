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


def training_rows(source, split_sha, excluded):
    info = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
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
    return x, y, spec


def run(source, out, research):
    _, excluded, split_sha = scale.locked_split(research)
    out.mkdir(parents=True, exist_ok=False)
    x, y, spec = training_rows(source, split_sha, excluded)
    print(f"{spec['distinct_layouts']} layouts, {len(y)} rows, zero annotated rows", flush=True)
    engine.dump(out / "provenance.json", spec)
    settings = dict(epochs=2, rate=0.075, seed=17)
    ref, _ = scale.rehearse(x, y, **settings)
    # Save a distinct numerical reference for development while Excel runs.
    engine.dump(out / "rehearsal.json", ref.export(EXTENDED_NAMES, 0.5))
    fit, log = engine.train(x, y, EXTENDED_NAMES, out / "Cellf.xlsx", **settings)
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
    args = p.parse_args()
    run(args.source, args.out, args.research)
