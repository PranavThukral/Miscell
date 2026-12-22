"""Train the operator network on stored operators, calibrate on validation layouts, then test.

    python -m miscell.operator_study collect --out outputs/operator/run
    python -m miscell.operator_study select --out outputs/operator/run
    python -m miscell.operator_study train --out outputs/operator/run
    python -m miscell.operator_study evaluate --out outputs/operator/run
    python -m miscell.operator_study package --out outputs/operator/run --dest checkpoints/operator

Stored operators are weak labels and include any mistakes in the originals. Each
layout has one workbook. A salted hash assigns whole layouts to training, validation
or test before any sampling. Validation alone chooses the recipe and the cutoff. The
model and cutoff are frozen before any test layout, stress case or labeled book is read.
"""

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import block_faults, bulk, contrast, engine, operators, pipeline, pretrain, scale, synthetic
from .operators import OPS

# The project's old name. Changing it would move layouts between the splits.
SALT = "cellf:operator"
SEED = 17
PER_RUN = 4  # rows drawn from one copied run
PER_LAYOUT = 128  # rows collected from one workbook. Recipes may keep fewer.
RUN_BUDGET = 0.01  # validation runs flagged against their stored operator
LAYOUT_BUDGET = 0.05  # validation workbooks with any such flag
CUTS = tuple(round(c, 3) for c in (*np.arange(0.30, 0.99, 0.01), 0.995, 0.999))
SYNTHETIC_SEEDS = tuple(range(90001, 90009))
STRESS_SEED = 27461
RECIPES = tuple(
    dict(power=1.0, rate=rate, cap=cap, synthetic=extra)
    for rate, cap, extra in product((0.05, 0.1), (32, 128), (False, True))
)
EPOCHS = 16
SEEDS = (17, 41, 721)
BASE_MODEL = Path("checkpoints/clean-101/model.json")
EXAMPLES = (Path("examples/OneError.xlsx"), Path("examples/RepeatedError.xlsx"))


def part(layout):
    n = int(hashlib.sha256(f"{SALT}:{layout}".encode()).hexdigest()[:8], 16) % 10
    return "test" if n == 0 else "validation" if n == 1 else "train"


def feature_code():
    from . import operator_features

    return pretrain.digest(Path(operator_features.__file__))


def matching_source(content, expected):
    """Accept the recorded checkout's line endings, never different feature logic."""
    lf = content.replace(b"\r\n", b"\n")
    return any(hashlib.sha256(b).hexdigest() == expected for b in (lf, lf.replace(b"\n", b"\r\n")))


def verify_package(folder, record, provenance_sha, cut):
    from . import operator_features

    frozen, collection = record["frozen"], record["collection"]
    if (
        collection["provenance_sha256"] != provenance_sha
        or collection["data_sha256"] != frozen["data_sha256"]
        or collection["feature_code_sha256"] != frozen["feature_code_sha256"]
        or not matching_source(
            Path(operator_features.__file__).read_bytes(), frozen["feature_code_sha256"]
        )
        or pretrain.digest(folder / "model.json") != frozen["model_sha256"]
        or record["model_sha256"] != frozen["model_sha256"]
        or pretrain.digest(folder / "Miscell.xlsx") != record["workbook_sha256"]
        or cut != frozen["threshold"]
    ):
        raise ValueError("Inputs or checkpoint do not match the frozen run")


def _sample(rows, seed_text):
    """At most PER_RUN copies per run and PER_LAYOUT distinct rows per workbook."""
    rng = np.random.default_rng(int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16))
    groups = defaultdict(list)
    for key in sorted(rows):
        obs = rows[key]
        groups[("cell", key) if obs.group is None else ("run", obs.group)].append(key)
    order = sorted(groups, key=repr)
    seen, xs, ys = set(), [], []
    for i in rng.permutation(len(order)):
        keys = groups[order[i]]
        for j in sorted(rng.permutation(len(keys))[:PER_RUN]):
            obs = rows[keys[j]]
            item = (tuple(obs.values), obs.label)
            if item in seen:
                continue
            seen.add(item)
            xs.append(obs.values)
            ys.append(obs.label)
        if len(ys) >= PER_LAYOUT:
            break
    xs, ys = xs[:PER_LAYOUT], ys[:PER_LAYOUT]
    return np.asarray(xs, float).reshape(-1, operators.INPUTS), np.asarray(ys, int)


def _masking(book, rows, found, layout):
    """Swap one run to another operator. Every input row and group must stay identical."""
    from .operator_features import extract

    if not found:
        return None
    group = sorted(found, key=repr)[int(layout, 16) % len(found)]
    keys, label = found[group]
    other = (label + 1 + int(layout, 16) % 3) % len(OPS)
    edited = dict(book)
    for k in keys:
        edited[k] = rows[k].suggest(OPS[other])
    after = extract(edited)
    same = set(after) == set(rows) and all(
        after[k].values == rows[k].values
        and after[k].group == rows[k].group
        and after[k].label == (other if k in keys else rows[k].label)
        for k in rows
    )
    return dict(same=same, run=len(keys))


def _observe(job):
    from .operator_features import extract

    cache, entry, split = job
    book = bulk.load_book(cache, entry)
    rows = extract(book)
    layout = entry["actual_layout"]
    x, y = _sample(rows, f"{SALT}:{layout}")
    found = operators.runs(rows)
    # Single cells also receive a unique group ID. Count copies separately
    # from the stricter uniform runs of at least three used for prediction.
    sizes = Counter(o.group for o in rows.values() if o.group is not None)
    result = dict(
        layout=layout,
        split=split,
        observations=len(rows),
        by_operator=np.bincount([o.label for o in rows.values()], minlength=len(OPS)).tolist(),
        grouped=sum(n for n in sizes.values() if n > 1),
        runs=len(found),
        run_cells=sum(len(k) for k, _ in found.values()),
        x=x,
        y=y,
    )
    if split != "train":
        groups = sorted(found, key=repr)
        result["run_x"] = np.asarray(
            [rows[k].values for g in groups for k in found[g][0]], float
        ).reshape(-1, operators.INPUTS)
        result["run_size"] = np.asarray([len(found[g][0]) for g in groups], int)
        result["run_label"] = np.asarray([found[g][1] for g in groups], int)
        result["masking"] = _masking(book, rows, found, layout)
    return result


def _books(source):
    """The clean-start pool after re-checking every exclusion it promises."""
    info = _read(source / "provenance.json")
    frozen = _read(source / "frozen.json")
    if pretrain.digest(source / "provenance.json") != frozen["provenance_sha256"]:
        raise ValueError("Input provenance changed")
    manifest = Path(info["manifest"])
    if pretrain.digest(manifest) != info["manifest_sha256"]:
        raise ValueError("Manifest changed")
    _, excluded, split_sha = scale.locked_split(Path("outputs/research"))
    held = set(info["external_exclusions"]["layouts"])
    books = info["books"]
    layouts = [b["actual_layout"] for b in books]
    if (
        info["locked_split_sha256"] != split_sha
        or info["annotated_rows"] != 0
        or len(set(layouts)) != len(books)
        or any(b["actual_layout"] != b["layout"] for b in books)
        or any(b["source"].startswith("enron") for b in books)
        or not all(b["source"].startswith(("fuse/", "sheetpedia/")) for b in books)
        or set(layouts) & (set(excluded) | held)
        or any(map(scale.reserved, layouts))
    ):
        raise ValueError("Expected one non-Enron workbook per unreserved layout")
    return manifest.parent, books, pretrain.digest(source / "provenance.json")


def _synthetic():
    """Clean generated books from separate seeds. Never one of the stress cases."""
    from .operator_features import extract

    stress = {frozenset(b.case.clean.items()) for b in block_faults.generate(STRESS_SEED)}
    xs, ys, books, seen = [], [], [], set()
    skipped = 0
    for seed in SYNTHETIC_SEEDS:
        for case in synthetic.generate(seed, 256):
            signature = frozenset(case.clean.items())
            if signature in stress or signature in seen:
                skipped += 1
                continue
            seen.add(signature)
            x, y = _sample(extract(case.clean), f"{SALT}:synthetic:{seed}:{len(seen)}")
            xs.append(x)
            ys.append(y)
            books.append(np.full(len(y), len(seen)))
    data = dict(synthetic_x=np.vstack(xs), synthetic_y=np.concatenate(ys))
    data["synthetic_layout"] = np.concatenate(books)
    return data, dict(books=len(seen), skipped=skipped)


def collect(source, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    code = feature_code()
    cache, books, provenance = _books(source)
    jobs = [(cache, b, part(b["actual_layout"])) for b in books]
    data = defaultdict(list)
    summary = {s: Counter() for s in ("train", "validation", "test")}
    masking = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(_observe, jobs, chunksize=8)):
            s = r["split"]
            c = summary[s]
            c.update(
                layouts=1,
                eligible_layouts=int(r["observations"] > 0),
                run_layouts=int(r["runs"] > 0),
                observations=r["observations"],
                grouped=r["grouped"],
                runs=r["runs"],
                run_cells=r["run_cells"],
                sampled=len(r["y"]),
            )
            c.update({f"observed {op}": n for op, n in zip(OPS, r["by_operator"], strict=True)})
            data[s + "_x"].append(r["x"])
            data[s + "_y"].append(r["y"])
            data[s + "_layout"].append(np.full(len(r["y"]), i))
            if s != "train":
                data[s + "_run_x"].append(r["run_x"])
                data[s + "_run_size"].append(r["run_size"])
                data[s + "_run_label"].append(r["run_label"])
                data[s + "_run_layout"].append(np.full(len(r["run_size"]), i))
                if r["masking"]:
                    masking.update(checked=1, identical=int(r["masking"]["same"]))
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(jobs)} workbooks", flush=True)
    if feature_code() != code:
        raise ValueError("Operator feature code changed during collection")
    if masking["checked"] != masking["identical"]:
        raise ValueError(f"Swapping a run changed the inputs: {dict(masking)}")
    generated, extra = _synthetic()
    arrays = {k: np.concatenate(v) for k, v in data.items()}
    arrays.update(generated)
    np.savez_compressed(out / "data.npz", **arrays)
    engine.dump(
        out / "collect.json",
        dict(
            provenance_sha256=provenance,
            feature_code_sha256=code,
            data_sha256=pretrain.digest(out / "data.npz"),
            layouts=[[b["actual_layout"], s] for _, b, s in jobs],
            splits={s: dict(c) for s, c in summary.items()},
            masking=dict(masking),
            synthetic=dict(extra, seeds=SYNTHETIC_SEEDS, sampled=len(generated["synthetic_y"])),
            per_run=PER_RUN,
            per_layout=PER_LAYOUT,
            salt=SALT,
        ),
    )
    print(json.dumps(dict(splits=summary, masking=masking, synthetic=extra), default=dict))


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load(out, *, check=True):
    meta = _read(out / "collect.json")
    if check and (
        pretrain.digest(out / "data.npz") != meta["data_sha256"]
        or feature_code() != meta["feature_code_sha256"]
    ):
        raise ValueError("Collected rows or operator feature code changed")
    with np.load(out / "data.npz") as d:
        return {k: d[k] for k in d.files}, meta


def run_probabilities(net, data, split):
    """Average each run's member probabilities, in collection order."""
    p = net.forward(data[split + "_run_x"])[2]
    ends = np.cumsum(data[split + "_run_size"])
    sums = np.add.reduceat(p, ends - data[split + "_run_size"], axis=0) if len(ends) else p[:0]
    return sums / data[split + "_run_size"][:, None]


def outcomes(p, labels, layouts, cut):
    """Flags on stored runs, and the swap test: each run filled with every other operator."""
    top, win = p.max(axis=1), p.argmax(axis=1)
    sure = top >= cut
    wrong = sure & (win != labels)
    right = sure & (win == labels)
    flagged_layouts = set(layouts[wrong].tolist())
    per_layout = defaultdict(list)
    for lay, ok in zip(layouts.tolist(), right.tolist(), strict=True):
        per_layout[lay].append(ok)
    n = len(labels)
    return dict(
        cut=cut,
        runs=n,
        layouts=len(per_layout),
        answered=int(sure.sum()),
        stored_flags=int(wrong.sum()),
        stored_flag_rate=wrong.sum() / n if n else None,
        layouts_with_flags=len(flagged_layouts),
        layout_flag_rate=len(flagged_layouts) / len(per_layout) if per_layout else None,
        # Filling a run with another operator leaves the inputs unchanged, so the
        # averaged prediction is the same. A confident winner equal to the stored
        # operator flags all three swaps and proposes the stored formula.
        swap_trials=3 * n,
        swap_flags=int(3 * right.sum() + 2 * wrong.sum()),
        swap_restored=int(3 * right.sum()),
        swap_recall=(3 * right.sum() + 2 * wrong.sum()) / (3 * n) if n else None,
        swap_restored_rate=right.sum() / n if n else None,
        swap_restored_by_layout=float(np.mean([np.mean(v) for v in per_layout.values()]))
        if per_layout
        else None,
        accuracy=float((win == labels).mean()) if n else None,
        by_stored={
            op: dict(
                runs=int((labels == k).sum()),
                answered=int((sure & (labels == k)).sum()),
                restored=int((right & (labels == k)).sum()),
                flagged=int((wrong & (labels == k)).sum()),
            )
            for k, op in enumerate(OPS)
        },
    )


def calibrate(p, labels, layouts):
    """The lowest cutoff within both flag budgets on stored validation runs."""
    for cut in CUTS:
        r = outcomes(p, labels, layouts, cut)
        if r["stored_flag_rate"] <= RUN_BUDGET and r["layout_flag_rate"] <= LAYOUT_BUDGET:
            return cut, r
    return 1.0, outcomes(p, labels, layouts, 1.0)


def _cell_accuracy(net, data, split, cap=32):
    """Stored-operator accuracy on up to cap sampled formulas per held-out workbook."""
    keep = capped(data[split + "_layout"], cap)
    x, y = data[split + "_x"][keep], data[split + "_y"][keep]
    p = net.forward(x)[2]
    return dict(
        rows=len(y),
        accuracy=float((p.argmax(1) == y).mean()),
        loss=float(-np.log(p[np.arange(len(y)), y]).mean()),
        by_operator={op: int((y == k).sum()) for k, op in enumerate(OPS)},
    )


def capped(layouts, cap):
    """Keep the first cap collected rows of each workbook. Rows are stored in sample order."""
    starts = np.r_[0, np.flatnonzero(np.diff(layouts)) + 1]
    rank = np.arange(len(layouts)) - np.repeat(starts, np.diff(np.r_[starts, len(layouts)]))
    return rank < cap


def _training(data, recipe):
    keep = capped(data["train_layout"], recipe["cap"])
    x, y = data["train_x"][keep], data["train_y"][keep]
    if recipe["synthetic"]:
        keep = capped(data["synthetic_layout"], recipe["cap"])
        x = np.vstack((x, data["synthetic_x"][keep]))
        y = np.concatenate((y, data["synthetic_y"][keep]))
    return x, y


_shared = None


def _init(data):
    global _shared
    _shared = data


def _trial(job):
    recipe, seed = job
    data = _shared
    x, y = _training(data, recipe)
    net, batches, order = operators.plan(x, y, seed=seed, epochs=EPOCHS, power=recipe["power"])
    trace = []
    for epoch in order:
        for i in epoch:
            net.step(x[batches[i]], y[batches[i]], recipe["rate"])
        p = run_probabilities(net, data, "validation")
        cut, r = calibrate(p, data["validation_run_label"], data["validation_run_layout"])
        trace.append(
            dict(
                cut=cut,
                swap_restored_by_layout=r["swap_restored_by_layout"],
                swap_restored_rate=r["swap_restored_rate"],
                stored_flag_rate=r["stored_flag_rate"],
                layout_flag_rate=r["layout_flag_rate"],
                sample=_cell_accuracy(net, data, "validation"),
            )
        )
    return recipe, seed, trace


def select(out, workers):
    if (out / "selection.json").exists():
        raise FileExistsError("Recipe already selected")
    data, meta = _load(out)
    jobs = [(r, s) for r in RECIPES for s in SEEDS]
    trials = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(data,)) as pool:
        for recipe, seed, trace in pool.map(_trial, jobs):
            trials.append(dict(recipe=recipe, seed=seed, trace=trace))
            print(recipe, seed, [round(t["swap_restored_by_layout"], 4) for t in trace], flush=True)
    # Worst seed per recipe and epoch count. Ties go to fewer epochs, then list order.
    ranked = []
    for i, recipe in enumerate(RECIPES):
        runs = [t for t in trials if t["recipe"] == recipe]
        for e in range(EPOCHS):
            worst = min(t["trace"][e]["swap_restored_by_layout"] for t in runs)
            ranked.append((-worst, e, i))
    _, epoch, index = min(ranked)
    chosen = dict(RECIPES[index], epochs=epoch + 1, seed=SEED)
    engine.dump(
        out / "selection.json",
        dict(
            chosen=chosen,
            criterion="Worst seed's layout-averaged share of validation runs whose stored operator "
            "wins at the calibrated cutoff. The cutoff keeps flagged stored runs within "
            f"{RUN_BUDGET:.0%} and workbooks with any flag within {LAYOUT_BUDGET:.0%}.",
            data_sha256=meta["data_sha256"],
            trials=trials,
        ),
    )
    print("chosen", chosen)


def train(out):
    if (out / "frozen.json").exists():
        raise FileExistsError("Already trained and frozen")
    from .operator_features import NAMES

    data, meta = _load(out)
    selection = _read(out / "selection.json")
    if selection["data_sha256"] != meta["data_sha256"]:
        raise ValueError("Selection used different rows")
    chosen = selection["chosen"]
    x, y = _training(data, chosen)
    settings = dict(
        seed=chosen["seed"], epochs=chosen["epochs"], rate=chosen["rate"], power=chosen["power"]
    )
    reference, _ = operators.rehearse(x, y, **settings)
    net, log = operators.train(x, y, out / "Miscell.xlsx", **settings)
    np.testing.assert_allclose(net.w, reference.w, atol=1e-9, rtol=0)
    np.testing.assert_allclose(net.v, reference.v, atol=1e-9, rtol=0)
    p = run_probabilities(net, data, "validation")
    cut, validation = calibrate(p, data["validation_run_label"], data["validation_run_layout"])
    validation["sample"] = _cell_accuracy(net, data, "validation")
    curve = [
        outcomes(p, data["validation_run_label"], data["validation_run_layout"], c)
        for c in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
    ]
    engine.dump(
        out / "model.json",
        net.export(NAMES, cut, feature_code_sha256=meta["feature_code_sha256"]),
    )
    engine.dump(out / "training.json", log)
    engine.dump(
        out / "frozen.json",
        dict(
            settings=dict(settings, synthetic=chosen["synthetic"]),
            threshold=cut,
            model_sha256=pretrain.digest(out / "model.json"),
            workbook_sha256=pretrain.digest(out / "Miscell.xlsx"),
            data_sha256=meta["data_sha256"],
            feature_code_sha256=meta["feature_code_sha256"],
            selection_sha256=pretrain.digest(out / "selection.json"),
            validation=validation,
            validation_curve=curve,
            calibrated=True,
        ),
    )
    print(
        "cut",
        cut,
        {k: validation[k] for k in ("stored_flag_rate", "layout_flag_rate", "swap_restored_rate")},
    )


def frozen_model(out):
    frozen = _read(out / "frozen.json")
    net, cut = operators.load(out / "model.json")
    saved, _, _ = operators.read_workbook(out / "Miscell.xlsx")
    if (
        pretrain.digest(out / "model.json") != frozen["model_sha256"]
        or pretrain.digest(out / "Miscell.xlsx") != frozen["workbook_sha256"]
        or cut != frozen["threshold"]
        or feature_code() != frozen["feature_code_sha256"]
        or not (np.array_equal(saved.w, net.w) and np.array_equal(saved.v, net.v))
    ):
        raise ValueError("Frozen operator model, workbook or feature code changed")
    return net, cut, frozen


def flags(book, net, cut):
    """Flagged cells with the proposed formula, following the agreed run rule."""
    from .operator_features import extract

    rows = extract(book)
    found = {}
    for keys, label, p in operators.averaged(rows, net).values():
        if operators.flagged(p, label, cut):
            op = OPS[int(np.argmax(p))]
            found.update({k: rows[k].suggest(op) for k in keys})
    return rows, found


def _base(path):
    net, cut, mode = pipeline.load_auditor(path)

    def flagged(book):
        rows = contrast.extract(book, extended=mode)
        keys = [k for k, row in rows.items() if row.supported]
        if not keys:
            return set()
        x = np.array([rows[k].values for k in keys], float)
        return {k for k, p in zip(keys, net.forward(x)[2], strict=True) if p >= cut}

    return flagged


_models = None


def _load_models(out, base_path):
    global _models
    _models = (*operators.load(out / "model.json"), _base(base_path))


def _stress(block):
    net, cut, base = _models
    case = block.case
    target = case.target
    changed = set(block.keys)
    views = dict(clean=case.clean, single=case.book, repeated=block.book)
    result = Counter(trials=1)
    for name, book in views.items():
        rows, op = flags(book, net, cut)
        b = base(book)
        union = set(op) | b
        result.update(
            {
                f"{name}_eligible": int(target in rows),
                f"{name}_in_run": int(any(target in k for k, _ in operators.runs(rows).values())),
                f"{name}_operator_target": int(target in op),
                f"{name}_base_target": int(target in b),
                f"{name}_union_target": int(target in union),
                f"{name}_operator_cells": len(op),
                f"{name}_operator_any": int(bool(op)),
                f"{name}_operator_changed": int(bool(set(op) & changed)),
                f"{name}_union_changed": int(bool(union & changed)),
                f"{name}_restored": int(op.get(target) == case.clean[target]),
            }
        )
    return case.kind, case.family, result


def evaluate(out, workers):
    if (out / "evaluation.json").exists():
        raise FileExistsError("Already evaluated")
    net, cut, frozen = frozen_model(out)
    data, meta = _load(out)
    if meta["data_sha256"] != frozen["data_sha256"]:
        raise ValueError("Collected rows changed after freezing")
    p = run_probabilities(net, data, "validation")
    again = outcomes(p, data["validation_run_label"], data["validation_run_layout"], cut)
    if any(again[k] != frozen["validation"][k] for k in again if k != "sample"):
        raise ValueError("Validation did not reproduce")
    p = run_probabilities(net, data, "test")
    test = outcomes(p, data["test_run_label"], data["test_run_layout"], cut)
    test["sample"] = _cell_accuracy(net, data, "test")
    test["curve"] = [
        outcomes(p, data["test_run_label"], data["test_run_layout"], c)
        for c in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
    ]
    blocks = list(block_faults.generate(STRESS_SEED))
    stress = dict(all=Counter(), by_kind={}, by_family={})
    with ProcessPoolExecutor(workers, initializer=_load_models, initargs=(out, BASE_MODEL)) as pool:
        for kind, family, counts in pool.map(_stress, blocks, chunksize=4):
            stress["all"].update(counts)
            stress["by_kind"].setdefault(kind, Counter()).update(counts)
            stress["by_family"].setdefault(family, Counter()).update(counts)
    from .operator_review import review

    examples = {}
    for path in (*EXAMPLES, engine.ASSETS / "Campus.xlsx"):
        book = pipeline.read_book(path)
        _, found = flags(book, net, cut)
        if set(review(book, net, cut)) != set(found):
            raise ValueError("The review module and this study apply different rules")
        examples[path.name] = {f"{s}!{a}": f for (s, a), f in sorted(found.items())}
    report = dict(
        frozen_model_sha256=frozen["model_sha256"],
        threshold=cut,
        base_model=str(BASE_MODEL).replace("\\", "/"),
        base_model_sha256=pretrain.digest(BASE_MODEL),
        test_layouts=test,
        stress=stress,
        examples=examples,
    )
    if frozen_model(out)[2] != frozen:
        raise ValueError("Checkpoint changed during evaluation")
    engine.dump(out / "evaluation.json", report)
    print(
        json.dumps(
            dict(
                test={k: test[k] for k in test if k not in ("curve", "by_stored")},
                stress=stress["all"],
            ),
            default=dict,
        )
    )


def sanitize(source, dest):
    """Copy an Excel export without the author's name or local save location."""
    with ZipFile(source) as src, ZipFile(dest, "x") as out:
        for entry in src.infolist():
            data = src.read(entry)
            if entry.filename == "xl/workbook.xml":
                data = re.sub(
                    rb"<mc:AlternateContent[^>]*><mc:Choice[^>]*><x15ac:absPath[^>]*/>"
                    rb"</mc:Choice></mc:AlternateContent>",
                    b"",
                    data,
                )
                if b"absPath" in data:
                    raise ValueError("Unexpected save location metadata")
            elif entry.filename == "docProps/core.xml":
                data = re.sub(rb"<cp:lastModifiedBy>[^<]*</cp:lastModifiedBy>", b"", data)
                data = re.sub(rb"<dc:creator>[^<]*</dc:creator>", b"", data)
            out.writestr(entry, data)
    with ZipFile(source) as src, ZipFile(dest) as out:
        for name in src.namelist():
            if name not in ("docProps/core.xml", "xl/workbook.xml") and src.read(name) != out.read(
                name
            ):
                raise ValueError(f"Changed workbook part {name}")


def package(out, dest):
    net, cut, frozen = frozen_model(out)
    evaluation = _read(out / "evaluation.json")
    if evaluation["frozen_model_sha256"] != frozen["model_sha256"]:
        raise ValueError("Evaluation is for a different model")
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "Miscell.xlsx").exists() or (dest / "model.json").exists():
        raise FileExistsError("Checkpoint exists")
    sanitize(out / "Miscell.xlsx", dest / "Miscell.xlsx")
    shutil.copyfile(out / "model.json", dest / "model.json")
    saved, _, _ = operators.read_workbook(dest / "Miscell.xlsx")
    np.testing.assert_array_equal(saved.w, net.w)
    np.testing.assert_array_equal(saved.v, net.v)
    collected = _read(out / "collect.json")
    selection = _read(out / "selection.json")
    del collected["layouts"]
    engine.dump(
        dest / "results.json",
        dict(
            model_sha256=pretrain.digest(dest / "model.json"),
            workbook_sha256=pretrain.digest(dest / "Miscell.xlsx"),
            collection=collected,
            selection=dict(
                chosen=selection["chosen"],
                criterion=selection["criterion"],
                recipes=[
                    dict(
                        recipe=t["recipe"],
                        seed=t["seed"],
                        swap_restored_by_layout=[e["swap_restored_by_layout"] for e in t["trace"]],
                    )
                    for t in selection["trials"]
                ],
            ),
            training=_read(out / "training.json"),
            frozen=frozen,
            evaluation=evaluation,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("task", choices=("collect", "select", "train", "evaluate", "package"))
    p.add_argument("--source", type=Path, default=Path("outputs/robust/clean-start"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dest", type=Path, default=Path("checkpoints/operator"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.task == "collect":
        collect(args.source, args.out, args.workers)
    elif args.task == "select":
        select(args.out, args.workers)
    elif args.task == "train":
        train(args.out)
    elif args.task == "evaluate":
        evaluate(args.out, args.workers)
    else:
        package(args.out, args.dest)
