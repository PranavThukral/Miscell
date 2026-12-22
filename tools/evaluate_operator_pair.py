"""Compare the frozen detector alone and together with the operator network on real labels.

    python -m tools.evaluate_operator_pair --out outputs/operator-pair.json

Both models are loaded from their checkpoints and only scored. The 14 locked test books
count annotated sheets only, so precision is defined there. Enron Errors and Info1 list
some faulty cells and leave the rest unknown, so they report known cell and incident
recall only. The combined detector flags the union of both models' cells. Saves aggregate
counts, metrics and hashes. No workbook names, addresses or contents.
"""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from miscell import benchmark, contrast, corpus, engine, pipeline, pretrain, scale
from miscell.benchmark_data import read_labeled
from tools.evaluate_external import check_external

VARIANTS = ("base", "operator", "union")
ZHANG_KINDS = ("formula", "missing", "serious")
EXTERNAL = ("enron-errors", "info1")
PROTOCOL = (
    "Frozen weights and cutoffs, scored once. Union flags every cell either model flags. "
    "Zhang test: annotated sheets only. External corpora: listed cells and incidents only. "
    "Unlisted external cells and workbook versions may contain other errors."
)


def pair_counts(errors, base, extra, *, serious=(), incidents=()):
    """Count each detector alone and the union over the same labeled cells."""
    base, extra = set(base), set(extra)
    flags = dict(base=base, operator=extra, union=base | extra)
    labeled = set(errors)
    c = Counter(books=1, labels=len(labeled), incidents=len(incidents))
    kinds = defaultdict(set)
    for key, kind in errors.items():
        kinds[kind].add(key)
    if serious:
        kinds["serious"] = set(serious)
    for kind, keys in kinds.items():
        c[f"{kind}_labels"] = len(keys)
    for name, found in flags.items():
        hits = found & labeled
        c[f"{name}_flags"] += len(found)
        c[f"{name}_hits"] += len(hits)
        c[f"{name}_false"] += len(found - labeled)
        for kind, keys in kinds.items():
            c[f"{name}_{kind}_hits"] += len(found & keys)
        c[f"{name}_incidents_hit"] += sum(any(k in found for k in cells) for cells in incidents)
    only = extra - base
    c["overlap_flags"] = len(base & extra)
    c["operator_only_flags"] = len(only)
    c["operator_only_hits"] = len(only & labeled)
    c["operator_only_incidents"] = sum(
        any(k in extra for k in cells) and not any(k in base for k in cells) for cells in incidents
    )
    c["base_hits_lost"] = len((base & labeled) - flags["union"])
    c["books_with_operator_flags"] = int(bool(extra))
    c["books_with_added_hits"] = int(bool(only & labeled))
    c["books_with_added_false"] = int(bool(only - labeled))
    return c


def variant(c, name, *, precision):
    row = dict(
        flags=c[f"{name}_flags"],
        hits=c[f"{name}_hits"],
        recall=benchmark.ratio(c[f"{name}_hits"], c["labels"]),
        incidents_hit=c[f"{name}_incidents_hit"],
        incident_recall=benchmark.ratio(c[f"{name}_incidents_hit"], c["incidents"]),
    )
    if precision:
        tp, fp = c[f"{name}_hits"], c[f"{name}_false"]
        fn = c["labels"] - tp
        row.update(
            tp=tp,
            fp=fp,
            fn=fn,
            precision=benchmark.ratio(tp, tp + fp),
            f1=benchmark.ratio(2 * tp, 2 * tp + fp + fn),
        )
    else:
        # Flags outside the listed cells are not known to be false.
        row["unlisted_flags"] = c[f"{name}_false"]
    return row


def summarize(rows, *, precision, kinds=None):
    """Pool per-book counts. `rows` holds (group, Counter) pairs."""
    total = Counter()
    groups = defaultdict(Counter)
    for group, counts in rows:
        total.update(counts)
        groups[group].update(counts)
    if not total["labels"]:
        raise ValueError("No labeled targets")
    kinds = kinds or sorted(
        k.removesuffix("_labels") for k in total if k.endswith("_labels") and k != "labels"
    )
    result = dict(
        books=total["books"],
        groups=len(groups),
        labels=total["labels"],
        incidents=total["incidents"],
        **{name: variant(total, name, precision=precision) for name in VARIANTS},
        by_kind={
            kind: dict(
                labels=total[f"{kind}_labels"],
                **{name: total[f"{name}_{kind}_hits"] for name in VARIANTS},
            )
            for kind in kinds
        },
        increment=dict(
            operator_flags=total["operator_flags"],
            overlap_flags=total["overlap_flags"],
            operator_only_flags=total["operator_only_flags"],
            operator_only_hits=total["operator_only_hits"],
            operator_only_hit_rate=benchmark.ratio(
                total["operator_only_hits"], total["operator_only_flags"]
            ),
            operator_only_incidents=total["operator_only_incidents"],
            books_with_operator_flags=total["books_with_operator_flags"],
            books_with_added_hits=total["books_with_added_hits"],
            books_with_added_false=total["books_with_added_false"],
        ),
    )
    result["regression"] = regression(total, precision=precision)
    if "scope_runs" in total:
        result["operator_coverage"] = {
            key.removeprefix("scope_"): val
            for key, val in total.items()
            if key.startswith("scope_")
        }
    if precision:
        # Resample whole layouts, as in the recorded benchmark report.
        result["bootstrap_95"] = {
            name: benchmark.intervals([variant(g, name, precision=True) for g in groups.values()])
            for name in ("base", "union")
        }
    return result


def regression(c, *, precision):
    """The union cannot lose a base hit. Report anything that still got worse."""
    if c["base_hits_lost"]:
        raise ValueError("Union lost a base detector hit")
    added_false = c["union_false"] - c["base_false"]
    row = dict(
        base_hits_lost=0,
        added_flags=c["union_flags"] - c["base_flags"],
        added_unconfirmed_flags=added_false,
    )
    if precision:
        before = variant(c, "base", precision=True)
        after = variant(c, "union", precision=True)
        row.update(
            precision_change=_change(before["precision"], after["precision"]),
            f1_change=_change(before["f1"], after["f1"]),
            precision_fell=_fell(before["precision"], after["precision"]),
            f1_fell=_fell(before["f1"], after["f1"]),
        )
    return row


def _change(before, after):
    return None if before is None or after is None else after - before


def _fell(before, after):
    return before is not None and after is not None and after < before


def _flags(scores, cut):
    return {k for k, p in scores.items() if p is not None and p >= cut}


def _map(fn, jobs, workers):
    if workers <= 1:
        return list(map(fn, jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, jobs))


def _operator(item, base, op, cut, review, sheets=None):
    """Measure eligibility on the same calls and sheets that produce the actual flags."""
    from miscell.operator_review import Coverage

    scope = {}
    if review is None:
        coverage = Coverage(sheets=sheets, errors=item.errors, base=base)
        flags = _review()(item.book, op, cut, coverage=coverage)
        scope = {f"scope_{key}": value for key, value in coverage.counts.items()}
        scope["scope_books_with_runs"] = int(coverage.counts["runs"] > 0)
    else:
        flags = review(item.book, op, cut)
    return {k for k in flags if sheets is None or k[0] in sheets}, scope


def _zhang(job):
    """Same base path as the recorded test report. Operator flags count on annotated sheets."""
    b, scores, cut, op, op_cut, review = job
    base = {k for k, p in zip(b.keys, scores, strict=True) if p >= cut}
    extra, scope = _operator(b.item, base, op, op_cut, review, b.item.sheets)
    counts = pair_counts(b.item.errors, base, extra, serious=b.item.serious)
    counts.update(scope)
    counts["scored"] = len(b.keys)
    counts["unsupported"] = len(b.unsupported)
    counts["operator_flags_on_unscored"] = len(extra - set(b.keys))
    return b.layout, counts


def _external(job):
    """Same base path as tools.evaluate_external. Flags count across the whole workbook."""
    item, net, cut, mode, op, op_cut, review = job
    scores = pipeline.predict(contrast.extract(item.book, extended=mode), net)
    base = _flags(scores, cut)
    extra, scope = _operator(item, base, op, op_cut, review)
    counts = pair_counts(item.errors, base, extra, incidents=[inc.cells for inc in item.incidents])
    counts.update(scope)
    counts["scored"] = sum(p is not None for p in scores.values())
    return item.group, counts


def check_zhang(batch, provenance, test_layouts):
    """Neither network may have trained on a locked test layout."""
    trained = {r["actual_layout"] for r in provenance["books"]}
    trained |= {r["layout"] for r in provenance["books"]}
    if trained & set(test_layouts) or any(
        corpus.fingerprint(b.item.book) in trained for b in batch
    ):
        raise ValueError("A locked test layout appears in training")


def recorded_run(architecture, base_sha):
    """The archived results for this exact base checkpoint, if any."""
    for run in architecture.get("runs", {}).values():
        if run.get("model_sha256") == base_sha:
            return run
    return None


def reproduction(record, cut, zhang, external):
    """Base scores must match the archived report before the union means anything."""
    if record is None:
        return None
    test = record["benchmark"]
    expected = dict(threshold=test["threshold"], tp=test["tp"], fp=test["fp"], fn=test["fn"])
    got = dict(threshold=cut, **{k: zhang["base"][k] for k in ("tp", "fp", "fn")})
    for name, row in record.get("external", {}).items():
        if name in external:
            for key in ("hits", "labels", "incidents_hit", "flags"):
                expected[f"{name}/{key}"] = row[key]
                got[f"{name}/{key}"] = (
                    external[name][key] if key == "labels" else external[name]["base"][key]
                )
    if got != expected:
        raise ValueError(f"Base detector did not reproduce the archived results: {expected} {got}")
    return True


def frozen_operator(model, cut, provenance_sha):
    """Check the operator's frozen record if the training run saved one."""
    packaged = model.parent / "results.json"
    if packaged.exists():
        from miscell.operator_study import verify_package

        record = json.loads(packaged.read_text(encoding="utf-8"))
        verify_package(model.parent, record, provenance_sha, cut)
        if pretrain.digest(model) != record["model_sha256"]:
            raise ValueError("Operator weights differ from the packaged model")
        return pretrain.digest(packaged)
    path = model.parent / "frozen.json"
    if not path.exists():
        return None
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen.get("model_sha256", pretrain.digest(model)) != pretrain.digest(model):
        raise ValueError("Operator weights differ from the frozen record")
    if "threshold" in frozen and frozen["threshold"] != cut:
        raise ValueError("Operator cutoff differs from the frozen record")
    if frozen.get("provenance_sha256", provenance_sha) != provenance_sha:
        raise ValueError("Operator trained on different data than the provenance given")
    return pretrain.digest(path)


def _load_operator(path):
    from miscell.operators import load

    return load(path)


def _review():
    from miscell.operator_review import review

    return review


def run(
    out,
    *,
    base=Path("checkpoints/clean-101/model.json"),
    operator=Path("checkpoints/operator/model.json"),
    research=Path("outputs/research"),
    external=Path("outputs/external"),
    provenance=Path("outputs/robust/final/provenance.json"),
    operator_provenance=Path("outputs/robust/clean-start/provenance.json"),
    architecture=Path("checkpoints/architecture.json"),
    workers=4,
    load_operator=_load_operator,
    review=None,
):
    from tools.external_labels import read_external

    if out.exists():
        raise FileExistsError("Use a fresh output path")
    if not operator.exists():
        raise FileNotFoundError(
            f"No operator checkpoint at {operator}. Train and freeze it first, then run "
            f"python -m tools.evaluate_operator_pair --out {out} --operator-model {operator}"
        )
    hashes = dict(base=pretrain.digest(base), operator=pretrain.digest(operator))
    net, cut, mode = pipeline.load_auditor(base)
    op, op_cut = load_operator(operator)
    sources = {
        "provenance": provenance,
        "operator_provenance": operator_provenance,
        "zhang_archive": research / "zhang-pinned.zip",
        "external_labels": external / "labels.jsonl",
        "external_incidents": external / "incidents.jsonl",
        "external_leakage": external / "leakage.json",
    }
    digests = {k: pretrain.digest(p) for k, p in sources.items() if p.exists()}
    operator_frozen = frozen_operator(operator, op_cut, digests.get("operator_provenance"))
    provenances = [
        json.loads(p.read_text(encoding="utf-8")) for p in (provenance, operator_provenance)
    ]
    for p in provenances:
        if p["external_exclusions"]["leakage_sha256"] != digests.get("external_leakage"):
            raise ValueError("External exclusions were computed from a different leakage audit")
    split, locked, split_sha = scale.locked_split(research)

    books = read_labeled(research)
    batch = benchmark.prepare(books, split["test"], extended=mode)
    for p in provenances:
        check_zhang(batch, p, split["test"])
    scores = benchmark.score(batch, net)
    zhang_rows = [
        _zhang((b, s, cut, op, op_cut, review)) for b, s in zip(batch, scores, strict=True)
    ]
    zhang = summarize(zhang_rows, precision=True, kinds=ZHANG_KINDS)
    total = Counter()
    for _, c in zhang_rows:
        total.update(c)
    zhang.update(
        scored=total["scored"],
        unsupported=total["unsupported"],
        operator_flags_on_unscored=total["operator_flags_on_unscored"],
    )
    print("zhang-test", {n: zhang[n] for n in VARIANTS}, flush=True)

    corpora = {}
    for name in EXTERNAL:
        items = list(read_external(name, external).values())
        for p in provenances:
            check_external(items, p, locked)
        jobs = [(i, net, cut, mode, op, op_cut, review) for i in items]
        corpora[name] = summarize(_map(_external, jobs, workers), precision=False)
        print(name, {n: corpora[name][n] for n in VARIANTS}, flush=True)

    record = recorded_run(json.loads(architecture.read_text(encoding="utf-8")), hashes["base"])
    reproduced = reproduction(record, cut, zhang, corpora)
    if {k: pretrain.digest(p) for k, p in (("base", base), ("operator", operator))} != hashes:
        raise ValueError("A model changed during scoring")
    result = dict(
        protocol=PROTOCOL,
        base=dict(path=base.as_posix(), model_sha256=hashes["base"], threshold=cut),
        operator=dict(
            path=operator.as_posix(),
            model_sha256=hashes["operator"],
            threshold=op_cut,
            frozen_sha256=operator_frozen,
            frozen_record=(
                "results.json"
                if (operator.parent / "results.json").exists()
                else "frozen.json"
                if operator_frozen
                else None
            ),
        ),
        locked_split_sha256=split_sha,
        source_sha256=digests,
        base_reproduces_archive=reproduced,
        zhang_test=zhang,
        external=corpora,
    )
    engine.dump(out, result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("checkpoints/clean-101/model.json"))
    p.add_argument("--operator-model", type=Path, default=Path("checkpoints/operator/model.json"))
    p.add_argument("--research", type=Path, default=Path("outputs/research"))
    p.add_argument("--external", type=Path, default=Path("outputs/external"))
    p.add_argument("--provenance", type=Path, default=Path("outputs/robust/final/provenance.json"))
    p.add_argument(
        "--operator-provenance",
        type=Path,
        default=Path("outputs/robust/clean-start/provenance.json"),
    )
    p.add_argument("--architecture", type=Path, default=Path("checkpoints/architecture.json"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    return run(
        args.out,
        base=args.model,
        operator=args.operator_model,
        research=args.research,
        external=args.external,
        provenance=args.provenance,
        operator_provenance=args.operator_provenance,
        architecture=args.architecture,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
