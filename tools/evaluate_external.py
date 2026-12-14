"""Score frozen Excel weights on independently reported faults. Unmarked cells are unknown."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cellf import augmented, benchmark, corpus, engine, improve, pipeline, pretrain, scale
from tools.compare_scale import verify_workbook


def measure(item, scores, cut, corrected=None):
    """Score every listed cell. Give a tie the worst possible position in its group."""
    import bisect

    def flagged(p):
        return p is not None and p >= cut

    ranked = sorted(p for p in scores.values() if p is not None)
    counts = Counter(
        books=1,
        scored=len(ranked),
        flags=sum(map(flagged, ranked)),
        labels=0,
        covered=0,
        hits=0,
        top5=0,
        flagged_top5=0,
        incidents=0,
        incidents_hit=0,
        aligned=0,
        paired_scored=0,
        paired_fault_only=0,
        paired_fixed_flag=0,
    )
    kinds = defaultdict(Counter)
    for key, kind in item.errors.items():
        p = scores.get(key)
        top = p is not None and len(ranked) - bisect.bisect_left(ranked, p) <= 5
        row = dict(
            labels=1,
            covered=int(p is not None),
            hits=int(flagged(p)),
            top5=int(top),
            flagged_top5=int(top and flagged(p)),
        )
        counts.update(row)
        kinds[kind].update(row)
    pairs = set()
    for incident in item.incidents:
        counts["incidents"] += 1
        counts["incidents_hit"] += int(any(flagged(scores.get(k)) for k in incident.cells))
        if corrected is not None and len(incident.fixed) == len(incident.cells):
            pairs.update(zip(incident.cells, incident.fixed, strict=True))
    for before, after in pairs:
        p, q = scores.get(before), corrected.get(after)
        counts["aligned"] += 1
        if p is None or q is None:
            continue
        counts["paired_scored"] += 1
        counts["paired_fault_only"] += int(flagged(p) and not flagged(q))
        counts["paired_fixed_flag"] += int(flagged(q))
    return item.group, counts, dict(kinds)


def summarize(rows):
    total = Counter()
    groups = defaultdict(Counter)
    kinds = defaultdict(Counter)
    for group, counts, by_kind in rows:
        total.update(counts)
        groups[group].update(counts)
        for key, value in by_kind.items():
            kinds[key].update(value)
    if not total["labels"]:
        raise ValueError("No labeled targets")
    recalls = [c["hits"] / c["labels"] for c in groups.values() if c["labels"]]
    return dict(
        **total,
        groups=len(groups),
        recall=total["hits"] / total["labels"],
        group_mean_recall=sum(recalls) / len(recalls),
        incident_recall=benchmark.ratio(total["incidents_hit"], total["incidents"]),
        by_kind={k: dict(**c, recall=c["hits"] / c["labels"]) for k, c in sorted(kinds.items())},
    )


def _score(job):
    item, net, cut, mode = job

    def score(book):
        return pipeline.predict(augmented.extract(book, extended=mode), net)

    corrected = score(item.corrected) if item.corrected is not None else None
    return measure(item, score(item.book), cut, corrected)


def check_external(items, provenance, benchmark_layouts):
    trained = {r["actual_layout"] for r in provenance["books"]}
    if any(r["source"].startswith("enron/") for r in provenance["books"]):
        raise ValueError("Enron source was used in training")
    excluded = set(provenance["external_exclusions"]["layouts"])
    for item in items:
        for book in (item.book, item.corrected):
            if book is None:
                continue
            layout = corpus.fingerprint(book)
            if layout not in excluded or layout in trained or layout in benchmark_layouts:
                raise ValueError("External layout absent from exclusions or present in training")


def run(folder, external, out, workers):
    from tools.external_labels import read_external

    if out.exists():
        raise FileExistsError("Use a fresh output path")
    model = folder / "model.json"
    frozen = json.loads((folder / "frozen.json").read_text())
    provenance = json.loads((folder / "provenance.json").read_text())
    overlap = pretrain.digest(external / "leakage.json")
    if (
        pretrain.digest(model) != frozen["model_sha256"]
        or pretrain.digest(folder / "provenance.json") != frozen["provenance_sha256"]
        or overlap != provenance["external_exclusions"]["leakage_sha256"]
        or not frozen.get("calibrated")
    ):
        raise ValueError("Unverified weights, source data or cutoff")
    verify_workbook(model)
    net, cut, mode = pipeline.load_auditor(model)
    if cut != frozen["threshold"] or improve.feature_code(mode) != frozen["feature_code"]:
        raise ValueError("Threshold or feature extraction changed")
    _, benchmark_layouts, _ = scale.locked_split(engine.ASSETS)
    result = dict(
        model_sha256=frozen["model_sha256"],
        threshold=cut,
        protocol="Known fault recall only. Unlisted cells and workbook versions may contain other errors.",
        corpora={},
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in ("enron-errors", "info1"):
            items = list(read_external(name, external).values())
            check_external(items, provenance, benchmark_layouts)
            jobs = ((i, net, cut, mode) for i in items)
            measured = list(pool.map(_score, jobs))
            row = summarize(measured)
            if name == "info1":
                by_semester = defaultdict(list)
                for entry in measured:
                    by_semester[entry[0].split("/")[1]].append(entry)
                row["by_semester"] = {k: summarize(v) for k, v in sorted(by_semester.items())}
            result["corpora"][name] = row
            print(
                name,
                {
                    k: row[k]
                    for k in (
                        "books",
                        "hits",
                        "labels",
                        "covered",
                        "incidents_hit",
                        "incidents",
                        "flags",
                    )
                },
                flush=True,
            )
    if (
        pretrain.digest(model) != result["model_sha256"]
        or improve.feature_code(mode) != frozen["feature_code"]
    ):
        raise ValueError("Model changed during scoring")
    engine.dump(out, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--external", type=Path, default=Path("outputs/external"))
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.run, args.external, args.out or args.run / "external.json", args.workers)
