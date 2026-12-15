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
    item, net, cut, mode, direct, siblings = job
    rows = augmented.extract(item.book, extended=mode)
    scores = pipeline.predict(rows, net)
    fixed_rows = (
        augmented.extract(item.corrected, extended=mode) if item.corrected is not None else {}
    )
    corrected = pipeline.predict(fixed_rows, net) if fixed_rows else None
    if direct is not None and item.book != direct.book:
        raise ValueError("Info1 labels must refer to the same input workbook")
    result = measure(item, scores, cut, corrected)
    counts = result[1]
    if corrected is not None:
        pairs = {
            (k, f)
            for inc in item.incidents
            if len(inc.cells) == len(inc.fixed)
            for k, f in zip(inc.cells, inc.fixed, strict=True)
        }
        for key, fixed in pairs:
            if scores.get(key) is not None and corrected.get(fixed) is not None:
                counts["paired_identical_inputs"] += int(
                    rows[key].values == fixed_rows[fixed].values
                )
                counts["paired_score_fell"] += int(scores[key] > corrected[fixed])
    if siblings:
        # Use the actual other versions. Changing only one formula would lose context.
        for book, keys in siblings:
            other = augmented.extract(book, extended=mode)
            after = pipeline.predict(other, net)
            for key in keys:
                counts["aligned"] += 1
                if scores.get(key) is None or after.get(key) is None:
                    continue
                counts["paired_scored"] += 1
                counts["paired_identical_inputs"] += int(rows[key].values == other[key].values)
                counts["paired_score_fell"] += int(scores[key] > after[key])
                counts["paired_fault_only"] += int(scores[key] >= cut > after[key])
                counts["paired_fixed_flag"] += int(after[key] >= cut)
    return result, (measure(direct, scores, cut) if direct is not None else None)


def siblings_for(item, versions):
    """Different unmarked contents in another version are inferred fixes, not clean labels."""
    matches = defaultdict(list)
    for key, value in item.fixes.items():
        for name in item.attrs["versions"]:
            other = versions[name]
            if other.group != item.group:
                raise ValueError("Different student")
            if (
                other.book.get(key) == value
                and key not in other.errors
                and item.book.get(key) != value
            ):
                matches[name].append(key)
                break
        else:
            raise ValueError("Missing source for inferred fix")
    return [(versions[name].book, keys) for name, keys in matches.items()]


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
            # Also report the selected versions with their original labels alone.
            # Inherited labels assume that an unchanged cell still has the same fault.
            direct = read_external(name, external, merge=False) if name == "info1" else {}
            if direct:
                check_external(direct.values(), provenance, benchmark_layouts)
            jobs = (
                (
                    i,
                    net,
                    cut,
                    mode,
                    direct[i.attrs["kept_version"]] if direct else None,
                    siblings_for(i, direct) if direct else [],
                )
                for i in items
            )
            measured, original = zip(*pool.map(_score, jobs), strict=True)
            row = summarize(measured)
            if name == "info1":
                row["direct_labels_only"] = summarize(original)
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
