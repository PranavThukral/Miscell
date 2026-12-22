"""Diagnose formula misses and the limits of copying a repair from the faulty workbook.

This runs after model evaluation. Corrected versions and human labels are used only for
counting. No rows, thresholds or model inputs are returned to training.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from miscell import engine, features, formulas
from tools.external_labels import read_external


def template(value, addr):
    if isinstance(value, str) and value.startswith("="):
        parsed = formulas.parse(value, *formulas.split_address(addr))
        if parsed.supported:
            return parsed.template
    return None


def diagnose(item):
    by_template = defaultdict(set)
    for k, value in item.book.items():
        t = template(value, k[1])
        if t is not None:
            by_template[t].add(k)
    rows = features.extract(item.book, keys=set(item.errors), extended=True)
    counts = Counter(books=1, labels=len(item.errors), local_prediction_matches=0, unscored=0)
    for key, kind in item.errors.items():
        if kind != "formula":
            continue
        counts["formula"] += 1
        row = rows.get(key)
        if not row or not row.supported or row.kind != "formula":
            counts["unscored"] += 1
            continue
        relation = {0: "no_mode", 1: "agrees", -1: "differs"}[row.get("mode_match")]
        counts[relation] += 1
        if relation == "agrees" and row.get("both_sides"):
            counts["agrees_both_sides"] += 1
    # Use the corrected address as the origin for its relative references. A relative
    # template match is an optimistic candidate, not proof of an equivalent repair.
    aligned = set()
    if item.corrected is not None:
        for incident in item.incidents:
            if len(incident.cells) == len(incident.fixed):
                aligned.update(zip(incident.cells, incident.fixed, strict=True))
    else:
        aligned.update((k, k) for k in item.fixes)
    for key, fixed in aligned:
        before = template(item.book.get(key), key[1])
        source = item.corrected if item.corrected is not None else item.fixes
        after = template(source.get(fixed), fixed[1])
        if after is None or before == after:
            continue
        counts["changed_to_supported_formula"] += 1
        donors = by_template[after] - {key}
        counts["donor_in_book"] += int(bool(donors))
        counts["donor_on_sheet"] += int(any(k[0] == key[0] for k in donors))
        counts["unmarked_donor"] += int(any(k not in item.errors for k in donors))
        row = rows.get(key)
        if row and template(row.expected, key[1]) == after:
            counts["local_prediction_matches"] += 1
    return counts


def run(external, out, workers):
    if out.exists():
        raise FileExistsError("Existing diagnostic")
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in ("enron-errors", "info1"):
            batch = read_external(name, external)
            counts = Counter()
            for row in pool.map(diagnose, batch.values()):
                counts.update(row)
            results[name] = dict(counts)
            print(name, results[name], flush=True)
    engine.dump(out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, default=Path("outputs/external"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.external, args.out, args.workers)
