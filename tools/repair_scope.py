"""What edits do aligned external corrections require? Post-evaluation counts only."""

import argparse
from collections import Counter
from pathlib import Path

from miscell import engine, formulas, operator_features, operators, pretrain
from tools.external_labels import read_external


def tokens(value, key):
    if not isinstance(value, str) or not value.startswith("="):
        return None
    pos = formulas.split_address(key[1])
    parsed = formulas.parse(value, *pos)
    if not parsed.supported:
        return ()
    return tuple(
        (t.kind, t.ref.relative(*pos) if t.ref is not None else t.value) for t in parsed.items
    )


def category(before, after):
    if before is None:
        return "insert_formula" if after is not None else "non_formula"
    if after is None:
        return "remove_formula"
    if not before or not after:
        return "unsupported"
    if before == after:
        return "same_template"
    if len(before) == len(after):
        changes = [(a, b) for a, b in zip(before, after) if a != b]
        if all(a[0] == b[0] == "ref" for a, b in changes):
            return "reference_only"
        if all(a[0] == b[0] == "num" for a, b in changes):
            return "literal_only"
        if all(
            a[0] == b[0] == "op" and a[1] in operators.OPS and b[1] in operators.OPS
            for a, b in changes
        ):
            return "arithmetic_operator_only"
        if all(a[0] == b[0] == "func" for a, b in changes):
            return "function_only"
    return "other_formula_edit"


def diagnose(item):
    rows = operator_features.extract(item.book)
    eligible = {k for members, _ in operators.runs(rows).values() for k in members}
    aligned = {}
    if item.corrected is None:
        aligned = {k: k for k in item.fixes}
        source = item.fixes
    else:
        source = item.corrected
        for inc in item.incidents:
            if len(inc.cells) == len(inc.fixed):
                for key, dest in zip(inc.cells, inc.fixed, strict=True):
                    if aligned.setdefault(key, dest) != dest:
                        aligned[key] = None  # ambiguous
    counts = Counter(
        books=1,
        labels=len(item.errors),
        aligned=0,
        in_scope=0,
        aligned_in_scope=0,
        possible_operator_repair=0,
        possible_in_scope=0,
    )
    for k in item.errors:
        counts["in_scope"] += int(k in eligible)
        dest = aligned.get(k)
        if dest is None:
            continue
        counts["aligned"] += 1
        before = tokens(item.book.get(k), k)
        after = tokens(source.get(dest), dest)
        kind = category(before, after)
        counts["edit_" + kind] += 1
        if k in eligible:
            counts["aligned_in_scope"] += 1
            counts["scope_" + kind] += 1
        if k in rows and after:
            obs = rows[k]
            if any(
                tokens(obs.suggest(op), k) == after
                for i, op in enumerate(operators.OPS)
                if i != obs.label
            ):
                counts["possible_operator_repair"] += 1
                counts["possible_in_scope"] += int(k in eligible)
    return counts


def summarize(items):
    total, books = Counter(), Counter()
    for item in items:
        counts = diagnose(item)
        total.update(counts)
        books.update(k for k, n in counts.items() if n and k.startswith("edit_"))
    return dict(cells=dict(total), books_per_edit=dict(books))


def run(external, out):
    if out.exists():
        raise FileExistsError("Choose a fresh output path")
    result = dict(
        method="Post-evaluation. Aligned labeled cells only. Each tokenized formula is relative to "
        "its own location. Scope requires a uniform simple arithmetic run of at least three. "
        "A possible repair means at least one alternative operator exactly matches the "
        "corrected template. This does not establish semantic equivalence or model accuracy.",
        input_sha256={
            name: pretrain.digest(external / name) for name in ("labels.jsonl", "incidents.jsonl")
        },
        corpora={
            name: summarize(read_external(name, external).values())
            for name in ("enron-errors", "info1")
        },
    )
    engine.dump(out, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, default=Path("outputs/external"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.external, args.out)["corpora"])
