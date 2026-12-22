"""Pilot for a whole-block masked operator objective using only the pretraining layouts.

A formula with two A1 operands supplies the answer. Only words above the target
are visible as inputs. Exclude the entire workbook when collecting word votes.
Save aggregate counts only. Do not store the labels or vocabulary in Git.
"""

import argparse
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from miscell import bulk, engine, pretrain
from miscell.formulas import split_address
from miscell.generalize import _read

REF = r"\$?[A-Z]{1,3}\$?[1-9]\d{0,6}"
SIMPLE = re.compile(rf"=\s*\+?\s*{REF}\s*([-+*/])\s*{REF}\s*", re.I)
WORD = re.compile(r"[^\W\d_]{2,}")
OPS = ("+", "-", "*", "/")


def observations(book):
    """One observation per distinct heading and operator in this workbook."""
    columns = defaultdict(list)
    examples = []
    for (sheet, addr), value in book.items():
        if not isinstance(value, str):
            continue
        if value.startswith("="):
            match = SIMPLE.fullmatch(value)
            if match:
                row, col = split_address(addr)
                examples.append(((sheet, col), row, match[1]))
        elif 1 < len(value) <= 100:
            words = tuple(sorted(set(WORD.findall(value.casefold()))))
            if 0 < len(words) <= 8:
                row, col = split_address(addr)
                columns[sheet, col].append((row, words))
    for column in columns.values():
        column.sort()
    pairs = set()
    missing = 0
    for key, row, op in examples:
        col = columns.get(key, ())
        i = bisect_left(col, (row,)) - 1
        if i < 0 or row - col[i][0] > 256:
            missing += 1
        else:
            pairs.add((col[i][1], op))
    return sorted(pairs), len(examples), missing


def _read_book(job):
    cache, row = job
    return observations(bulk.load_book(cache, row))


def votes(pairs):
    """Allow at most one vote per word per layout. Ambiguous words abstain."""
    by_word = defaultdict(set)
    for words, op in pairs:
        for word in words:
            by_word[word].add(op)
    return {w: next(iter(ops)) for w, ops in by_word.items() if len(ops) == 1}


def trial(pairs_by_layout):
    total = Counter()
    tokens = defaultdict(Counter)
    for pairs in pairs_by_layout:
        total.update(op for _, op in pairs)
        for word, op in votes(pairs).items():
            tokens[word][op] += 1
    counts = Counter(layouts=len(pairs_by_layout), eligible=sum(total.values()))
    by_op = {op: Counter() for op in OPS}
    for pairs in pairs_by_layout:
        if not pairs:
            continue
        counts["layouts_with_heading"] += 1
        prior = total - Counter(op for _, op in pairs)
        if not prior:
            continue
        baseline = max(OPS, key=lambda op: prior[op])
        hidden = votes(pairs)
        any_answer = False
        for words, label in pairs:
            by_op[label]["eligible"] += 1
            proposals = set()
            for word in words:
                hist = tokens[word].copy()
                if word in hidden:
                    hist[hidden[word]] -= 1
                winner, n = hist.most_common(1)[0] if hist else (None, 0)
                if n >= 3 and n >= 0.75 * hist.total():
                    proposals.add(winner)
            if len(proposals) != 1:
                continue
            any_answer = True
            for row in (counts, by_op[label]):
                row.update(
                    answered=1,
                    correct=int(label in proposals),
                    prior_correct=int(label == baseline),
                )
        counts["layouts_answered"] += int(any_answer)
    return dict(counts=counts, by_op=by_op)


def run(folder, out, workers):
    if out.exists():
        raise FileExistsError("Existing diagnostic")
    path = folder / "provenance.json"
    sha = pretrain.digest(path)
    if sha != _read(folder / "frozen.json")["provenance_sha256"]:
        raise ValueError("Input provenance changed")
    info = _read(path)
    books = info["books"]
    if len({b["actual_layout"] for b in books}) != len(books) or info["annotated_rows"]:
        raise ValueError("Need one original workbook per unlabelled layout")
    manifest = Path(info["manifest"])
    if pretrain.digest(manifest) != info["manifest_sha256"]:
        raise ValueError("Manifest changed")
    jobs = ((manifest.parent, row) for row in books)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pairs, total, missing = zip(*pool.map(_read_book, jobs, chunksize=16), strict=True)
    result = dict(
        **trial(pairs),
        provenance_sha256=sha,
        simple_formulas=sum(total),
        without_heading=sum(missing),
        rule="Hold out a layout. Require three other layouts and 75% agreement per word. Abstain on conflicts.",
    )
    engine.dump(out, result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("outputs/robust/clean-start"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    run(args.source, args.out, args.workers)
