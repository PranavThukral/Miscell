"""Measure cross-foot reconciliation on generated controls beside clean-101.

    python -m tools.study_reconcile --out outputs/reconcile

Each stress case has a clean book, one injected mistake and the same mistake filled
through its run (miscell.block_faults). Values come from the built-in evaluator on
these generated books only. Both seeds were printed after each of three revisions, so
both are development samples, not a holdout. Neither is the held-out stress seed 27461.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from miscell import block_faults, contrast, corpus, pipeline, reconcile

MODEL = Path("checkpoints/clean-101/model.json")
SEEDS = {"development_1": 50021, "development_2": 50022}


def values_of(book):
    ev = corpus._Evaluator(book)
    out = {}
    for key in book:
        v = corpus._try_value(ev, key)
        if v is not corpus._FAILED:
            out[key] = v
    return out


def clean101(model):
    net, cut, mode = pipeline.load_auditor(model)

    def flags(book):
        scores = pipeline.predict(contrast.extract(book, extended=mode), net)
        return {k for k, p in scores.items() if p is not None and p >= cut}

    return flags


def study(seed, attempts, flags101):
    n, cases = Counter(), []
    for block in block_faults.generate(seed, attempts):
        case = block.case
        bad = {"single": {case.target}, "repeated": set(block.keys)}
        views = {"clean": case.clean, "single": case.book, "repeated": block.book}
        base = flags101(case.clean)
        row = dict(family=case.family, kind=case.kind, silent=case.silent, run=len(block.keys))
        for name, book in views.items():
            got, held = reconcile.findings(book, values_of(book))
            mine = {f.key for f in got}
            theirs = flags101(book) - base if name != "clean" else base
            n[f"{name}_books"] += 1
            n[f"{name}_flags"] += len(mine)
            n[f"{name}_abstentions"] += len(held)
            n[f"{name}_flagged_books"] += bool(mine)
            if name == "clean":
                row["clean_flags"] = sorted(map(list, mine))
                continue
            hit, missed = bool(mine & bad[name]), not (theirs & bad[name])
            n[f"{name}_true_flags"] += len(mine & bad[name])
            n[f"{name}_hit"] += hit
            n[f"{name}_missed_by_clean101"] += missed
            n[f"{name}_missed_by_clean101:{case.kind}"] += missed
            n[f"{name}_missed_by_clean101_found"] += missed and hit
            n[f"{name}_union_hit"] += hit or not missed
            row[name] = dict(
                hit=hit,
                clean101=not missed,
                flags=sorted(map(list, mine)),
                wrong=sorted(map(list, mine - bad[name])),
                reasons=sorted({f.reason for f in got}),
            )
        n[f"family:{case.family}"] += 1
        n[f"found_repeated:{case.family}"] += row["repeated"]["hit"]
        cases.append(row)
    return n, cases


def summary(n):
    def pct(a, b):
        return round(100 * a / b, 1) if b else None

    out = {"clean_books_with_any_flag": pct(n["clean_flagged_books"], n["clean_books"])}
    for v in ("single", "repeated"):
        out[v] = dict(
            books=n[f"{v}_books"],
            precision=pct(n[f"{v}_true_flags"], n[f"{v}_flags"]),
            recall=pct(n[f"{v}_hit"], n[f"{v}_books"]),
            clean101_missed=n[f"{v}_missed_by_clean101"],
            recovered=n[f"{v}_missed_by_clean101_found"],
            recall_on_missed=pct(n[f"{v}_missed_by_clean101_found"], n[f"{v}_missed_by_clean101"]),
            union_recall=pct(n[f"{v}_union_hit"], n[f"{v}_books"]),
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("outputs/reconcile"))
    p.add_argument("--attempts", type=int, default=512)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    flags101 = clean101(MODEL)
    report = {}
    for split, seed in SEEDS.items():
        n, cases = study(seed, a.attempts, flags101)
        report[split] = dict(seed=seed, summary=summary(n), counts=dict(sorted(n.items())))
        (a.out / f"{split}-cases.json").write_text(json.dumps(cases, indent=1), encoding="utf-8")
    (a.out / "study.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v["summary"] for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()
