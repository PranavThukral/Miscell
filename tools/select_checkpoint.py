"""Verify Excel candidates on validation and freeze one choice before scoring real test labels."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from miscell import benchmark, diagnostics, engine, pipeline, scale
from miscell.benchmark_data import read_labeled
from tools.compare_scale import verify_provenance, verify_workbook


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(report):
    """Report sensitivity to the largest labeled book, chosen independently of scores."""
    by_book = report["by_book"]
    largest = max(sorted(by_book), key=lambda b: by_book[b]["labels"])
    subset = by_book[largest]
    return dict(
        scale._brief(report),
        formula_hits=report["formula_hits"],
        missing_hits=report["missing_hits"],
        serious_hits=report["serious_hits"],
        other_hits=report["tp"] - subset["tp"],
        other_labels=report["labels"] - subset["labels"],
    )


def objections(base, candidate):
    if base["labels"] != candidate["labels"] or base["other_labels"] != candidate["other_labels"]:
        raise ValueError("Different validation sets")
    failures = []
    if (candidate["precision"] or 0) < 0.90:
        failures.append("precision below 90%")
    for k in ("recall", "f05", "other_hits"):
        if candidate[k] <= base[k]:
            failures.append(k + " did not improve")
    for k in ("formula_hits", "missing_hits", "serious_hits"):
        if candidate[k] < base[k]:
            failures.append(k + " decreased")
    return failures


def select(books, groups, reference, candidates):
    batches = {}
    decisions = []
    baseline = None
    for folder in [reference, *candidates]:
        model = folder / "model.json"
        sha = _digest(model)
        frozen = _read(folder / "frozen.json")
        if sha != frozen["model_sha256"]:
            raise ValueError(f"Frozen weights changed in {folder}")
        verify_workbook(model)
        net, cut, mode = pipeline.load_auditor(model)
        if mode not in batches:
            batches[mode] = benchmark.prepare(books, groups, extended=mode)
        batch = batches[mode]
        summary = summarize(benchmark.report(batch, benchmark.score(batch, net), cut))
        if cut != frozen["threshold"] or any(
            summary.get(k) != v for k, v in frozen["validation"].items()
        ):
            raise ValueError(f"Frozen validation did not reproduce in {folder}")
        decision = dict(folder=str(folder), model_sha256=sha, validation=summary)
        if baseline is None:
            baseline = decision
        else:
            decision["objections"] = objections(baseline["validation"], summary)
            decisions.append(decision)
    passed = [d for d in decisions if not d["objections"]]
    winner = max(passed, key=lambda d: d["validation"]["f05"], default=None)
    return dict(reference=baseline, candidates=decisions, selected=winner)


def run(reference, candidates, research, out):
    if out.exists():
        raise FileExistsError("Use a fresh output folder")
    groups, _, split_sha = scale.locked_split(research)
    books = read_labeled(research)
    if pipeline.groups({k: b.book for k, b in books.items()}, scale.SEED) != groups:
        raise ValueError("Benchmark layout split changed")
    source = verify_provenance(reference, {"groups": groups}, allow_code_change=True)
    decision = select(books, groups["validation"], reference, candidates)
    expected = _read(reference / "frozen.json")["validation"]
    if any(decision["reference"]["validation"][k] != v for k, v in expected.items()):
        raise ValueError("Reference validation did not reproduce")
    out.mkdir(parents=True)
    engine.dump(out / "decision.json", decision)
    for d in decision["candidates"]:
        print(d["folder"], d["validation"], d["objections"])
    chosen = decision["selected"]
    if chosen is None:
        print("No improvement. Test scoring skipped.")
        return decision
    folder = Path(chosen["folder"])
    if _digest(folder / "provenance.json") != _digest(reference / "provenance.json"):
        raise ValueError("Selected checkpoint used different pretraining data")
    source = verify_provenance(folder, {"groups": groups}, allow_code_change=True)
    for name in ("model.json", "Miscell.xlsx"):
        shutil.copyfile(folder / name, out / name)
    shutil.copyfile(folder / "provenance.json", out / "provenance.json")
    if _digest(out / "model.json") != chosen["model_sha256"]:
        raise ValueError("Candidate changed after selection")
    verify_workbook(out / "model.json")
    frozen = dict(
        **chosen,
        reference_sha256=decision["reference"]["model_sha256"],
        threshold=chosen["validation"]["threshold"],
        split_sha256=split_sha,
        pretraining=source,
    )
    engine.dump(out / "frozen.json", frozen)
    net, cut, mode = pipeline.load_auditor(out / "model.json")
    batch = benchmark.prepare(books, groups["test"], extended=mode)
    scores = benchmark.score(batch, net)
    test = benchmark.report(batch, scores, cut)
    result = dict(frozen=frozen, test=test, quality=diagnostics.quality(test))
    engine.dump(out / "report.json", result)
    engine.dump(out / "test-failures.json", list(benchmark.discrepancies(batch, scores, cut)))
    pipeline.audit(engine.ASSETS / "Campus.xlsx", out / "model.json", out)
    print(result["quality"])
    return decision


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidates", type=Path, nargs="+")
    p.add_argument("--reference", type=Path, default=Path("outputs/scale/context-final"))
    p.add_argument("--research", type=Path, default=Path("outputs/research"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.reference, args.candidates, args.research, args.out)
