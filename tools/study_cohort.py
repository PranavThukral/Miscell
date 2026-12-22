"""Development and one frozen confirmation for peer-assisted workbook review."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from miscell import cohort, contrast, engine, formulas, pipeline, pretrain
from tools import cohort_data, cohort_training, external_labels

PACKAGE = Path("checkpoints/cohort")
BASE = Path("checkpoints/clean-101/model.json")
FILES = [
    Path(m.__file__)
    for m in (
        cohort,
        cohort_data,
        cohort_training,
        external_labels,
        formulas,
        engine,
        contrast,
        pipeline,
    )
] + [
    Path(__file__),
    Path("tools/peer_cache.mjs"),
]


def hashes(folder):
    paths = {p.name: p for p in FILES}
    if len(paths) != len(FILES):
        raise ValueError("Study files must have distinct identifiers")
    paths["clean-101/model.json"] = BASE
    for name in ("model.json", "Miscell.xlsx", "training.json"):
        paths["cohort/" + name] = folder / name
    return {
        key: pretrain.digest(path)
        if path.suffix == ".xlsx"
        else hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for key, path in paths.items()
    }


def baseline(targets):
    net, cut, mode = pipeline.load_auditor(BASE)
    result = {}
    for group, data in targets:
        rows = contrast.extract(data[0], extended=mode)
        scores = pipeline.predict(rows, net)
        result[group] = {k for k, p in scores.items() if p is not None and p >= cut}
    return result


def counts(labels, blocks, flags):
    keys = set(labels)
    hits = len(keys & flags)
    return Counter(
        books=1,
        books_hit=int(hits > 0),
        labels=len(labels),
        hits=hits,
        unlisted=len(flags - keys),
        flags=len(flags),
        blocks=len(blocks),
        blocks_hit=sum(bool(set(b.cells) & flags) for b in blocks),
        author_recall=hits / len(labels) if labels else 0,
    )


def summary(c):
    metrics = dict(c)
    metrics.update(
        author_recall=c["author_recall"] / c["books"] if c["books"] else None,
        cell_recall=c["hits"] / c["labels"] if c["labels"] else None,
        confirmed_fraction=c["hits"] / c["flags"] if c["flags"] else None,
    )
    return metrics


def author_intervals(pairs, seed=17, draws=10000):
    """Resample target authors together with all their errors, keeping the peer pool fixed."""
    raw = np.asarray(pairs, dtype=float)
    rng = np.random.default_rng(seed)
    resampled = raw[rng.integers(len(raw), size=(draws, len(raw)))]
    labels, hits, flags, gain = resampled.sum(axis=1).T

    def bounds(a, b):
        ok = b > 0
        return np.quantile(a[ok] / b[ok], [0.025, 0.975]).tolist() if ok.any() else None

    return dict(
        unit="Authors conditional on fixed peer predictions. Draws with zero denominator excluded.",
        draws=draws,
        seed=seed,
        cell_recall=bounds(hits, labels),
        confirmed_fraction=bounds(hits, flags),
        draws_with_flags=int((flags > 0).sum()),
        author_recall_gain=bounds(gain, np.full(draws, len(raw))),
    )


def compare(net, cut, term, workers):
    raw, targets, items = cohort_data.inputs(term)
    peers = {k: cohort.Profile(*data) for k, data in raw.items()}
    splits = [list(targets.items())[w::workers] for w in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        base = {k: v for part in pool.map(baseline, splits) for k, v in part.items()}
    results = {
        k: Counter()
        for k in (
            "base",
            "peer",
            "union",
            "ungated_network",
            "gate_without_network",
            "without_templates",
        )
    }
    reasons = Counter()
    coverage = Counter()
    changes = []
    pairs = []
    for group, data in targets.items():
        item = items[group]
        p = cohort.Profile(*data)
        comparisons = [v for k, v in peers.items() if k != group]
        others = list(cohort.unique(p, comparisons))
        checks = cohort.assess(p, others, net, cut)
        covered = set()
        flags = set()
        unfiltered = set()
        gate = set()
        without_templates = set()
        for j, (x, score, reason) in checks.items():
            series = p.columns[j]
            keys = set(series.keys)
            covered.update(keys)
            if score >= cut:
                unfiltered.update(keys)
            if cohort.rule(x, 1.0, cut):
                gate.update(keys)
            if cohort.rule(dict(x, template_alternative=0), score, cut):
                without_templates.update(keys)
            if reason:
                flags.update(keys)
                reasons[reason + "_runs"] += 1
                reasons[reason + "_cells"] += len(keys)
                reasons[reason + "_hits"] += len(keys & item.errors.keys())
        coverage.update(
            books_with_comparisons=int(bool(checks)),
            aligned_series=len(checks),
            cells_in_aligned_series=len(covered),
            labels_in_aligned_series=len(covered & item.errors.keys()),
            excluded_duplicates=len(comparisons) - len(others),
        )
        changes.append(
            (len(flags & item.errors.keys()) - len(base[group] & item.errors.keys()))
            / len(item.errors)
        )
        pairs.append((len(item.errors), len(flags & item.errors.keys()), len(flags), changes[-1]))
        for name, found in (
            ("base", base[group]),
            ("peer", flags),
            ("union", flags | base[group]),
            ("ungated_network", unfiltered),
            ("gate_without_network", gate),
            ("without_templates", without_templates),
        ):
            results[name].update(counts(item.errors, item.incidents, found))
    result = {name: summary(c) for name, c in results.items()}
    peer = result["peer"]
    gain = peer["author_recall"] - result["base"]["author_recall"]
    result.update(
        coverage=dict(coverage),
        by_reason=dict(reasons),
        author_recall_gain=gain,
        authors_improved=sum(c > 0 for c in changes),
        authors_worse=sum(c < 0 for c in changes),
        bootstrap_95=author_intervals(pairs),
        passes_criteria=bool(
            peer["cell_recall"] >= 0.5 and gain >= 0.1 and (peer["confirmed_fraction"] or 0) >= 0.5
        ),
    )
    return result


def controls(net, cut, count=96, base=94000):
    totals = Counter()
    for seed in range(base, base + count):
        peers, clean, changed, mark, kind = cohort_training.example(seed, holdout=True)

        def calls(p):
            result = cohort.assess(p, peers, net, cut)
            return (
                {j for j, (_, _, why) in result.items() if why},
                {
                    j
                    for j, (x, score, _) in result.items()
                    if cohort.rule(dict(x, template_alternative=0), score, cut)
                },
                {j for j, (x, _, _) in result.items() if cohort.rule(x, 1.0, cut)},
            )

        clean_flags, no_tpl_clean, rules_clean = calls(clean)
        actual, no_tpl, rules = calls(changed)
        totals.update(
            pairs=1,
            clean_alarms=int(bool(clean_flags)),
            clean_series_flagged=len(clean_flags),
            changed_hits=int(mark in actual),
            new_hits=int(mark in actual and mark not in clean_flags),
            changed_other_flags=len(actual - {mark}),
            without_templates_clean_alarms=int(bool(no_tpl_clean)),
            without_templates_hits=int(mark in no_tpl),
            rules_only_clean_alarms=int(bool(rules_clean)),
            rules_only_hits=int(mark in rules),
        )
        totals[kind + "_examples"] += 1
        totals[kind + "_hits"] += int(mark in actual)
    return dict(totals)


def run(folder, out, confirm=False, workers=5):
    if out.exists() or workers < 1:
        raise ValueError("Use a fresh output path and at least one worker")
    stamp = hashes(folder)
    if confirm and json.loads((folder / "frozen.json").read_bytes())["sha256"] != stamp:
        raise ValueError("Study artifacts changed after selection")
    net, cut = engine.Network.load(folder / "model.json", cohort.FEATURES)
    saved = engine.saved_weights(folder / "Miscell.xlsx", net)
    for field in ("w", "v"):
        np.testing.assert_array_equal(getattr(net, field), getattr(saved, field))
    term = "WS1011" if confirm else "WS1314"
    result = dict(
        term=term,
        threshold=cut,
        sha256=stamp,
        description="One independently supplied task per semester. Results use peer workbooks and stored values. Unlisted flags have unknown status.",
        results=compare(net, cut, term, workers),
    )
    if confirm:
        result["matched_controls"] = controls(net, cut, count=512, base=150000)
    else:
        result["matched_controls"] = controls(net, cut)
    if stamp != hashes(folder):
        raise ValueError("Experiment changed during scoring")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8", newline="\n") as log:
        log.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(term, result["results"]["peer"], "gain", result["results"]["author_recall_gain"])
    print(
        "Coverage", result["results"]["coverage"], "criteria", result["results"]["passes_criteria"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=PACKAGE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    run(args.package, args.out, args.confirm, args.workers)
