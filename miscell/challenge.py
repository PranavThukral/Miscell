"""Challenge two frozen models with one injected fault in workbooks of never-trained layouts.

    python -m miscell.challenge --cache outputs/scale/cache --run outputs/scale/run --count 500 --workers 6

A manifest layout is reserved when int(layout, 16) % 10 == 0; training must exclude these before
it starts. Layouts that run/provenance.json trained on (by layout or actual_layout), books it
used (by id) and locked benchmark layouts are rejected. Each remaining layout, in a fixed hashed
order, gives at most one small workbook, so the first `count` cases do not depend on --workers.

The fault is chosen before any feature or score is computed: the first site and first mutant
that miscell.pairs picks for the book, whatever the models later see. Both models then score
every cell of the whole original and the whole mutated book. The original books are unlabelled,
so their flags are reported as flags, not as false positives. run/challenge.json holds counts,
scores, hashes and cell addresses only, never cell contents or sheet names.
"""

import argparse
import hashlib
import json
import os
import random
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from . import augmented, benchmark, corpus, engine, features, pairs, pipeline, scale
from .contrast import extract
from .corpus import fingerprint

SEED = scale.SEED
MIN_CELLS = 5
MAX_CELLS = 2500
TRIES = 3  # workbooks tried per layout before it counts as unusable
TOP = 5
RULE = "int(layout, 16) % 10 == 0"


def reserved(layout):
    try:
        return int(layout, 16) % 10 == 0
    except (TypeError, ValueError):
        return False


def _digest(text):
    return hashlib.sha256(f"{SEED}/challenge/{text}".encode()).hexdigest()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inject(book, seed):
    """One plausible single-cell fault: (key, kind, new value), or None without a usable site."""
    index = pairs._Book(book)
    if not index.formulas:
        return None
    rng = random.Random(seed)
    sites = index.sites(rng)
    if not sites:
        return None
    site = sites[0]
    kind, value = index.mutants(site, rng, set())[0]
    return site.key, kind, value


def rank(scores, key):
    """Position of key among scored cells, ties counted against it. None when unscored."""
    t = scores.get(key)
    if t is None:
        return None
    return sum(1 for v in scores.values() if v is not None and v >= t)


def score(book, mutated, key, models):
    rows, out = {}, {}
    for name, (net, cut, extended) in models.items():
        if extended not in rows:
            rows[extended] = (extract(book, extended=extended), extract(mutated, extended=extended))
        before, after = (pipeline.predict(r, net) for r in rows[extended])
        flags = [{k for k, v in s.items() if v is not None and v >= cut} for s in (before, after)]
        t0, t1 = before.get(key), after.get(key)
        out[name] = dict(
            target_original=t0,
            target_mutated=t1,
            detected=t1 is not None and t1 >= cut,
            flagged_original=key in flags[0],
            rank_original=rank(before, key),
            rank_mutated=rank(after, key),
            scored_original=sum(v is not None for v in before.values()),
            scored_mutated=sum(v is not None for v in after.values()),
            flags_original=len(flags[0]),
            flags_mutated=len(flags[1]),
            new_flags=len(flags[1] - flags[0] - {key}),
            cleared_flags=len(flags[0] - flags[1] - {key}),
        )
    return out


# --------------------------------------------------------------------------- worker processes

_ctx = None


def _init(cache, loader, models, trained, locked, limits):
    global _ctx
    _ctx = (Path(cache), loader, models, trained, locked, limits)


def _layout(members):
    """Worker: the first usable workbook of one layout as a case, plus why others failed."""
    cache, loader, models, trained, locked, (lo, hi) = _ctx
    skips = Counter()
    for attempt, record in enumerate(members, 1):
        try:
            book = loader(cache, record)
            if not lo <= len(book) <= hi:
                skips["size"] += 1
                continue
            actual = fingerprint(book)
            if actual in trained:
                skips["training_actual_layout"] += 1
                continue
            if actual in locked:
                skips["benchmark_actual_layout"] += 1
                continue
            fault = inject(book, int(_digest(record["id"])[:8], 16))
            if fault is None:
                skips["no_site"] += 1
                continue
            key, kind, value = fault
            mutated = dict(book)
            mutated[key] = value
            results = score(book, mutated, key, models)
        except ImportError:
            raise
        except Exception as e:
            skips[f"error: {type(e).__name__}"] += 1
            continue
        case = dict(
            id=record["id"],
            layout=record["layout"],
            actual_layout=actual,
            actual_reserved=reserved(actual),
            attempt=attempt,
            cells=len(book),
            formulas=sum(1 for v in book.values() if isinstance(v, str) and v[:1] == "="),
            address=key[1],
            kind=kind,
            becomes="formula" if isinstance(value, str) else "number",
            models=results,
        )
        return dict(case=case, skips=skips)
    return dict(case=None, skips=skips)


# --------------------------------------------------------------------------- summaries


def _median(xs):
    return statistics.median(xs) if xs else None


def _mean(xs):
    return statistics.fmean(xs) if xs else None


def summarize(cases, name):
    rows = [c["models"][name] for c in cases]
    n = len(rows)
    ranks = [r["rank_mutated"] for r in rows if r["rank_mutated"] is not None]
    pairs_ = [r for r in rows if None not in (r["target_original"], r["target_mutated"])]
    deltas = [r["target_mutated"] - r["target_original"] for r in pairs_]
    moved = [r["rank_original"] - r["rank_mutated"] for r in pairs_]
    detected = sum(r["detected"] for r in rows)
    flags, cells = sum(r["flags_original"] for r in rows), sum(r["scored_original"] for r in rows)
    return dict(
        cases=n,
        target_scored=len(ranks),
        detected=detected,
        detection_rate=benchmark.ratio(detected, n),
        detected_not_flagged_before=sum(r["detected"] and not r["flagged_original"] for r in rows),
        target_flagged_in_original=sum(r["flagged_original"] for r in rows),
        top1=sum(k == 1 for k in ranks),
        top5=sum(k <= TOP for k in ranks),
        top1_rate=benchmark.ratio(sum(k == 1 for k in ranks), n),
        top5_rate=benchmark.ratio(sum(k <= TOP for k in ranks), n),
        mean_reciprocal_rank=benchmark.ratio(sum(1 / k for k in ranks), n),
        median_rank=_median(ranks),
        score_rose=sum(d > 0 for d in deltas),
        score_fell=sum(d < 0 for d in deltas),
        score_unchanged=sum(d == 0 for d in deltas),
        mean_score_change=_mean(deltas),
        median_score_change=_median(deltas),
        rank_improved=sum(m > 0 for m in moved),
        rank_worsened=sum(m < 0 for m in moved),
        median_rank_gain=_median(moved),
        original_books_with_flags=sum(r["flags_original"] > 0 for r in rows),
        original_flags=flags,
        original_cells_scored=cells,
        original_flags_per_1000_cells=None if not cells else 1000 * flags / cells,
        mutated_new_flags_elsewhere=sum(r["new_flags"] for r in rows),
        mutated_cleared_flags_elsewhere=sum(r["cleared_flags"] for r in rows),
    )


def paired(cases, a, b):
    out = Counter()
    for c in cases:
        x, y = c["models"][a], c["models"][b]
        hits = [n for n, m in ((a, x), (b, y)) if m["detected"]]
        out["both_detected" if len(hits) == 2 else f"{hits[0]}_only" if hits else "neither"] += 1
        rx, ry = x["rank_mutated"], y["rank_mutated"]
        if rx is not None and ry is not None:
            out["same_rank" if rx == ry else f"{a if rx < ry else b}_ranks_higher"] += 1
    return {k: out[k] for k in sorted(out)}


# --------------------------------------------------------------------------- main process


def _model(path):
    net, cut, extended = pipeline.load_auditor(path)
    return (net, cut, extended), dict(
        path=str(path), sha256=_sha(path), threshold=cut, extended=extended
    )


def run(
    cache,
    run_dir,
    *,
    count=500,
    workers=1,
    baseline=Path("outputs/real/model.json"),
    research=Path("outputs/research"),
    out=None,
    min_cells=MIN_CELLS,
    max_cells=MAX_CELLS,
    exclude=None,
    loader=None,
):
    start = perf_counter()
    if loader is None:
        from .bulk import load_book as loader
    run_dir = Path(run_dir)
    out = Path(out) if out else run_dir / "challenge.json"
    if out.exists():
        raise FileExistsError(f"{out} already exists. Move it or choose --out.")
    if count < 1 or workers < 1 or not 1 <= min_cells <= max_cells:
        raise ValueError("count, workers and cell limits must be positive and ordered")
    model_path = run_dir / "model.json"
    frozen = run_dir / "frozen.json"
    if frozen.exists():
        expected = json.loads(frozen.read_text(encoding="utf-8"))["model_sha256"]
        if _sha(model_path) != expected:
            raise ValueError(f"{model_path} differs from the model frozen in {frozen}")
    trained_model, run_info = _model(model_path)
    prior_model, prior_info = _model(baseline)
    models = dict(run=trained_model, baseline=prior_model)
    extra_code = [augmented.__file__]
    for _, _, mode in models.values():
        extra_code.extend(module.__file__ for module in augmented.modules(mode))

    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    books = provenance["books"]
    seen_ids = {b["id"] for b in books}
    trained = frozenset(b[k] for b in books for k in ("layout", "actual_layout"))
    _, locked, split_sha = scale.locked_split(research)
    records, duplicates, manifest_sha = scale.read_manifest(cache)
    previous = set()
    if exclude is not None:
        prior = json.loads(Path(exclude).read_text(encoding="utf-8"))
        if prior["inputs"]["manifest_sha256"] != manifest_sha:
            raise ValueError("Prior challenge uses a different workbook manifest")
        for case in prior["cases"]:
            previous.update((case["layout"], case["actual_layout"]))
            seen_ids.add(case["id"])

    families, skipped, rejected = defaultdict(list), Counter(), Counter()
    reserved_layouts = {r["layout"] for r in records if reserved(r["layout"])}
    for layout in sorted(reserved_layouts):
        if layout in trained:
            rejected["training_layout"] += 1
        elif layout in locked:
            rejected["benchmark_layout"] += 1
        elif layout in previous:
            rejected["previous_challenge"] += 1
        else:
            families[layout] = []
    for r in records:
        if r["layout"] not in families:
            skipped[
                "unreserved_layout" if r["layout"] not in reserved_layouts else "rejected_layout"
            ] += 1
        elif r["id"] in seen_ids:
            skipped["training_id"] += 1
        elif r["formulas"] < 1:
            skipped["no_formulas"] += 1
        elif not min_cells <= r["cells"] <= max_cells:
            skipped["size"] += 1
        else:
            families[r["layout"]].append(r)
    empty = [k for k, v in families.items() if not v]
    rejected["no_small_workbook"] += len(empty)
    for k in empty:
        del families[k]
    queue = [
        sorted(families[k], key=lambda r: _digest(r["id"]))[:TRIES]
        for k in sorted(families, key=_digest)
    ]

    cases, attempts, chosen, examined, i = [], Counter(), set(), 0, 0
    args = (cache, loader, models, trained, locked | previous, (min_cells, max_cells))
    if workers > 1:
        pool = ProcessPoolExecutor(workers, initializer=_init, initargs=args)
    else:
        _init(*args)
        pool = nullcontext()
    with pool:
        while len(cases) < count and i < len(queue):
            need = count - len(cases)
            window = queue[i : i + max(8 * workers, need + need // 5)]
            i += len(window)
            print(f"Challenging {len(window)} layouts, {len(cases)}/{count} cases", flush=True)
            results = (
                pool.map(_layout, window, chunksize=2) if workers > 1 else map(_layout, window)
            )
            # Results past the count are dropped unread, so the window size changes nothing.
            for res in results:
                if len(cases) >= count:
                    continue
                examined += 1
                attempts.update(res["skips"])
                case = res["case"]
                if case is None:
                    attempts["layout_unusable"] += 1
                elif case["actual_layout"] in chosen:
                    attempts["duplicate_actual_layout"] += 1
                else:
                    chosen.add(case["actual_layout"])
                    cases.append(case)

    names = list(models)
    kinds = sorted({c["kind"] for c in cases})
    result = dict(
        seed=SEED,
        protocol=dict(
            reserve_rule=RULE,
            count=count,
            cells=[min_cells, max_cells],
            workbooks_tried_per_layout=TRIES,
            top=TOP,
            fault="first site and first mutant of miscell.pairs, fixed before features or scores",
            original_flags="original books are unlabelled: flags there are not known errors",
            rank="1 + other scored cells of the book scoring at least as high as the target",
        ),
        inputs=dict(
            manifest_sha256=manifest_sha,
            excluded_challenge_sha256=_sha(exclude) if exclude is not None else None,
            manifest_records=len(records),
            manifest_duplicates=duplicates,
            provenance_sha256=_sha(run_dir / "provenance.json"),
            provenance_books=len(books),
            training_books_in_reserved_layouts=sum(
                reserved(b["layout"]) or reserved(b["actual_layout"]) for b in books
            ),
            locked_split_sha256=split_sha,
            benchmark_layouts=len(locked),
            code={
                Path(f).name: _sha(f)[:16]
                for f in (
                    corpus.__file__,
                    features.__file__,
                    pairs.__file__,
                    pipeline.__file__,
                    scale.__file__,
                    *extra_code,
                    __file__,
                )
            },
        ),
        models=dict(run=run_info, baseline=prior_info),
        selection=dict(
            reserved_layouts=len(reserved_layouts),
            layouts_rejected=dict(rejected),
            records_skipped=dict(skipped),
            eligible_layouts=len(queue),
            layouts_examined=examined,
            workbook_skips=dict(sorted(attempts.items())),
            cases=len(cases),
            distinct_actual_layouts=len(chosen),
            actual_layout_unreserved=sum(not c["actual_reserved"] for c in cases),
            shortfall=len(cases) < count,
        ),
        results={n: summarize(cases, n) for n in names},
        paired=paired(cases, *names),
        by_kind={
            k: dict(
                cases=sum(c["kind"] == k for c in cases),
                **{n: summarize([c for c in cases if c["kind"] == k], n) for n in names},
            )
            for k in kinds
        },
        cases=cases,
        seconds=perf_counter() - start,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    engine.dump(tmp, result)
    os.replace(tmp, out)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m miscell.challenge", description=__doc__.strip().split("\n")[0]
    )
    p.add_argument("--cache", type=Path, required=True, help="folder with manifest.jsonl")
    p.add_argument("--run", type=Path, required=True, help="frozen miscell.scale output")
    p.add_argument("--count", type=int, default=500, help="distinct layouts to challenge")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--baseline", type=Path, default=Path("outputs/real/model.json"))
    p.add_argument("--research", type=Path, default=Path("outputs/research"))
    p.add_argument("--min-cells", type=int, default=MIN_CELLS)
    p.add_argument("--max-cells", type=int, default=MAX_CELLS)
    p.add_argument("--out", type=Path, help="default: RUN/challenge.json")
    p.add_argument("--exclude", type=Path, help="exclude all layouts from a prior challenge")
    a = p.parse_args(argv)
    try:
        r = run(
            a.cache,
            a.run,
            count=a.count,
            workers=a.workers,
            baseline=a.baseline,
            research=a.research,
            out=a.out,
            exclude=a.exclude,
            min_cells=a.min_cells,
            max_cells=a.max_cells,
        )
    except (OSError, ValueError, KeyError) as e:
        p.exit(1, f"miscell.challenge: {e}\n")
    s = r["selection"]
    print(
        f"{s['cases']} cases over {s['distinct_actual_layouts']} unseen layouts"
        + (f", SHORTFALL of {a.count}" if s["shortfall"] else "")
    )
    for name, m in r["results"].items():
        print(
            f"{name:8}  detected {m['detected']}/{m['cases']}, top{TOP} {m['top5']}, "
            f"MRR {m['mean_reciprocal_rank']}, original flags {m['original_flags']} "
            f"in {m['original_books_with_flags']} books"
        )
    print(f"paired {r['paired']}")


if __name__ == "__main__":
    main()
