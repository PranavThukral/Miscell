"""Continue the Excel network from its best checkpoint, mining training mistakes only."""

from collections import Counter
from pathlib import Path
from shutil import copyfile

import numpy as np

from . import benchmark, engine
from .features import EXTENDED_NAMES


def mine(train, replay, net, cut, seed, *, cap=48, replay_per_class=1536):
    """Keep a per-workbook quota. Mix errors with ordinary examples to retain coverage."""
    rng = np.random.default_rng(seed)
    pieces, labels = [], []
    stats = Counter()
    for book, scores in zip(train, benchmark.score(train, net), strict=True):
        for c in (0, 1):
            pool = np.flatnonzero(book.y == c)
            if not len(pool):
                continue
            count = min(len(pool), cap)
            wrong = pool[(scores[pool] >= cut) != c]
            # Half the slots prioritize hard cases. Shuffle exact ties within each workbook.
            errors = rng.permutation(wrong)
            order = np.argsort((1 if c else -1) * scores[errors], kind="stable")
            hard = errors[order[: (count + 1) // 2]]
            rest = rng.permutation(np.setdiff1d(pool, hard))[: count - len(hard)]
            chosen = np.concatenate([hard, rest])
            stats["misses" if c else "unmatched"] += len(wrong)
            stats["prioritized_misses" if c else "prioritized_unmatched"] += len(hard)
            stats["annotated_rows"] += len(chosen)
            pieces.append(book.x[chosen])
            labels.append(book.y[chosen])
    # Sample from the original mix as well. No predictions become training labels.
    x, y = replay
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == c))[:replay_per_class]
        stats["replay_rows"] += len(idx)
        pieces.append(x[idx])
        labels.append(y[idx])
    return np.vstack(pieces), np.concatenate(labels), dict(stats)


def refine(
    partial: Path,
    initial,
    first_log,
    train,
    val,
    replay,
    *,
    rounds,
    patience,
    floors,
    seed,
    feature_names=EXTENDED_NAMES,
):
    """Train on sampled feedback. A failed round never overwrites the incumbent."""
    if {b.layout for b in train} & {b.layout for b in val}:
        raise ValueError("Training and validation share a layout")
    folder = partial / "rounds"
    folder.mkdir()
    history = []
    incumbent = None
    best_key = None
    stale = 0
    for i in range(1, rounds + 1):
        path = folder / f"round-{i:02}.xlsx"
        if i == 1:
            net, log = initial, first_log
            copyfile(partial / "Miscell.xlsx", path)
            parent = None
            sampling = {}
        else:
            parent, base, cut = incumbent
            x, y, sampling = mine(train, replay, base, cut, seed + i)
            # Back off the learning rate after a rejection, changing the replay draw.
            rate = 0.06 / (1 + 0.25 * (i - 2) + stale)
            print(
                f"Excel round {i}, starting from {parent}, {len(y)} rows including replay",
                flush=True,
            )
            net, log = engine.train(
                x, y, feature_names, path, start_from=base, seed=seed + i, epochs=4, rate=rate
            )
        scores = benchmark.score(val, net)
        cut = benchmark.threshold(
            val, scores, min_precision=floors["precision"], min_recall=floors["recall"]
        )
        m = benchmark.report(val, scores, cut)
        allowed = all(m[k] is not None and m[k] >= v for k, v in floors.items())
        f05 = 1.25 * m["tp"] / (1.25 * m["tp"] + m["fp"] + 0.25 * m["fn"] or 1)
        key = (allowed, f05)
        accepted = best_key is None or key > best_key
        if accepted:
            incumbent = (i, net, cut)
            best_key = key
            stale = 0
        else:
            stale += 1
        engine.dump(path.with_suffix(".json"), net.export(feature_names, cut))
        history.append(
            dict(
                round=i,
                parent=parent,
                seed=seed if i == 1 else seed + i,
                training=log,
                sampling=sampling,
                threshold=cut,
                eligible=allowed,
                accepted=accepted,
                f05=f05,
                validation={
                    k: m[k]
                    for k in (
                        "tp",
                        "fp",
                        "fn",
                        "precision",
                        "recall",
                        "f1",
                        "books_hit",
                        "serious_hits",
                    )
                },
            )
        )
        print(
            f"Round {i}: validation P {m['precision']:.3f}, R {m['recall']:.3f}, "
            f"F0.5 {f05:.3f}, best round {incumbent[0]}",
            flush=True,
        )
        result = dict(
            chosen_round=incumbent[0],
            rounds=history,
            patience=patience,
            total_updates=sum(h["training"]["updates"] for h in history),
            excel_seconds=sum(h["training"]["seconds"] for h in history),
        )
        engine.dump(partial / "feedback.json", result)
        if stale >= patience:
            break
    if not best_key[0]:
        raise ValueError(
            f"No checkpoint met validation floors {floors}. See {partial / 'feedback.json'}"
        )
    winner, net, _ = incumbent
    copyfile(folder / f"round-{winner:02}.xlsx", partial / "Miscell.xlsx")
    return net, result
