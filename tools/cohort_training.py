"""Create independent numeric tasks with systematic copied errors and propagated effects."""

import argparse
from pathlib import Path

import numpy as np

from miscell import cohort, engine, operator_study, pretrain
from miscell.formulas import col_letters

FAULTS = ("wrong_input", "operation", "omitted", "hardcode", "shift", "wrong_sign")


def example(seed, *, holdout=False):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(13, 44))
    x = np.linspace(0, 1, n)
    source = np.column_stack((x, 1 - x, 2 + np.sin(6 * x + seed), rng.uniform(0.5, 1.5, n)))
    choice = int(rng.integers(0, 6))
    kind = rng.choice(FAULTS)
    if holdout:
        # Different shape family, with an optional spike propagated through a clean graph.
        source[:, 2] = np.floor(x * 6) + 1
        source[:, 3] = 1 + np.cos(x * 3.5) ** 2

    def table(fault=None, *, spike=False, site=choice):
        offset = int(rng.integers(1, 5))
        start = int(rng.integers(3, 10))
        vals = source.copy()
        if spike or (not holdout and rng.random() < 0.12):
            vals[n // 2, 3] *= 3
        if rng.random() < 0.28:
            vals[:, 2] = 1 + 2 * x**2
        if rng.random() < 0.15:
            vals[:, 3] *= 2
        if rng.random() < 0.15:
            vals[:, 3] = np.round(vals[:, 3], 1)
        scale = float(rng.choice([1, 1, 1, 1, 1, 1, 10, 0.1]))
        book, cache = {}, {}
        ops = (
            [(0, 2, "*"), (1, 3, "+"), (2, 3, "*"), (4, 5, "+"), (7, 6, "-"), (8, 2, "*")]
            if not holdout
            else [(1, 2, "+"), (3, 0, "-"), (3, 2, "/"), (4, 5, "*"), (7, 6, "+"), (8, 1, "-")]
        )
        mark = 4 + site
        extra = int(rng.integers(0, 11)) if rng.random() < 0.4 else 10

        def letter(c):
            return col_letters(c + offset + int(c >= extra))

        for c in range(10):
            col = letter(c)
            parts = None
            if c >= 4:
                a, b, op = ops[c - 4]
                factor = scale if c == 4 else 1.0
                shift = 0
                if fault and c == mark:
                    if fault == "wrong_input":
                        a = next(i for i in (2, 3, 1, 0) if i not in (a, b))
                    if fault == "operation":
                        op = "-" if op != "-" else "+"
                    if fault == "omitted":
                        op = ""
                    if fault == "shift":
                        shift = 1
                    if fault == "wrong_sign":
                        factor *= -1.0
                lhs, rhs = vals[:, a], np.roll(vals[:, b], shift)
                if shift:
                    if op == "/":
                        lhs, rhs = np.roll(lhs, 1), vals[:, b]
                        lhs[0] = 0
                    else:
                        rhs[0] = 0
                res = {
                    "+": np.add,
                    "-": np.subtract,
                    "*": np.multiply,
                    "/": np.divide,
                    "": lambda left, right: left,
                }[op](lhs, rhs) * factor
                vals = np.column_stack([vals, res])
                if not (fault == "hardcode" and c == mark):
                    parts = letter(a), letter(b), op, shift, factor
            for i, v in enumerate(vals[:, c], start):
                k = ("Data", f"{col}{i}")
                cache[k] = float(v)
                if parts is None:
                    book[k] = float(v)
                else:
                    left, right, sign, step, fac = parts
                    tail = f"{sign}{right}{i - step * int(sign != '/')}" if sign else ""
                    book[k] = f"=({left}{i - step * int(sign == '/')}{tail})*{fac}"
        if extra < 10:
            for i, v in enumerate(vals[:, int(rng.integers(0, 4))], start):
                k = ("Data", f"{col_letters(extra + offset)}{i}")
                book[k] = cache[k] = float(v * 3.0)
        # Equally valid physical offsets, with no planted identifiers in the features.
        profile = cohort.Profile(book, cache)
        return profile, profile.index["Data", f"{letter(mark)}{start}"]

    # A peer can make an independent mistake anywhere in its calculations.
    peer_sites = np.random.default_rng([seed, 1]).integers(0, 6, 13)
    peers = [
        table(rng.choice(FAULTS) if rng.random() < 0.15 else None, site=int(site))[0]
        for site in peer_sites
    ]
    state = rng.bit_generator.state
    clean, _ = table(spike=holdout)
    if holdout:
        rng.bit_generator.state = state
    changed, mark = table(kind, spike=holdout)
    return peers, clean, changed, mark, str(kind)


def collect(count, *, base=12000, holdout=False):
    samples = []
    for seed in range(base, base + count):
        peers, clean, changed, mark, kind = example(seed, holdout=holdout)
        for obj, idx in ((clean, -1), (changed, mark)):
            for j, x in cohort.describe(obj, peers):
                samples.append(
                    (
                        seed,
                        kind if j == idx else ("clean" if idx < 0 else "other"),
                        cohort.vector(x),
                        j == idx,
                    )
                )
    return samples


def dataset(samples):
    return np.array([s[2] for s in samples], float), np.array([s[3] for s in samples], float)


def rehearse(samples, epochs, seed=17, rate=0.15):
    x, y = dataset(samples)
    rng = np.random.default_rng(seed)
    batches = engine.make_batches(x, y, 32, rng)
    net = engine.initial(x.shape[1], 12, rng)
    for _ in range(epochs):
        for i in rng.permutation(len(batches)):
            net.step(*batches[i], rate)
    return net


def train(out, count, epochs):
    out.mkdir(exist_ok=False, parents=True)
    samples = collect(count)
    x, y = dataset(samples)
    net, stats = engine.train(x, y, cohort.FEATURES, out / "raw.xlsx", epochs=epochs)
    operator_study.sanitize(out / "raw.xlsx", out / "Miscell.xlsx")
    engine.dump(
        out / "training.json",
        dict(training=stats, families=count, workbook_sha256=pretrain.digest(out / "Miscell.xlsx")),
    )
    engine.dump(out / "weights.json", net.export(cohort.FEATURES, 0.5))
    return net


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=192)
    p.add_argument("--epochs", type=int, default=6)
    args = p.parse_args()
    train(args.out, args.count, args.epochs)
