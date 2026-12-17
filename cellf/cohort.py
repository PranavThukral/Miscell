"""Compare long numeric series in independently authored solutions of the same task.

Reads stored results. Never opens workbooks in a spreadsheet application.
"""

import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from . import formulas

MIN_ROWS = 12
MIN_PEERS = 3
FEATURES = (
    "shape_frequency",
    "value_frequency",
    "shape_majority",
    "value_majority",
    "column_agrees",
    "mean_gap",
    "peak_gap",
    "novel_source_shape",
    "novel_source_value",
    "novel_constant",
    "source_count",
    "constant_count",
    "formula_fraction",
    "formula_peers",
    "typed_instead",
    "varying",
    "shape_rare",
    "similarity",
    "scale_gap",
    "weak_anchor",
)


def vector(x):
    return (
        x["shape"] / x["peers"],
        x["exact"] / x["peers"],
        x["votes"] / x["align"],
        x["exact_votes"] / x["align"],
        float(x["typical"]),
        min(1.0, x["delta"] * 10),
        min(1.0, x["peak"] * 2),
        float(x["rare_shape"] > 0),
        float(x["rare_value"] > 0),
        float(x["rare_scalar"] > 0),
        min(x["upstream"] / 4.0, 1),
        min(x["scalars"] / 4.0, 1),
        x["fraction"],
        x["peers_calculated"] / x["votes"],
        float(x["fraction"] == 0 and x["peers_calculated"] >= 0.8 * x["votes"]),
        float(x["varying"]),
        float(x["shape"] < 2),
        x["similarity"],
        min(1.0, abs(math.log(max(1e-16, x["scale"]))) / 3.0),
        1 - x["align"] / x["peers"],
    )


def _formula(value):
    return isinstance(value, str) and value.startswith("=")


def _signature(book):
    # Formula/data clones count once even when a file name or sheet name changes.
    sheets = defaultdict(list)
    for (sheet, addr), value in book.items():
        if type(value) is float and value.is_integer():
            value = int(value)
        sheets[sheet].append((addr, value))
    digests = []
    for cells in sheets.values():
        hasher = hashlib.sha256()
        for cell in sorted(cells):
            hasher.update(repr(cell).encode())
            hasher.update(b"\0")
        digests.append(hasher.digest())
    return hashlib.sha256(b"".join(sorted(digests))).hexdigest()


@dataclass
class Series:
    sheet: str
    row: int
    col: int
    keys: tuple
    vector: np.ndarray
    scale: float
    shape: tuple
    exact: tuple
    fraction: float


class Profile:
    def __init__(self, book, numbers, names=None):
        self.book = book
        self.numbers = {
            k: v
            for k, v in numbers.items()
            if k in book and type(v) in (int, float) and math.isfinite(v)
        }
        self.signature = _signature(book)
        self.sheets = {s.casefold(): s for s, _ in book}
        self.names = {name.casefold(): ref for name, ref in (names or {}).items()}
        self.columns = []
        self.index = {}
        self._patterns = {}
        self.blocks = defaultdict(list)
        self.scalars = set()
        groups = defaultdict(list)
        for (s, k), v in self.numbers.items():
            r, c = formulas.split_address(k)
            groups[s, c].append((r, (s, k), v))
        for (s, c), cells in sorted(groups.items()):
            cells.sort()
            start = 0
            for i in range(1, len(cells) + 1):
                if i == len(cells) or cells[i][0] != cells[i - 1][0] + 1:
                    if i - start >= MIN_ROWS:
                        self._column(s, c, cells[start:i])
                    start = i
        self.scalars = {
            format(float(v), ".6g") for k, v in self.numbers.items() if k not in self.index
        }

    def _column(self, s, c, items):
        keys = tuple(k for _, k, _ in items)
        values = np.array([v for _, _, v in items], float)
        scale = float(np.max(np.abs(values))) or 1.0
        vector = values / scale
        shape = tuple(np.rint(vector * 10000).astype(int))
        exact = (shape, format(scale, ".6g"))
        fraction = sum(_formula(self.book.get(k)) for k in keys) / len(keys)
        series = Series(s, items[0][0], c, keys, vector, scale, shape, exact, fraction)
        for k in keys:
            self.index[k] = len(self.columns)
        self.blocks[s, series.row, len(keys)].append(len(self.columns))
        self.columns.append(series)

    def pattern(self, col):
        """Whole-run expression shape, independent of units and absolute position."""
        if col.keys[0] in self._patterns:
            return self._patterns[col.keys[0]]
        result = self._pattern(col)
        self._patterns[col.keys[0]] = result
        return result

    def _pattern(self, col):
        if col.fraction == 0:
            return ("literal",)
        if col.fraction < 0.95:
            return None
        template = None
        for key in col.keys:
            value = self.book.get(key)
            if not _formula(value):
                return None
            location = formulas.split_address(key[1])
            parsed = formulas.parse(value, *location)
            if not parsed.supported or not parsed.refs:
                return None
            # A numeric constant alone changing does not establish an error.
            expr = tuple(
                ("ref", token.ref.relative(*location))
                if token.ref
                else (token.kind, "" if token.kind == "num" else token.value)
                for token in parsed.items
            )
            if template is not None and template != expr:
                return None
            template = expr
        return template

    def sources(self, j):
        series = self.columns[j]
        runs, constants = set(), set()
        # Use several formula positions so an opening balance cannot dominate.
        for f in (0.1, 0.33, 0.5, 0.66, 0.9):
            key = series.keys[int(f * len(series.keys))]
            expr = self.book.get(key)
            if not _formula(expr):
                continue
            parsed = formulas.parse(expr, *formulas.split_address(key[1]))
            refs = list(parsed.refs)
            for tok in parsed.items:
                if tok.kind == "name" and tok.value.casefold() in self.names:
                    ref, _ = formulas.parse_ref(self.names[tok.value.casefold()])
                    if ref:
                        refs.append(ref)
            for ref in refs:
                if ref.area > 256:
                    continue
                sheet = self.sheets.get((ref.sheet or series.sheet).casefold())
                if not sheet:
                    continue
                for r in range(ref.r1, ref.r2 + 1):
                    for c in range(ref.c1, ref.c2 + 1):
                        k = (sheet, formulas.address(r, c))
                        if k in self.index:
                            if self.index[k] != j:
                                runs.add(self.index[k])
                        elif k in self.numbers:
                            constants.add(k)
        return runs, constants


def unique(target, peers):
    # There is no reliable way to tell which saved result is fresh. Discard
    # the whole group of clones on conflicting caches, regardless of file order.
    seen = {target.signature: None}
    for p in peers:
        previous = seen.setdefault(p.signature, p)
        if (
            previous is not None
            and previous is not p
            and (previous.numbers != p.numbers or previous.names != p.names)
        ):
            seen[p.signature] = None
    yield from (p for p in seen.values() if p is not None)


def _template_votes(target, cols, matches):
    """Require a common footprint. Never vote on a gap introduced by an extra column."""
    own = [target.pattern(col) for col in cols]
    votes = [Counter() for _ in own]
    offsets = [col.col - cols[0].col for col in cols]
    for peer, _, group in matches:
        if [col.col - group[0].col for col in group] != offsets:
            continue
        other = [peer.pattern(col) for col in group]
        # While checking a column, use only *other* calculations as anchors.
        # Three repetitions of the same expression still count as one anchor.
        common = Counter(a for a, b in zip(own, other) if a and a == b and a != ("literal",))
        if len(common) < 3:
            continue
        mismatches = sum(bool(a.fraction) != bool(b.fraction) for a, b in zip(cols, group))
        for i, (a, b) in enumerate(zip(own, other)):
            if not a or not b or len(common) - int(a == b and common[a] == 1) < 3:
                continue
            if mismatches > int(bool(cols[i].fraction) != bool(group[i].fraction)):
                continue
            votes[i][b] += 1
    return [
        (
            sum(counts.values()),
            counts[a],
            max((v for k, v in counts.items() if k != a and k != ("literal",)), default=0),
        )
        for a, counts in zip(own, votes)
    ]


def describe(target, peers, *, templates=False):
    peers = sorted(unique(target, peers), key=lambda p: p.signature)
    for (s, r, n), indices in target.blocks.items():
        if len(indices) > 128:
            continue
        cols = [target.columns[i] for i in indices]
        exact = {c.exact for c in cols if len(set(c.shape)) >= 4}
        if len(exact) < 2:
            continue
        lookup = defaultdict(list)
        for a, c in enumerate(cols):
            if c.exact in exact:
                lookup[c.exact].append(a)
        matches = []
        for p in peers:
            best = None
            for (_, _, size), ids in p.blocks.items():
                if size != n or len(ids) > 128:
                    continue
                other = [p.columns[i] for i in ids]
                common = len(exact.intersection(c.exact for c in other))
                if common >= 2 and (not best or common > best[0]):
                    best = (common, other)
            if best:
                matches.append((p, *best))
        if len(matches) < MIN_PEERS:
            continue
        # Retain close matches to the whole table. Three common profiles beat
        # a match on two standard progress/ratio columns shared by other scenarios.
        best_count = max(hits for _, hits, _ in matches)
        cutoff = min(best_count, max(3, math.ceil(best_count * 0.65)))
        closer = [row for row in matches if row[1] >= cutoff]
        if len(closer) >= MIN_PEERS:
            matches = closer
        p_shape, p_exact, scalars = Counter(), Counter(), Counter()
        for p, _, other in matches:
            p_shape.update(set(c.shape for c in other))
            p_exact.update(set(c.exact for c in other))
            scalars.update(p.scalars)
        patterns = _template_votes(target, cols, matches) if templates else None
        for pos, j in enumerate(indices):
            col = cols[pos]

            def neighbor_votes(other):
                # Offset slots by consensus of flanking anchors, allowing gaps.
                # A unique exact run across an insertion already has a counterpart.
                if len(other) != len(cols) and len(lookup.get(col.exact, ())) == 1:
                    same = [c for c in other if c.exact == col.exact]
                    if len(same) == 1:
                        return same[0]
                votes = Counter()
                for b, alt in enumerate(other):
                    for a in lookup.get(alt.exact, ()):
                        if a == pos:
                            continue
                        i = b + pos - a
                        if 0 <= i < len(other):
                            votes[i] += 1 / (1 + abs(a - pos))
                if votes:
                    return other[votes.most_common(1)[0][0]]

            alternatives = [
                x for _, _, other in matches if (x := neighbor_votes(other)) is not None
            ]
            if not alternatives:
                continue
            mode, support = Counter(c.shape for c in alternatives).most_common(1)[0]
            typical = [c for c in alternatives if c.shape == mode]
            proposed = Counter(c.exact for c in typical).most_common(1)[0]
            expected = next(c for c in typical if c.exact == proposed[0])
            delta = np.abs(col.vector - expected.vector)
            scale = col.scale / expected.scale
            if not math.isfinite(scale) or scale <= 0:
                continue
            runs, constants = target.sources(j)
            template_votes = patterns[pos] if patterns else (0, 0, 0)
            yield (
                j,
                dict(
                    peers=len(matches),
                    template_peers=template_votes[0],
                    template_agree=template_votes[1],
                    template_alternative=template_votes[2],
                    varying=len(set(col.shape)) >= 4,
                    similarity=sum(common / len(exact) for _, common, _ in matches) / len(matches),
                    align=len(alternatives),
                    shape=p_shape[col.shape],
                    exact=p_exact[col.exact],
                    votes=support,
                    exact_votes=proposed[1],
                    typical=mode == col.shape,
                    delta=float(np.mean(delta)),
                    peak=float(delta.max()),
                    rare_shape=sum(p_shape[target.columns[k].shape] < 2 for k in runs),
                    rare_value=sum(p_exact[target.columns[k].exact] < 2 for k in runs),
                    rare_scalar=sum(
                        scalars[format(float(target.numbers[k]), ".6g")] < 2 for k in constants
                    ),
                    upstream=len(runs),
                    scalars=len(constants),
                    fraction=col.fraction,
                    peers_calculated=sum(c.fraction >= 0.9 for c in typical),
                    scale=scale,
                    inputs=runs,
                ),
            )


def rule(x, score, cut):
    """Abstain on ambiguous matches and on likely propagated disagreements."""
    if (
        x.get("template_alternative", 0) >= max(MIN_PEERS, 0.8 * x.get("template_peers", 0))
        and not x.get("template_agree")
        and (not x["fraction"] or not x["typical"])
    ):
        return "template"
    if not x["varying"] or x["votes"] < max(MIN_PEERS, 0.45 * x["align"]):
        return None
    if x["fraction"] == 0:
        if (
            x["typical"]
            and x["exact_votes"] >= MIN_PEERS
            and x["exact"] >= MIN_PEERS
            and x["peers_calculated"] >= 0.9 * x["votes"]
            and score >= cut
        ):
            return "typed"
        return None
    if x["fraction"] < 0.6 or x["rare_shape"] or x["exact"] >= 2:
        return None
    if x["typical"]:
        # A difference in scale can preserve an entire normalized curve.
        # Require direct evidence in other columns, and exempt decimal unit changes.
        log = abs(math.log10(max(1e-16, x["scale"])))
        if (
            x["exact_votes"] >= max(MIN_PEERS, 0.75 * x["align"])
            and x["upstream"]
            and not x["rare_value"]
            and not x["rare_scalar"]
            and abs(log - round(log)) > 0.025
        ):
            return "scale"
        return None
    if not x["rare_value"] and x["peak"] > 0.01 and score >= cut:
        return "shape"
    return None


def assess(target, peers, net, cut):
    evidence = dict(describe(target, peers, templates=True))
    if not evidence:
        return {}
    scores = net.forward(np.asarray([vector(x) for x in evidence.values()], float))[2]
    return {
        j: (x, float(score), rule(x, score, cut))
        for (j, x), score in zip(evidence.items(), scores, strict=True)
    }
