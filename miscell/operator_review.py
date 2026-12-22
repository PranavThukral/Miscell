"""Optional second network. Does a copied run use the operator its surrounding context predicts?"""

from collections import Counter

from .operators import averaged, flagged


class Coverage:
    """Count what the deployed review actually saw. Labels never enter prediction."""

    def __init__(self, *, sheets=None, errors=None, base=()):
        self.sheets = sheets
        self.errors = None if errors is None else set(errors)
        self.base = set(base)
        self.counts = Counter(formulas=0, runs=0, cells=0, disagreements=0, confident_runs=0)
        if errors is not None:
            self.counts.update(
                labeled_formulas=0,
                labeled_in_run=0,
                labeled_missed_by_base_in_run=0,
                labeled_agree=0,
                labeled_disagree=0,
                labeled_disagree_below_cut=0,
            )

    def observe_formulas(self, rows):
        for key in rows:
            if self.sheets is None or key[0] in self.sheets:
                self.counts["formulas"] += 1
                if self.errors is not None and key in self.errors:
                    self.counts["labeled_formulas"] += 1

    def observe_run(self, members, disagrees, confident):
        # A copy group is always confined to a single sheet.
        if self.sheets is not None and members[0][0] not in self.sheets:
            return
        self.counts.update(
            runs=1, cells=len(members), disagreements=int(disagrees), confident_runs=int(confident)
        )
        if self.errors is not None:
            hits = self.errors.intersection(members)
            self.counts["labeled_in_run"] += len(hits)
            self.counts["labeled_missed_by_base_in_run"] += len(hits - self.base)
            self.counts["labeled_disagree" if disagrees else "labeled_agree"] += len(hits)
            if disagrees and not confident:
                self.counts["labeled_disagree_below_cut"] += len(hits)


def review(book, net, cut, *, coverage=None):
    """Flag every cell of a uniform run whose averaged prediction confidently names another operator."""
    from .operator_features import OPS, extract

    rows = extract(book)
    if coverage is not None:
        coverage.observe_formulas(rows)
    flags = {}
    for members, label, p in averaged(rows, net).values():
        winner = int(p.argmax())
        if coverage is not None:
            coverage.observe_run(members, winner != label, p[winner] >= cut)
        if not flagged(p, label, cut):
            continue
        observed, proposed = OPS[label], OPS[winner]
        for key in members:
            heading = rows[key].heading
            context = f"under the heading '{heading}'" if heading else "without a nearby heading"
            flags[key] = dict(
                score=float(p[winner]),
                observed_operator=observed,
                proposed_operator=proposed,
                proposed_formula=rows[key].suggest(proposed),
                heading=heading,
                run=len(members),
                probabilities={op: round(float(v), 4) for op, v in zip(OPS, p)},
                reason=(
                    f"All {len(members)} copied formulas {context} use {observed}. "
                    f"The operator network, averaged over the run, predicts {proposed} "
                    f"({p[winner]:.4f} ≥ {cut:.4f}). Check the whole run before editing."
                ),
            )
    return flags
