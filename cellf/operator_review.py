"""Optional second network. Does a copied run use the operator its surrounding context predicts?"""

from collections import defaultdict

import numpy as np

MINIMUM_RUN = 3


def review(book, net, cut):
    """Flag every cell of a uniform run whose averaged prediction confidently names another operator."""
    from .operator_features import OPS, extract

    rows = extract(book)
    runs = defaultdict(list)
    for key, obs in rows.items():
        if obs.group is not None:
            runs[obs.group].append(key)
    flags = {}
    for members in runs.values():
        labels = {rows[k].label for k in members}
        if len(members) < MINIMUM_RUN or len(labels) != 1:
            continue
        label = labels.pop()
        if label not in range(len(OPS)):
            continue
        x = np.array([rows[k].values for k in members], dtype=float)
        p = np.asarray(net.forward(x)[2], dtype=float).mean(axis=0)
        winner = int(p.argmax())
        if p[winner] < cut or winner == label:
            continue
        observed, proposed = OPS[label], OPS[winner]
        for key in sorted(members):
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
