"""Deterministic scoring of single-fault localization trials.

Each ``Trial`` is one recalculated workbook copy: either a single-fault copy
(``target`` is the edited cell) or a clean original (``target is None`` and
``kind == "clean"``). ``scores`` maps ``(sheet, address)`` to a detector score
in ``[0, 1]``; ``None`` means the detector could not score that cell
(unsupported, unreadable or unknown).

Threshold policy
----------------
* A cell is *flagged* when its score is not ``None`` and ``score >= threshold``.
  ``None`` scores are never flagged and never count as detections.
* A fault trial is detected (TP) when its target is flagged. Otherwise it is a
  miss (FN), including when the target is absent from ``scores`` or ``None``.
* Every flagged cell that is not the target is a false positive (FP), in fault
  and clean trials alike.
* Top-k only credits flagged targets. Ties are broken fairly: a target tied
  with others receives the probability that a uniformly random ordering of the
  tie puts it within the first k, so ties give fractional hits.
* Thresholds must be finite and lie in ``[0, 1]``. Pick one with
  ``choose_threshold`` on validation trials, then lock it before test scoring.

Ratios with an empty denominator are ``None``. All results are JSON-safe.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable
from dataclasses import dataclass

Cell = tuple[str, str]

CLEAN = "clean"


@dataclass
class Trial:
    id: str
    family: str
    kind: str
    target: Cell | None
    scores: dict[Cell, float | None]


def evaluate(trials: Iterable[Trial], threshold: float) -> dict:
    """Score trials at a fixed threshold.

    Returns overall metrics, raw ``counts`` and the same metrics broken down
    ``by_kind`` (fault type) and ``by_family`` (layout family).
    """
    trials = _validated(trials)
    threshold = _validated_threshold(threshold)
    result = _metrics(trials, threshold)
    result["threshold"] = threshold
    result["by_kind"] = {
        kind: _metrics(group, threshold) for kind, group in _group(trials, "kind").items()
    }
    result["by_family"] = {
        family: _metrics(group, threshold)
        for family, group in _group(trials, "family").items()
    }
    return result


def choose_threshold(trials: Iterable[Trial], beta: float = 0.5) -> float:
    """Return the candidate threshold that maximizes cell-level F-beta.

    ``beta < 1`` favours precision (default F0.5). Candidates are the distinct
    observed scores, so every achievable flag set is considered. Ties prefer
    higher precision, then the higher (more conservative) threshold. If no
    threshold detects any target, returns ``1.0``. Runs in O(n log n) over the
    scored cells rather than re-evaluating every candidate.
    """
    trials = _validated(trials)
    if not (beta > 0 and math.isfinite(beta)):
        raise ValueError("beta must be a positive finite number")

    target_scores: list[float] = []
    other_scores: list[float] = []
    fault_trials = 0
    for trial in trials:
        target = _target(trial)
        if target is not None:
            fault_trials += 1
        for cell, score in trial.scores.items():
            if score is None:
                continue
            (target_scores if cell == target else other_scores).append(score)
    target_scores.sort()
    other_scores.sort()

    b2 = beta * beta
    best: tuple[float, float, float] | None = None
    for t in sorted(set(target_scores)):
        tp = len(target_scores) - bisect.bisect_left(target_scores, t)
        fp = len(other_scores) - bisect.bisect_left(other_scores, t)
        fn = fault_trials - tp
        f = (1 + b2) * tp / ((1 + b2) * tp + b2 * fn + fp)
        key = (f, tp / (tp + fp), t)
        if best is None or key > best:
            best = key
    return 1.0 if best is None else best[2]


def failures(trials: Iterable[Trial], threshold: float) -> list[dict]:
    """List misses, outranked targets and false positives for error analysis.

    Records are sorted by trial id. Within a trial the target record comes
    first, then false positives by descending score and cell. ``reason`` is
    ``unseen`` (target not scored at all), ``unsupported`` (score ``None``),
    ``below_threshold`` or, for flagged targets that are not certainly rank
    one, ``outranked``. ``rank`` is 1 + the number of strictly higher scores.
    """
    trials = _validated(trials)
    threshold = _validated_threshold(threshold)
    records: list[dict] = []
    for trial in sorted(trials, key=lambda t: t.id):
        target = _target(trial)
        flagged = _flagged(trial, threshold)
        base = {"trial_id": trial.id, "family": trial.family, "kind": trial.kind}
        if target is not None:
            score = trial.scores.get(target)
            reason = None
            if target not in trial.scores:
                reason = "unseen"
            elif score is None:
                reason = "unsupported"
            elif score < threshold:
                reason = "below_threshold"
            elif _topk_credit(trial, target, 1) < 1:
                reason = "outranked"
            if reason is not None:
                records.append({
                    **base,
                    "type": "miss" if reason != "outranked" else "outranked",
                    "reason": reason,
                    "sheet": target[0],
                    "address": target[1],
                    "score": score,
                    "rank": _rank(trial, score),
                    "top_flagged": [
                        {"sheet": c[0], "address": c[1], "score": s}
                        for c, s in flagged[:3]
                    ],
                })
        for cell, score in flagged:
            if cell == target:
                continue
            records.append({
                **base,
                "type": "false_positive",
                "reason": "clean_alarm" if target is None else "non_target",
                "sheet": cell[0],
                "address": cell[1],
                "score": score,
                "rank": _rank(trial, score),
                "target": None if target is None else list(target),
            })
    return records


def _metrics(trials: list[Trial], threshold: float) -> dict:
    fault = [t for t in trials if _target(t) is not None]
    clean = [t for t in trials if _target(t) is None]

    tp = fp = flagged_total = covered = clean_alarms = abstentions = ties = 0
    top1 = top5 = 0.0
    cells = scored_cells = 0
    for trial in trials:
        target = _target(trial)
        flagged = _flagged(trial, threshold)
        flagged_total += len(flagged)
        cells += len(trial.scores)
        scored_cells += sum(s is not None for s in trial.scores.values())
        hit = target is not None and any(cell == target for cell, _ in flagged)
        tp += hit
        fp += len(flagged) - hit
        if target is None:
            clean_alarms += bool(flagged)
            continue
        abstentions += not flagged
        if trial.scores.get(target) is not None:
            covered += 1
        if hit:
            top1 += _topk_credit(trial, target, 1)
            top5 += _topk_credit(trial, target, 5)
            ties += _tie_size(trial, target) > 1

    fn = len(fault) - tp
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, len(fault))
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "top1": _ratio(top1, len(fault)),
        "top5": _ratio(top5, len(fault)),
        "coverage": _ratio(covered, len(fault)),
        "clean_false_alarm_rate": _ratio(clean_alarms, len(clean)),
        "abstention_rate": _ratio(abstentions, len(fault)),
        "cell_coverage": _ratio(scored_cells, cells),
        "counts": {
            "trials": len(trials),
            "fault_trials": len(fault),
            "clean_trials": len(clean),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "flagged": flagged_total,
            "top1_hits": top1,
            "top5_hits": top5,
            "tied_targets": ties,
            "covered_targets": covered,
            "clean_alarms": clean_alarms,
            "abstentions": abstentions,
            "cells": cells,
            "scored_cells": scored_cells,
        },
    }


def _flagged(trial: Trial, threshold: float) -> list[tuple[Cell, float]]:
    """Flagged cells sorted by descending score, then cell, for determinism."""
    hits = [(c, s) for c, s in trial.scores.items() if s is not None and s >= threshold]
    return sorted(hits, key=lambda item: (-item[1], item[0]))


def _rank(trial: Trial, score: float | None) -> int | None:
    if score is None:
        return None
    return 1 + sum(s is not None and s > score for s in trial.scores.values())


def _tie_size(trial: Trial, target: Cell) -> int:
    score = trial.scores[target]
    return sum(s == score for s in trial.scores.values())


def _topk_credit(trial: Trial, target: Cell, k: int) -> float:
    """Probability the target lands in the top k under random tie-breaking."""
    score = trial.scores[target]
    higher = _rank(trial, score) - 1
    tied = _tie_size(trial, target)
    return min(1.0, max(0.0, (k - higher) / tied))


def _ratio(numerator: float, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _group(trials: list[Trial], attr: str) -> dict[str, list[Trial]]:
    groups: dict[str, list[Trial]] = {}
    for trial in trials:
        groups.setdefault(getattr(trial, attr), []).append(trial)
    return dict(sorted(groups.items()))


def _target(trial: Trial) -> Cell | None:
    return None if trial.target is None else tuple(trial.target)


def _validated_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be a number")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be finite and within [0, 1]")
    return float(threshold)


def _validated(trials: Iterable[Trial]) -> list[Trial]:
    trials = list(trials)
    seen: set[str] = set()
    for trial in trials:
        if not isinstance(trial, Trial):
            raise TypeError(f"expected Trial, got {type(trial).__name__}")
        if trial.id in seen:
            raise ValueError(f"duplicate trial id {trial.id!r}")
        seen.add(trial.id)
        if not isinstance(trial.kind, str) or not isinstance(trial.family, str):
            raise TypeError(f"trial {trial.id!r}: kind and family must be strings")
        target = _target(trial)
        if (target is None) != (trial.kind == CLEAN):
            raise ValueError(
                f"trial {trial.id!r}: target must be None exactly when kind is 'clean'"
            )
        if target is not None and not _is_cell(target):
            raise ValueError(f"trial {trial.id!r}: target must be (sheet, address)")
        for cell, score in trial.scores.items():
            if not _is_cell(cell):
                raise ValueError(f"trial {trial.id!r}: bad cell key {cell!r}")
            if score is None:
                continue
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise TypeError(f"trial {trial.id!r}: score for {cell} must be a number")
            if not (0.0 <= score <= 1.0):
                raise ValueError(f"trial {trial.id!r}: score for {cell} outside [0, 1]")
    return trials


def _is_cell(cell: object) -> bool:
    return (
        isinstance(cell, tuple)
        and len(cell) == 2
        and all(isinstance(part, str) for part in cell)
    )
