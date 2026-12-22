"""A second network that predicts the operator of a simple formula from its context.

Excel trains it in assets/operator.xlsx. NumPy replays every update as a check.
Each input row describes one formula with its operator hidden. The softmax gives
one probability per operator in the order of operator_features.OPS.
"""

import json
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from . import engine

OPS = ("+", "-", "*", "/")
BATCH, HIDDEN, INPUTS = 32, 32, 128
PARAMETERS = HIDDEN * (INPUTS + 1) + len(OPS) * (HIDDEN + 1)
TEMPLATE = "operator.xlsx"
MINIMUM_RUN = 3


@dataclass
class Softmax:
    w: np.ndarray  # hidden units by (bias + inputs)
    v: np.ndarray  # operators by (bias + hidden units)

    def forward(self, x):
        hidden = np.tanh(x @ self.w[:, 1:].T + self.w[:, 0])
        logits = hidden @ self.v[:, 1:].T + self.v[:, 0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return hidden, logits, e / e.sum(axis=1, keepdims=True)

    def step(self, x, y, rate):
        """Independent reference for the formulas in the Gradients and Next worksheets."""
        h, logits, p = self.forward(x)
        top = logits.max(axis=1)
        loss = (
            np.log(np.exp(logits - top[:, None]).sum(axis=1)) + top - logits[np.arange(len(y)), y]
        )
        error = p - np.eye(len(OPS))[y]
        delta = (error @ self.v[:, 1:]) * (1 - h * h)
        self.v -= (rate / len(x)) * np.column_stack((error.sum(axis=0), error.T @ h))
        self.w -= (rate / len(x)) * np.column_stack((delta.sum(axis=0), delta.T @ x))
        return float(loss.mean())

    def copy(self):
        return Softmax(self.w.copy(), self.v.copy())

    def export(self, features, cut, **extra):
        return dict(
            version=1,
            kind="operator",
            operators=list(OPS),
            features=list(features),
            threshold=cut,
            hidden=self.w.tolist(),
            output=self.v.tolist(),
            **extra,
        )


def load(path):
    """Return the network and its frozen cutoff for the averaged run probability."""
    from .operator_features import NAMES
    from .operator_features import OPS as ORDER

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        data.get("kind") != "operator"
        or data.get("version") != 1
        or data.get("features") != list(NAMES)
        or tuple(data.get("operators", ())) != OPS
        or tuple(ORDER) != OPS
    ):
        raise ValueError("Model and operator feature schema differ")
    w, v = np.array(data["hidden"], float), np.array(data["output"], float)
    cut = float(data["threshold"])
    if (
        w.ndim != 2
        or w.shape[1] != len(NAMES) + 1
        or v.shape != (len(OPS), len(w) + 1)
        or not np.isfinite(w).all()
        or not np.isfinite(v).all()
        or not 1 / len(OPS) < cut <= 1
    ):
        raise ValueError("Invalid operator model")
    return Softmax(w, v), cut


def initial(width, h, rng):
    w = rng.normal(size=(h, width + 1)) / np.sqrt(width)
    v = rng.normal(size=(len(OPS), h + 1)) / np.sqrt(h)
    w[:, 0] = v[:, 0] = 0
    return Softmax(w, v)


def make_batches(y, n, rng, power=1.0):
    """Shuffled index batches. power 1 keeps natural shares, 0 gives each operator equal slots."""
    classes = [np.flatnonzero(y == k) for k in range(len(OPS))]
    present = [c for c in classes if len(c)]
    total = -(-len(y) // n) * n
    share = np.array([len(c) ** power for c in present], float)
    slots = np.floor(share / share.sum() * total).astype(int)
    slots[np.argsort(-share, kind="stable")[: total - slots.sum()]] += 1
    picks = [np.resize(rng.permutation(c), k) for c, k in zip(present, slots, strict=True)]
    return rng.permutation(np.concatenate(picks)).reshape(-1, n)


def plan(x, y, *, seed, epochs, power, start=None):
    rng = np.random.default_rng(seed)
    batches = make_batches(y, BATCH, rng, power)
    net = initial(x.shape[1], HIDDEN, rng) if start is None else start.copy()
    order = [rng.permutation(len(batches)).tolist() for _ in range(epochs)]
    return net, batches, order


def rehearse(x, y, *, seed, epochs, rate, power, start=None):
    """The exact NumPy run that train() checks Excel against, without Excel."""
    net, batches, order = plan(x, y, seed=seed, epochs=epochs, power=power, start=start)
    losses = [
        float(np.mean([net.step(x[batches[i]], y[batches[i]], rate) for i in ep])) for ep in order
    ]
    return net, losses


def _check(x, y, epochs, rate):
    if (
        x.shape != (len(y), INPUTS)
        or not np.isfinite(x).all()
        or not np.isin(y, range(len(OPS))).all()
    ):
        raise ValueError("Invalid operator training data")
    if not (1 <= epochs <= 1000 and 0 < rate <= 1):
        raise ValueError("Expected 1–1000 epochs and a learning rate in (0, 1]")


def read_workbook(path, epochs=1):
    """Weights, the live probabilities and the history saved by the Excel controller."""
    book = load_workbook(path, data_only=True, read_only=True)
    try:
        net = Softmax(
            engine.read_block(book, "Weights", 5, 2, HIDDEN, INPUTS + 1),
            engine.read_block(book, "Weights", HIDDEN + 8, 2, len(OPS), HIDDEN + 1),
        )
        live = engine.read_block(book, "Gradients", 5, 3, BATCH, len(OPS))
        history = engine.read_block(book, "Training", 11, 2, epochs, 4)
        return net, live, history
    finally:
        book.close()


def train(x, y, destination, *, seed=17, epochs=10, rate=0.1, power=1.0, start=None):
    """Run only the bundled template in Excel, or Calc if chosen. No corpus strings enter it."""
    y = np.asarray(y, dtype=int)
    _check(x, y, epochs, rate)
    net, batches, order = plan(x, y, seed=seed, epochs=epochs, power=power, start=start)
    reference = net.copy()
    with tempfile.TemporaryDirectory(prefix="miscell-") as tmp:
        work = Path(tmp)
        engine.dump(
            work / "job.json",
            dict(
                batch=BATCH,
                hidden=HIDDEN,
                width=INPUTS,
                inputs=INPUTS,
                outputs=HIDDEN,
                classes=len(OPS),
                rate=rate,
                epochs=epochs,
                order=order,
                chunks=len(batches),
                template=TEMPLATE,
            ),
        )
        with (work / "numeric.bin").open("wb") as stream:
            net.w.astype("<f8", copy=False).tofile(stream)
            net.v.astype("<f8", copy=False).tofile(stream)
            for b in batches:
                np.column_stack((y[b], np.ones(BATCH), x[b])).astype("<f8", copy=False).tofile(
                    stream
                )
        name = engine.controller(work)
        trained, live, history = read_workbook(work / "Miscell.xlsx", epochs)
        losses = [
            np.mean([reference.step(x[batches[i]], y[batches[i]], rate) for i in ep])
            for ep in order
        ]
        final = reference.forward(x[batches[order[-1][-1]]])[2]
        errors = {}
        for key, a, b in (
            ("hidden", trained.w, reference.w),
            ("output", trained.v, reference.v),
            ("loss", history[:, 1], losses),
            ("probabilities", live, final),
        ):
            errors[key] = float(np.max(np.abs(a - b)))
            if not np.isfinite(errors[key]) or errors[key] > 1e-6:
                raise ArithmeticError(f"Spreadsheet/NumPy divergence in {key}: {errors[key]}")
        shutil.copyfile(work / "Miscell.xlsx", destination)
    return trained, dict(
        engine=name,
        template=TEMPLATE,
        parameters=PARAMETERS,
        examples=len(y),
        by_operator=dict(zip(OPS, np.bincount(y, minlength=len(OPS)).tolist(), strict=True)),
        batch_size=BATCH,
        batches=len(batches),
        epochs=epochs,
        rate=rate,
        power=power,
        seed=seed,
        updates=int(history[-1, 2]),
        seconds=float(history[-1, 3]),
        loss=history[:, 1].tolist(),
        max_abs_difference=errors,
    )


def runs(rows):
    """Uniform runs of at least three formulas, keyed by group, with the observed operator."""
    members = defaultdict(list)
    for key, obs in rows.items():
        if obs.group is not None:
            members[obs.group].append(key)
    found = {}
    for group, keys in members.items():
        labels = {rows[k].label for k in keys}
        if len(keys) >= MINIMUM_RUN and len(labels) == 1 and labels <= set(range(len(OPS))):
            found[group] = (sorted(keys), labels.pop())
    return found


def averaged(rows, net):
    """Mean probability vector for each uniform run."""
    found = runs(rows)
    return {
        group: (
            keys,
            label,
            net.forward(np.array([rows[k].values for k in keys], float))[2].mean(0),
        )
        for group, (keys, label) in found.items()
    }


def flagged(p, label, cut):
    """The agreed rule: a confident winner that differs from every copy's operator."""
    winner = int(np.argmax(p))
    return p[winner] >= cut and winner != label
