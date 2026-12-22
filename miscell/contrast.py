"""One shared encoder with separate squared distances to two workbook neighborhoods."""

import json
from pathlib import Path

import numpy as np

from . import augmented, engine, neighborhoods

MODE = "contrast"
BASE = augmented.names(augmented.PATTERNS)
FEATURES = neighborhoods.names(BASE)


def names(extended):
    return FEATURES if extended == MODE else augmented.names(extended)


def extract(book, *, extended=False, keys=None):
    if extended != MODE:
        return augmented.extract(book, extended=extended, keys=keys)
    rows = augmented.extract(book, extended=augmented.PATTERNS)
    return neighborhoods.pack(book, rows, keys=keys)


class Contrast(engine.Network):
    """Weights have shape H x (P+1) and 3H+1. Each observation contains three P-vectors."""

    @classmethod
    def from_parent(cls, net):
        if len(net.v) != len(net.w) + 1:
            raise ValueError("Expected a cell-only parent")
        return cls(net.w.copy(), np.pad(net.v, (0, 2 * len(net.w))))

    def _compute(self, x):
        n = len(x)
        width = self.w.shape[1] - 1
        if x.shape != (n, 3 * width):
            raise ValueError("Expected three feature blocks")
        flat = x.reshape(n * 3, width)
        enc = np.tanh(flat @ self.w[:, 1:].T + self.w[:, 0]).reshape(n, 3, len(self.w))
        own = enc[:, 0, :]
        dp = own - enc[:, 1, :]
        dg = own - enc[:, 2, :]
        hidden = np.concatenate((own, dp * dp, dg * dg), axis=1)
        logits = hidden @ self.v[1:] + self.v[0]
        prob = 1 / (1 + np.exp(-np.clip(logits, -500, 500)))
        return (hidden, logits, prob), (flat, enc, dp, dg)

    def forward(self, x):
        return self._compute(x)[0]

    def step(self, x, y, rate):
        (h, logits, prob), (features, enc, dp, dg) = self._compute(x)
        error = prob - y
        own, peer, graph = self.v[1:].reshape(3, -1)
        bp = 2 * peer * dp
        bg = 2 * graph * dg
        gradient = np.stack((own + bp + bg, -bp, -bg), axis=1)
        delta = (gradient * error[:, None, None] * (1 - enc * enc)).reshape(3 * len(x), len(self.w))
        # The loss is averaged over target cells. All three paths update the same W.
        self.w -= (rate / len(x)) * np.column_stack((delta.sum(axis=0), delta.T @ features))
        self.v -= (rate / len(x)) * np.r_[error.sum(), error @ h]
        return float(np.mean(np.logaddexp(0, logits) - y * logits))

    def export(self, features, threshold):
        if tuple(features) != FEATURES:
            raise ValueError("Unexpected contrast input order")
        return dict(super().export(features, threshold), version=2, architecture=MODE)

    @classmethod
    def read(cls, model):
        d = json.loads(Path(model).read_text(encoding="utf-8"))
        w = np.asarray(d["hidden"], float)
        v = np.asarray(d["output"], float)
        t = float(d["threshold"])
        if (
            d.get("architecture") != MODE
            or d["features"] != list(FEATURES)
            or d["version"] != 2
            or w.shape != (32, len(BASE) + 1)
            or v.shape != (97,)
            or not np.isfinite(w).all()
            or not np.isfinite(v).all()
            or not 0 <= t <= 1
        ):
            raise ValueError("Invalid contrast model")
        return cls(w, v), t
