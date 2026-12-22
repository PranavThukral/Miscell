"""One MLP. Excel supplies the weights. NumPy replays the run as a numerical check."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ASSETS = Path(__file__).with_name("assets")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@dataclass
class Network:
    w: np.ndarray  # hidden units by (bias + features)
    v: np.ndarray  # bias + hidden units

    def forward(self, x):
        hidden = np.tanh(x @ self.w[:, 1:].T + self.w[:, 0])
        logits = hidden @ self.v[1:] + self.v[0]
        probs = 1 / (1 + np.exp(-np.clip(logits, -500, 500)))
        return hidden, logits, probs

    def step(self, x, y, rate):
        """Independent reference for the formulas in the Next worksheet."""
        h, logits, prob = self.forward(x)
        error = prob - y
        delta = error[:, None] * self.v[1:] * (1 - h * h)
        self.v -= (rate / len(x)) * np.r_[error.sum(), error @ h]
        self.w -= (rate / len(x)) * np.column_stack((delta.sum(axis=0), delta.T @ x))
        return float((np.logaddexp(0, logits) - y * logits).mean())

    def export(self, features, threshold):
        return dict(
            version=1,
            features=list(features),
            threshold=threshold,
            hidden=self.w.tolist(),
            output=self.v.tolist(),
        )

    @classmethod
    def load(cls, path, features, *, alternate=None):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if alternate is not None and data["features"] == list(alternate):
            features = alternate
        if data["version"] != 1 or data["features"] != list(features):
            raise ValueError("Model and feature schema differ")
        w, v = np.array(data["hidden"], float), np.array(data["output"], float)
        t = float(data["threshold"])
        if (
            w.ndim != 2
            or w.shape[1] != len(features) + 1
            or v.shape != (len(w) + 1,)
            or not np.isfinite(w).all()
            or not np.isfinite(v).all()
            or not 0 <= t <= 1
        ):
            raise ValueError("Invalid model parameters")
        return cls(w, v), t


def make_batches(x, y, n, rng):
    """Give the rare class half the slots. Sample both classes before shuffling."""
    classes = [np.flatnonzero(y == k) for k in (0, 1)]
    if not all(len(idx) for idx in classes):
        raise ValueError("Need supported controls and faults in training")
    count = ((max(map(len, classes)) + n // 2 - 1) // (n // 2)) * (n // 2)
    sampled = [np.resize(rng.permutation(idx), count) for idx in classes]
    indices = rng.permutation(np.concatenate(sampled)).reshape(-1, n)
    return [(x[idx], y[idx]) for idx in indices]


def initial(width, h, rng):
    w = rng.normal(size=(h, width + 1)) / np.sqrt(width)
    v = rng.normal(size=h + 1) / np.sqrt(h)
    w[:, 0] = v[0] = 0
    return Network(w, v)


def read_block(book, name, row, col, height, width):
    """Read a finite numeric block from a workbook opened by openpyxl."""
    vals = list(
        book[name].iter_rows(
            min_row=row,
            min_col=col,
            max_row=row + height - 1,
            max_col=col + width - 1,
            values_only=True,
        )
    )
    data = np.asarray(vals, dtype=float)
    if data.shape != (height, width) or not np.isfinite(data).all():
        raise ValueError(f"Invalid Excel values in {name}")
    return data


SPREADSHEETS = {"excel": "Excel", "calc": "LibreOffice Calc"}


def spreadsheet():
    """Desktop Excel unless MISCELL_SPREADSHEET=calc selects headless LibreOffice Calc."""
    choice = os.environ.get("MISCELL_SPREADSHEET", "excel").strip().lower()
    if choice not in SPREADSHEETS:
        raise ValueError(f"MISCELL_SPREADSHEET must be one of {sorted(SPREADSHEETS)}")
    return choice


def controller(work):
    """Run the batch loop on job.json and numeric.bin, save work/Miscell.xlsx, return the engine.

    Both controllers open only the bundled template and send numeric blocks. The template's
    formulas do every calculation. The caller replays the run in NumPy either way.
    """
    choice = spreadsheet()
    if choice == "calc":
        command = [sys.executable, str(ASSETS / "train_calc.py"), str(work)]
    else:
        command = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(ASSETS / "train.ps1"),
            "-RunDir",
            str(work),
        ]
    subprocess.run(command, check=True)
    return SPREADSHEETS[choice]


def _read_excel(path, p, h, n, epochs, *, contrast=False):
    book = load_workbook(path, data_only=True, read_only=True)
    try:
        if contrast:
            from .contrast import Contrast

            cls, outputs = Contrast, 3 * h
        else:
            cls, outputs = Network, h
        net = cls(
            read_block(book, "Weights", 5, 2, h, p + 1),
            read_block(book, "Weights", h + 8, 2, 1, outputs + 1)[0],
        )
        live = read_block(book, "Gradients", 5, 3, n, 1)[:, 0]
        history = read_block(book, "Training", 11, 2, epochs, 4)
        return net, live, history
    finally:
        book.close()


def saved_weights(path, net):
    from .contrast import Contrast

    return _read_excel(
        path, net.w.shape[1] - 1, len(net.w), 32, 1, contrast=isinstance(net, Contrast)
    )[0]


def train(x, y, features, destination, *, seed=17, epochs=20, rate=0.15, start_from=None):
    """Run only our template in isolated Windows Excel. No corpus strings enter COM."""
    from .augmented import PATTERNS, TABLE, names
    from .contrast import FEATURES, Contrast
    from .features import EXTENDED_NAMES

    contrast = tuple(features) == FEATURES
    from .cohort import FEATURES as peer_features

    if tuple(features) == peer_features:
        schema_name, template = "cohort.json", "cohort.xlsx"
    elif contrast:
        schema_name, template = "contrast.json", "contrast.xlsx"
    elif len(features) > len(names(PATTERNS)):
        schema_name, template = "roles.json", "roles.xlsx"
    elif len(features) > len(names(TABLE)):
        schema_name, template = "patterns.json", "patterns.xlsx"
    elif len(features) > len(EXTENDED_NAMES):
        schema_name, template = "table.json", "table.xlsx"
    elif tuple(features) == EXTENDED_NAMES:
        schema_name, template = "extended.json", "extended.xlsx"
    else:
        schema_name, template = "schema.json", "template.xlsx"
    schema = json.loads((ASSETS / schema_name).read_text())
    if list(features) != schema["features"]:
        raise ValueError("Rebuild the Excel template for this feature schema")
    if not (1 <= epochs <= 1000 and 0 < rate <= 1):
        raise ValueError("Expected 1–1000 epochs and a learning rate in (0, 1]")
    n, h, p = schema["batch"], schema["hidden"], len(features)
    width, outputs = (p // 3, 3 * h) if contrast else (p, h)
    if x.shape != (len(y), p) or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid training data")
    rng = np.random.default_rng(seed)
    batches = make_batches(x, y, n, rng)
    if start_from is None:
        reference = initial(width, h, rng)
        if contrast:
            reference = Contrast.from_parent(reference)
    else:
        if (
            start_from.w.shape != (h, width + 1)
            or start_from.v.shape != (outputs + 1,)
            or isinstance(start_from, Contrast) != contrast
            or not np.isfinite(start_from.w).all()
            or not np.isfinite(start_from.v).all()
        ):
            raise ValueError("Incompatible warm start for the Excel template")
        # The reference update mutates its network. Keep the previous checkpoint intact.
        reference = type(start_from)(start_from.w.copy(), start_from.v.copy())
    order = [rng.permutation(len(batches)).tolist() for _ in range(epochs)]
    # Save only numeric data for the batch controller. Do not open user files in Excel.
    with tempfile.TemporaryDirectory(prefix="miscell-") as tmp:
        work = Path(tmp)
        dump(
            work / "job.json",
            dict(
                batch=n,
                hidden=h,
                width=width,
                inputs=p,
                outputs=outputs,
                rate=rate,
                epochs=epochs,
                order=order,
                chunks=len(batches),
                template=template,
            ),
        )
        with (work / "numeric.bin").open("wb") as stream:
            reference.w.astype("<f8", copy=False).tofile(stream)
            reference.v.astype("<f8", copy=False).tofile(stream)
            for bx, by in batches:
                np.column_stack((by, np.ones(n), bx)).astype("<f8", copy=False).tofile(stream)
        name = controller(work)
        trained, live, history = _read_excel(
            work / "Miscell.xlsx", width, h, n, epochs, contrast=contrast
        )
        losses = [np.mean([reference.step(*batches[i], rate) for i in epoch]) for epoch in order]
        final_probs = reference.forward(batches[order[-1][-1]][0])[2]
        errors = {}
        for key, a, b in (
            ("hidden", trained.w, reference.w),
            ("output", trained.v, reference.v),
            ("loss", history[:, 1], losses),
            ("scores", live, final_probs),
        ):
            errors[key] = float(np.max(np.abs(a - b)))
            if not np.isfinite(errors[key]) or errors[key] > 1e-6:
                raise ArithmeticError(f"Spreadsheet/NumPy divergence in {key}: {errors[key]}")
        shutil.copyfile(work / "Miscell.xlsx", destination)
    return trained, dict(
        engine=name,
        parameters=h * (width + 1) + outputs + 1,
        examples=len(y),
        positives=int(np.count_nonzero(y)),
        batch_size=n,
        epochs=epochs,
        rate=rate,
        updates=int(history[-1, 2]),
        seconds=float(history[-1, 3]),
        loss=history[:, 1].tolist(),
        max_abs_difference=errors,
    )
