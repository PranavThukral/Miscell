"""Control the batch loop in LibreOffice Calc. The same job as train.ps1, without Windows.

    python miscell/assets/train_calc.py RUN_DIR

All forward, gradient and update calculations stay in the template's own formulas. This
script only writes numeric blocks, recalculates and copies the Next weights back, exactly
as train.ps1 does for desktop Excel. Only a private copy of the bundled template is
opened, with macros disabled. It is saved once, as RUN_DIR/Miscell.xlsx.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import uno
from com.sun.star.beans import PropertyValue
from com.sun.star.connection import NoConnectException

HERE = Path(__file__).resolve().parent


def _props(**kw):
    out = []
    for k, v in kw.items():
        p = PropertyValue()
        p.Name, p.Value = k, v
        out.append(p)
    return tuple(out)


def _column(n):
    name = ""
    while n:
        n, r = divmod(n - 1, 26)
        name = chr(65 + r) + name
    return name


def _range(sheet, row, col, rows, cols):
    """A block addressed like Excel's Range(top-left).Resize(rows, cols), 1-based."""
    return sheet.getCellRangeByName(
        f"{_column(col)}{row}:{_column(col + cols - 1)}{row + rows - 1}"
    )


def _put(block, matrix):
    block.setDataArray(tuple(tuple(float(v) for v in r) for r in np.asarray(matrix, float)))


def _get(block):
    return block.getDataArray()


def _soffice():
    for name in ("soffice", "libreoffice"):
        path = shutil.which(name)
        if path:
            return path
    raise FileNotFoundError("LibreOffice (soffice) is not installed")


def _connect(pipe, proc):
    local = uno.getComponentContext()
    resolver = local.ServiceManager.createInstanceWithContext(
        "com.sun.star.bridge.UnoUrlResolver", local
    )
    deadline = time.monotonic() + 60
    while True:
        try:
            ctx = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
            return ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
        except NoConnectException:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("LibreOffice did not start") from None
            time.sleep(0.25)


def run(run_dir):
    run_dir = Path(run_dir).resolve()
    spec = json.loads((run_dir / "job.json").read_text(encoding="utf-8"))
    h, n, p = int(spec["hidden"]), int(spec["batch"]), int(spec["width"])
    inputs, outputs = int(spec["inputs"]), int(spec["outputs"])
    classes = int(spec.get("classes", 1))
    raw = np.fromfile(run_dir / "numeric.bin", dtype="<f8")
    sizes = [h * (p + 1), classes * (outputs + 1)] + [n * (inputs + 2)] * int(spec["chunks"])
    if raw.size != sum(sizes):
        raise ValueError("Truncated training data")
    parts = np.split(raw, np.cumsum(sizes)[:-1])
    hidden = parts[0].reshape(h, p + 1)
    output = parts[1].reshape(classes, outputs + 1)
    chunks = [c.reshape(n, inputs + 2) for c in parts[2:]]

    with tempfile.TemporaryDirectory(prefix="miscell-calc-") as tmp:
        tmp = Path(tmp)
        pipe = f"miscell{os.getpid()}"
        proc = subprocess.Popen(
            [
                _soffice(),
                "--headless",
                "--invisible",
                "--nologo",
                "--norestore",
                "--nodefault",
                "--nolockcheck",
                f"-env:UserInstallation={(tmp / 'profile').as_uri()}",
                f"--accept=pipe,name={pipe};urp;",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        book = None
        desktop = None
        try:
            desktop = _connect(pipe, proc)
            # Calc refuses edits to a read-only document, so work on a private copy.
            template = tmp / "template.xlsx"
            shutil.copyfile(HERE / spec["template"], template)
            book = desktop.loadComponentFromURL(
                template.as_uri(), "_blank", 0, _props(Hidden=True, MacroExecutionMode=0)
            )
            if book is None:
                raise RuntimeError("Could not open the template")
            book.enableAutomaticCalculation(False)
            sheets = book.getSheets()
            stats = sheets.getByName("Training")
            batch = _range(sheets.getByName("Batch"), 5, 2, n, inputs + 2)
            w = sheets.getByName("Weights")
            nxt = sheets.getByName("Next")
            input_weights = _range(w, 5, 2, h, p + 1)
            output_weights = _range(w, h + 8, 2, classes, outputs + 1)
            input_next = _range(nxt, 5, 2, h, p + 1)
            output_next = _range(nxt, h + 8, 2, classes, outputs + 1)
            loss = sheets.getByName("Gradients").getCellRangeByName("B1")
            _put(input_weights, hidden)
            _put(output_weights, output)
            stats.getCellRangeByName("D6").setValue(float(spec["rate"]))
            _put(batch, chunks[0])
            book.calculateAll()
            if stats.getCellRangeByName("H6").getValue() != h * (p + 1) + classes * (outputs + 1):
                raise ValueError("Template shape mismatch")
            started = time.perf_counter()
            updates = 0
            rows = [tuple(tuple(float(v) for v in r) for r in c) for c in chunks]
            for epoch, order in enumerate(spec["order"]):
                total = 0.0
                for i in order:
                    batch.setDataArray(rows[int(i)])
                    book.calculate()
                    value = loss.getValue()
                    if loss.getError() or not np.isfinite(value) or value < 0:
                        raise ArithmeticError("Invalid loss in Gradients!B1")
                    total += value
                    # Snapshot both blocks BEFORE changing either side of the network.
                    a, b = _get(input_next), _get(output_next)
                    input_weights.setDataArray(a)
                    output_weights.setDataArray(b)
                    updates += 1
                row = 11 + epoch
                stats.getCellRangeByName(f"B{row}").setValue(float(epoch + 1))
                stats.getCellRangeByName(f"C{row}").setValue(total / int(spec["chunks"]))
                stats.getCellRangeByName(f"D{row}").setValue(float(updates))
                stats.getCellRangeByName(f"E{row}").setValue(time.perf_counter() - started)
                print(f"epoch {epoch + 1}/{len(spec['order'])} {updates} updates", flush=True)
            book.enableAutomaticCalculation(True)
            book.calculateAll()
            book.storeToURL(
                (run_dir / "Miscell.xlsx").as_uri(), _props(FilterName="Calc MS Excel 2007 XML")
            )
        finally:
            if book is not None:
                book.close(True)
            if desktop is not None:
                try:
                    desktop.terminate()
                except Exception:
                    pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    run(sys.argv[1])
