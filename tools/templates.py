"""Build the training templates and sample workbooks. Normal runs use the saved copies.

    python -m tools.templates outputs/templates

Every weight update is a plain worksheet formula. There are no macros.
"""

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.utils import get_column_letter as col

ASSETS = Path("miscell/assets")
SCHEMAS = {
    "template": "schema",
    "extended": "extended",
    "table": "table",
    "patterns": "patterns",
    "roles": "roles",
    "cohort": "cohort",
}
OPS = "+-*/"
COPIES = "The training script records each pass and copies the new weights."


def put(s, row, column, values):
    for i, line in enumerate(values):
        for j, value in enumerate(line):
            if value is not None:
                s.cell(row + i, column + j, value)


def grid(m, n, f):
    return [[f(i, j) for j in range(n)] for i in range(m)]


def names(prefix, n):
    return [f"{prefix} {i + 1}" for i in range(n)]


def start(title, captions):
    book = Workbook()
    book.remove(book.active)
    pages = []
    for name, heading, caption in zip(
        ("Training", "Batch", "Weights", "Forward", "Gradients", "Next"),
        (
            f"Miscell   /   {title}",
            "01   /   Training examples",
            "02   /   Current weights",
            "03   /   Hidden activations",
            "04   /   Prediction and error",
            "05   /   Updated weights",
        ),
        (f"Excel computes one batch at a time. {COPIES}", *captions),
        strict=True,
    ):
        s = book.create_sheet(name)
        s["B2"], s["B3"] = heading, caption
        pages.append(s)
    return book, *pages


def dashboard(s, n, weights, labels, live):
    put(s, 5, 2, [["Passes", None, "Rate", None, "Batch", None, "Weights"]])
    s["B6"] = "=COUNT(B11:B1010)"
    s["D6"] = 0.15
    s["F6"] = f"=ROWS(Batch!B5:B{n + 4})"
    s["H6"] = weights
    put(s, 9, 2, [["History", None, None, None, None, "Live batch"]])
    put(s, 10, 2, [["Pass", "Mean loss", "Updates", "Seconds", None, *labels]])
    put(s, 11, 7, [live(r) for r in range(5, n + 5)])


def inputs(batch, w, after, n, h, features, outputs, readout, label="Target", encoder=None):
    """Lay out the batch and both weight blocks. The first column of each is the bias."""
    encoder = features if encoder is None else encoder
    put(batch, 4, 2, [[label, "Bias", *features]])
    put(batch, 5, 2, grid(n, len(features) + 2, lambda i, j: int(j == 1)))
    out = h + 8
    for s in (w, after):
        put(s, 4, 2, [["Bias", *encoder]])
        s.cell(out - 2, 2, "Output weights")
        put(s, out - 1, 2, [["Bias", *readout]])
    put(w, 5, 2, grid(h, len(encoder) + 1, lambda i, j: 0))
    put(w, out, 2, grid(outputs, len(readout) + 1, lambda i, j: 0))
    return out


def pair(a, b, last):
    """SUMPRODUCT of two whole batch columns, each given as (sheet, column)."""
    return "SUMPRODUCT({}!{}5:{}{},{}!{}5:{}{})".format(*a, a[1], last, *b, b[1], last)


def step(row, column, change):
    return f"=Weights!{column}{row}-Training!$D$6/Training!$F$6*{change}"


def score(r):
    """Sigmoid, error and loss for one row. The clamps keep EXP in range."""
    return [
        f"=1/(1+EXP(-MAX(-500,MIN(500,B{r}))))",
        f"=C{r}-Batch!B{r}",
        f"=MAX(0,B{r})-Batch!B{r}*B{r}+LN(1+EXP(-ABS(B{r})))",
    ]


def network(schema):
    """One tanh layer and a sigmoid."""
    features, h, n = schema["features"], schema["hidden"], schema["batch"]
    p, last = len(features), n + 4
    book, training, batch, w, f, d, after = start(
        "Neural network training",
        (
            "Each row describes one cell. The target is 1 for a labeled or injected error"
            " and 0 for a control.",
            "Each row is one hidden unit. The final row below the table combines their signals"
            " into one score.",
            "Each unit applies TANH to a weighted sum of the example's features and a bias.",
            "The score uses a sigmoid. Error is score minus target. Each unit column carries its"
            " share of the gradient.",
            "Each cell subtracts the average gradient times the learning rate. The script copies"
            " this block into Weights.",
        ),
    )
    units = names("Unit", h)
    out = inputs(batch, w, after, n, h, features, 1, units)
    dashboard(
        training,
        n,
        f"=COUNT(Weights!B5:{col(p + 2)}{4 + h})+COUNT(Weights!B{out}:{col(h + 2)}{out})",
        ["Target", "Score", "Loss"],
        lambda r: [f"=Batch!B{r}", f"=Gradients!C{r}", f"=Gradients!E{r}"],
    )
    put(f, 4, 2, [["Bias", *units]])
    put(d, 4, 2, [["Logit", "Score", "Error", "Loss", *units]])
    for r in range(5, n + 5):
        row = [
            f"=TANH(SUMPRODUCT(Batch!C{r}:{col(p + 3)}{r},Weights!B{4 + u}:{col(p + 2)}{4 + u}))"
            for u in range(1, h + 1)
        ]
        put(f, r, 2, [["=1", *row]])
        logit = f"=SUMPRODUCT(Forward!B{r}:{col(h + 2)}{r},Weights!B{out}:{col(h + 2)}{out})"
        back = [f"=D{r}*Weights!{c}{out}*(1-Forward!{c}{r}^2)" for c in map(col, range(3, h + 3))]
        put(d, r, 2, [[logit, *score(r), *back]])

    def hidden(i, j):
        change = pair(("Gradients", col(i + 6)), ("Batch", col(j + 3)), last)
        return step(i + 5, col(j + 2), change)

    def output(i, j):
        return step(out, col(j + 2), pair(("Gradients", "D"), ("Forward", col(j + 2)), last))

    put(after, 5, 2, grid(h, p + 1, hidden))
    put(after, out, 2, grid(1, h + 1, output))
    d["B1"], d["C1"] = f"=AVERAGE(E5:E{last})", "Batch loss"
    return book


def contrast(schema):
    """One encoder reads the cell, its peers and its references. The score sees both gaps."""
    features, h, n = schema["features"], schema["hidden"], schema["batch"]
    k, extra = divmod(len(features), 3)
    if extra:
        raise ValueError("Expected three equal feature blocks")
    parts, last = 3 * h, n + 4
    book, training, batch, w, f, d, after = start(
        "Contrast network training",
        (
            "Each row holds one cell, then a peer and a graph neighbour. The target is 1 for an"
            " error and 0 for a control.",
            "Each row is one hidden unit of the shared encoder. The final row combines the target"
            " code and both gaps.",
            "The same TANH units encode the cell, its peer and its graph neighbour. Gaps are"
            " squared differences.",
            "The score uses a sigmoid. Error is score minus target. Each unit column carries one"
            " branch's gradient.",
            "Each cell subtracts the average gradient, summed over all three branches, times the"
            " learning rate.",
        ),
    )
    readout = names("Target", h) + names("Peer gap", h) + names("Graph gap", h)
    out = inputs(batch, w, after, n, h, features, 1, readout, encoder=features[:k])
    dashboard(
        training,
        n,
        f"=COUNT(Weights!B5:{col(k + 2)}{4 + h})+COUNT(Weights!B{out}:{col(parts + 2)}{out})",
        ["Target", "Score", "Loss"],
        lambda r: [f"=Batch!B{r}", f"=Gradients!C{r}", f"=Gradients!E{r}"],
    )

    def x(b, j):  # feature j of block b in Batch. Every block shares the constant in C.
        return col(3 + b * k + j if j else 3)

    def code(b, u):  # unit u of block b in Forward
        return col(2 + parts + (b - 1) * h + u if b else 2 + u)

    def weight(part, u):
        return f"Weights!{col(2 + part * h + u)}{out}"

    def gap(r, b, u):
        return f"(Forward!{code(0, u)}{r}-Forward!{code(b, u)}{r})"

    def slope(r, b, u):
        return f"(1-Forward!{code(b, u)}{r}^2)"

    peers, graph = names("Peer", h), names("Graph", h)
    put(f, 4, 2, [["Bias", *readout, *peers, *graph]])
    put(d, 4, 2, [["Logit", "Score", "Error", "Loss", *names("Target", h), *peers, *graph]])
    units = range(1, h + 1)
    for r in range(5, n + 5):
        row = [
            f"=TANH(SUMPRODUCT(Batch!C{r}:{x(0, k)}{r},Weights!B{4 + u}:{col(k + 2)}{4 + u}))"
            for u in units
        ]
        row += [f"=({code(0, u)}{r}-{code(b, u)}{r})^2" for b in (1, 2) for u in units]
        row += [
            f"=TANH(Weights!B{4 + u}*Batch!C{r}"
            f"+SUMPRODUCT(Batch!{x(b, 1)}{r}:{x(b, k)}{r},Weights!C{4 + u}:{col(k + 2)}{4 + u}))"
            for b in (1, 2)
            for u in units
        ]
        put(f, r, 2, [["=1", *row]])
        end = col(parts + 2)
        back = [
            f"=D{r}*({weight(0, u)}+2*{weight(1, u)}*{gap(r, 1, u)}+2*{weight(2, u)}*{gap(r, 2, u)})"
            f"*{slope(r, 0, u)}"
            for u in units
        ]
        back += [
            f"=-2*D{r}*{weight(b, u)}*{gap(r, b, u)}*{slope(r, b, u)}"
            for b in (1, 2)
            for u in units
        ]
        logit = f"=SUMPRODUCT(Forward!B{r}:{end}{r},Weights!B{out}:{end}{out})"
        put(d, r, 2, [[logit, *score(r), *back]])

    def hidden(i, j):
        terms = [
            pair(("Gradients", col(6 + b * h + i)), ("Batch", x(b, j)), last) for b in range(3)
        ]
        return step(i + 5, col(j + 2), f"({'+'.join(terms)})")

    def output(i, j):
        return step(out, col(j + 2), f"({pair(('Gradients', 'D'), ('Forward', col(j + 2)), last)})")

    put(after, 5, 2, grid(h, k + 1, hidden))
    put(after, out, 2, grid(1, parts + 1, output))
    d["B1"], d["C1"] = f"=AVERAGE(E5:E{last})", "Batch loss"
    return book


def operator(p=128, h=32, n=32):
    """Pick one of four operators with a softmax."""
    last, classes = n + 4, range(len(OPS))
    book, training, batch, w, f, d, after = start(
        "Operator network training",
        (
            "Each row describes one formula cell. The label is its operator: 0 add, 1 subtract,"
            " 2 multiply, 3 divide.",
            "Each row is one hidden unit. The four rows below the table give one score per"
            " operator.",
            "Each unit applies TANH to a weighted sum of the example's features and a bias.",
            "Softmax subtracts the largest score before EXP. Error is probability minus the"
            " one-hot label.",
            "Each cell subtracts the average gradient times the learning rate. The script copies"
            " these blocks into Weights.",
        ),
    )
    units, features = names("Unit", h), [f"x{i + 1}" for i in range(p)]
    out = inputs(batch, w, after, n, h, features, len(OPS), units, label="Label")
    end = col(h + 2)
    dashboard(
        training,
        n,
        f"=COUNT(Weights!B5:{col(p + 2)}{4 + h})+COUNT(Weights!B{out}:{end}{out + len(OPS) - 1})",
        ["Label", "Predicted", "Loss"],
        lambda r: [
            f"=Batch!B{r}",
            f"=MATCH(MAX(Gradients!C{r}:F{r}),Gradients!C{r}:F{r},0)-1",
            f"=Gradients!B{r}",
        ],
    )
    put(f, 4, 2, [["Bias", *units]])
    head = ["Loss"] + [f"P {o}" for o in OPS] + [f"Logit {o}" for o in OPS]
    put(d, 4, 2, [[*head, "Shift", "Normalizer", *(f"Error {o}" for o in OPS), *units]])
    for r in range(5, n + 5):
        row = [
            f"=TANH(SUMPRODUCT(Batch!C{r}:{col(p + 3)}{r},Weights!B{4 + u}:{col(p + 2)}{4 + u}))"
            for u in range(1, h + 1)
        ]
        put(f, r, 2, [["=1", *row]])
        line = [f"=LN(L{r})+K{r}-INDEX(G{r}:J{r},1,Batch!B{r}+1)"]
        line += [f"=EXP({col(7 + c)}{r}-K{r})/L{r}" for c in classes]
        line += [
            f"=SUMPRODUCT(Forward!B{r}:{end}{r},Weights!B{out + c}:{end}{out + c})" for c in classes
        ]
        line += [f"=MAX(G{r}:J{r})"]
        line += ["=" + "+".join(f"EXP({col(7 + c)}{r}-K{r})" for c in classes)]
        line += [f"={col(3 + c)}{r}-IF(Batch!B{r}={c},1,0)" for c in classes]
        for v in map(col, range(3, h + 3)):
            back = "+".join(f"{col(13 + c)}{r}*Weights!{v}{out + c}" for c in classes)
            line.append(f"=({back})*(1-Forward!{v}{r}^2)")
        put(d, r, 2, [line])

    def hidden(i, j):
        change = pair(("Gradients", col(17 + i)), ("Batch", col(j + 3)), last)
        return step(i + 5, col(j + 2), change)

    def output(c, j):
        change = pair(("Gradients", col(13 + c)), ("Forward", col(j + 2)), last)
        return step(out + c, col(j + 2), change)

    put(after, 5, 2, grid(h, p + 1, hidden))
    put(after, out, 2, grid(len(OPS), h + 1, output))
    d["B1"], d["C1"] = f"=AVERAGE(B5:B{last})", "Batch loss"
    return book


PRODUCTS = {  # units, retail price, unit cost, discount
    "Notebook": (40, 9, 5, 0),
    "Planner": (21, 19, 12, 10),
    "Index cards": (62, 4, 2, 5),
    "Marker set": (27, 8, 4, 0),
    "Binder": (19, 14, 8, 15),
    "Tape": (32, 5, 3, 0),
    "Folders": (56, 6, 2, 5),
    "Desk mat": (25, 14, 6, 8),
    "Paper clips": (60, 2, 1, 0),
    "Pens": (32, 9, 4, 10),
    "Stapler": (24, 11, 5, 0),
    "Scissors": (31, 12, 6, 6),
}


def campus():
    """Three planted mistakes in a small shop. Training never reads this file."""
    book = Workbook()
    book.remove(book.active)
    items = PRODUCTS.items()

    def page(name, title, caption, head):
        s = book.create_sheet(name)
        s["B2"], s["B3"] = f"Campus shop   /   {title}", caption
        put(s, 5, 2, [head, *([p] for p in PRODUCTS)])
        return s

    s = page(
        "Orders",
        "December orders",
        "Audit practice   •   Three deliberate changes across twelve products. Amounts in CAD.",
        ["Product", "Units", "Sales", "Cost", "Discount", "Net margin", "Share of sales"],
    )
    for i, name in enumerate(("Retail prices", "Unit costs"), 1):
        t = page(name, name, "One price per product, in Canadian dollars.", ["Product", "Per unit"])
        put(t, 6, 3, [[v[i]] for _, v in items])
    for r, (_, (units, _, cost, discount)) in enumerate(items, 6):
        prices = "Unit costs" if r == 9 else "Retail prices"
        sales, spend = f"=C{r}*'{prices}'!C{r}", f"=C{r}*'Unit costs'!C{r}"
        if r == 14:  # the right value, pasted over its formula
            spend = units * cost
        margin = f"=D{r}-E{r}{'+' if r == 11 else '-'}F{r}"
        put(s, r, 3, [[units, sales, spend, discount, margin, f"=D{r}/$D$18"]])
    put(s, 18, 2, [["Total", *(f"=SUM({c}6:{c}17)" for c in "CDEFGH")]])
    return book


def sales(repeated):
    """The same table with one wrong sign, or with that sign copied down the column."""
    rows = [
        ["Rentals", 10000, 7200, 8400, 10700, 37000],
        ["Licensing", 5600, 4300, 9100, 6000, 28100],
        ["Services", 0, 0, 2500, 2100, 0],
        ["Wholesale", 2800, 5400, 11400, 10900, 31600],
        ["Retail", 10000, 10500, 7900, 6300, 34500],
        ["Online", 5600, 11900, 4400, 11600, 27800],
    ]
    book = Workbook()
    s = book.active
    s.title = "Channel sales"
    head = ["Channel", "Q1", "Q2", "Q3", "Q4", "This year", "Last year", "Change", "Change %"]
    put(s, 1, 1, [head])
    for r, (*quarters, last) in enumerate(rows, 2):
        put(s, r, 1, [[*quarters, f"=SUM(B{r}:E{r})", last]])
    put(s, 8, 1, [["Total", *(f"=SUM({c}2:{c}7)" for c in "BCDEF"), 159000]])
    for r in range(2, 9):
        s[f"H{r}"] = f"=F{r}{'+' if repeated or r == 4 else '-'}G{r}"
        s[f"I{r}"] = "new" if r == 4 else f"=IF(G{r}=0,0,H{r}/G{r})"
        s[f"I{r}"].number_format = "0.0%"
    put(s, 10, 1, [["Reported last year", 159000], ["Check", "=SUM(G2:G7)-B10"]])
    put(s, 12, 1, [["Quarter check", "=F8-SUM(B8:E8)"]])
    s.column_dimensions["A"].width = 20
    for c in "BCDEFGHI":
        s.column_dimensions[c].width = 12
    return book


def read(name):
    return json.loads((ASSETS / f"{name}.json").read_text("utf-8"))


def books():
    """Every workbook as (name, book)."""
    for name, schema in SCHEMAS.items():
        yield name, network(read(schema))
    yield "contrast", contrast(read("contrast"))
    yield "operator", operator()
    yield "Campus", campus()
    yield "OneError", sales(repeated=False)
    yield "RepeatedError", sales(repeated=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    out.mkdir(parents=True)
    for name, book in books():
        book.save(out / f"{name}.xlsx")
        print(name)
