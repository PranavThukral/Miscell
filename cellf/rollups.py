"""Optional review of additions across multiple worksheets, independent of model scores."""

from pathlib import Path

from . import consolidation, engine, formulas
from .xlsx import highlight, read_book


def candidates(book):
    """Limit the experiment to unweighted sums drawing on different local sheets."""
    sheets = {s.casefold() for s, _ in book}
    for k, v in book.items():
        if not isinstance(v, str) or not v.startswith("=") or "!" not in v:
            continue
        parsed = formulas.parse(v, *formulas.split_address(k[1]))
        if not parsed.supported or len(parsed.items) > 128:
            continue
        sources = set()
        for item in parsed.items:
            if item.ref:
                name = (item.ref.sheet or k[0]).casefold()
                if name not in sheets or name == k[0].casefold() or item.ref.area != 1:
                    break
                sources.add(name)
            elif (item.kind, item.value.upper()) not in (
                ("func", "SUM"),
                ("sep", ","),
                ("close", ")"),
                ("op", "+"),
            ):
                break
        else:
            if len(sources) >= 2:
                yield k


def review(book):
    allowed = set(candidates(book))
    if not allowed:
        return allowed, {}
    return allowed, {k: v for k, v in consolidation.findings(book).items() if k in allowed}


def audit(source, out):
    """Return a report and write a review copy with the original formulas intact."""
    source, out = Path(source), Path(out)
    book = read_book(source)
    allowed, found = review(book)
    result = dict(
        source=source.name,
        method="Experimental structural check for repeated cross-sheet additions. No model scores.",
        limits="Only unweighted additions of individual cells from at least two other sheets are eligible. Without comparable adjacent runs, the checker abstains. Intentional exclusions can look like mistakes.",
        eligible=len(allowed),
        flagged=len(found),
        findings=[dict(sheet=s, address=a, evidence=found[s, a]) for s, a in sorted(found)],
    )
    out.mkdir(parents=True, exist_ok=True)
    marked = out / (source.stem + ".rollups.xlsx")
    report = out / (source.stem + ".rollups.json")
    if report.exists() or marked.exists():
        raise FileExistsError("Rollup review exists. Choose a new output directory.")
    highlight(source, marked, sorted(found))
    if read_book(marked) != book:
        marked.unlink()
        raise ValueError("Review copy differs from the source")
    engine.dump(report, result)
    return result
