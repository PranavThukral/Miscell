from tools.real_reference_study import inject


def test_inject_changes_only_one_ref_and_preserves_quoted_sheet_and_anchors():
    book = {("O'Brien", f"{c}{r}"): r for c in "AB" for r in range(2, 7)}
    formulas = {("Main", f"E{r}"): f"=SUM('O''Brien'!$A{r},C{r})" for r in range(2, 7)}
    book.update(formulas)
    edits, target, kind = inject(book, 128)
    assert set(edits) == set(formulas) and target in edits and kind == "one_source_sheet"
    assert all(edits[k] == v.replace("$A", "$B") and book[k] == v for k, v in formulas.items())
    assert inject(dict(reversed(book.items())), 128) == (edits, target, kind)


def test_missing_neighbor_or_short_series_never_creates_an_edit():
    book = {("Main", f"A{i}"): f"=Data!B{i}" for i in range(1, 5)}
    book.update({("Data", f"B{i}"): i for i in range(1, 5)})
    assert inject(book, 5) is None
    for i in range(1, 5):
        book["Data", f"C{i}"] = 1
    del book["Main", "A2"]
    assert inject(book, 5) is None
