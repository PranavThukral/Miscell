from miscell import corpus, reconcile


def table(row_total="=SUM(B{r}:D{r})", col_total="=SUM({c}2:{c}4)", hours=False):
    """Three records by three fields, row totals in E and column totals in row 5."""
    book = {}
    data = [[10, 20, 30], [40, 50, 60], [70, 80, 90]]
    for i, line in enumerate(data):
        r = i + 2
        for j, v in enumerate(line):
            book[("S", f"{'BCD'[j]}{r}")] = v
        book[("S", f"E{r}")] = row_total.format(r=r)
    for c in "BCDE":
        book[("S", f"{c}5")] = col_total.format(c=c)
    if hours:
        for r in range(2, 5):
            book[("S", f"E{r}")] = f"=C{r}+D{r}"
    return book


def run(book):
    values = {k: corpus.evaluate(book, k) for k in book}
    flags, held = reconcile.findings(book, values)
    return {f.key[1] for f in flags}, held


def test_clean_table_is_silent():
    assert run(table()) == (set(), [])


def test_copied_column_total_omitting_a_record_is_flagged():
    flags, _ = run(table(col_total="=SUM({c}3:{c}4)"))
    assert flags == {"B5", "C5", "D5", "E5"}


def test_single_row_total_reading_the_wrong_row():
    book = table()
    book[("S", "E3")] = "=SUM(B4:D4)"
    assert run(book)[0] == {"E3"}


def test_fields_left_out_of_every_row_total_are_deliberate():
    assert run(table(hours=True)) == (set(), [])


def test_both_axes_off_abstains():
    book = table(col_total="=SUM({c}3:{c}4)")
    book[("S", "E3")] = "=SUM(B2:D2)"
    flags, held = run(book)
    assert not flags and held


def test_missing_and_nonfinite_values_cannot_confirm_a_total():
    book = table()
    for v in (None, float("inf"), float("nan")):
        values = {k: corpus.evaluate(book, k) for k in book}
        values["S", "D5"] = v
        flags, held = reconcile.findings(book, values)
        assert not flags and held


def test_large_or_two_dimensional_ranges_do_not_expand():
    assert reconcile._inputs("=SUM(A1:XFD1048576)") is None
    assert reconcile._inputs("=SUM(A1:A1048576)") is None
