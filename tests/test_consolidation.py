from miscell import block_faults, consolidation
from miscell.formulas import address, col_letters

REGIONS = ["North", "South", "East"]


def rollup(rows=4, cols=3, regions=REGIONS, transpose=False):
    """Identical region sheets added cell by cell into a Group sheet."""
    book = {}
    for s in [*regions, "Group"]:
        for i in range(rows):
            book[s, address(i + 2, 1) if not transpose else address(1, i + 2)] = f"Line {i}"
        for j in range(cols):
            book[s, address(1, j + 2) if not transpose else address(j + 2, 1)] = f"Month {j}"
    for i in range(rows):
        for j in range(cols):
            r, c = (i + 2, j + 2) if not transpose else (j + 2, i + 2)
            for k, s in enumerate(regions):
                book[s, address(r, c)] = 10 * k + i + j
            book["Group", address(r, c)] = "=" + "+".join(f"{s}!{address(r, c)}" for s in regions)
    return book


def column(book, c, make, first=2, last=5):
    keys = []
    for r in range(first, last + 1):
        book["Group", address(r, c)] = make(r, col_letters(c))
        keys.append(("Group", address(r, c)))
    return keys


def test_clean_grids_have_no_findings():
    assert consolidation.findings(rollup()) == {}
    assert consolidation.findings(rollup(transpose=True)) == {}


def test_omitted_blank_sources_and_unchanged_sheet_subsets_are_valid():
    book = rollup()
    for row in range(2, 6):
        del book["South", f"C{row}"]
    column(book, 3, lambda r, c: f"=North!{c}{r}+East!{c}{r}")
    assert not consolidation.findings(book)


def test_mixed_anchor_grid_and_repeated_identical_operand():
    book = rollup()
    for c in range(2, 5):
        column(book, c, lambda r, x: f"=SUM(North!${x}${r},South!{x}${r},East!${x}{r})")
    assert not consolidation.findings(book)
    bad = column(book, 3, lambda r, x: f"=SUM(North!{x}{r},South!{x}{r},East!{x}{r},East!{x}{r})")
    assert set(consolidation.findings(book)) == set(bad)
    assert consolidation.findings(book) == consolidation.findings(dict(reversed(book.items())))


def test_sheet_added_twice_down_a_whole_column():
    book = rollup(cols=2)
    keys = column(book, 3, lambda r, C: f"=North!{C}{r}+North!{C}{r}+East!{C}{r}")
    found = consolidation.findings(book)
    assert set(found) == set(keys)
    assert "North twice" in found["Group", "C3"]


def test_wrong_line_along_a_whole_row():
    book = rollup()
    keys = [("Group", f"{C}3") for C in "BCD"]
    for _, a in keys:
        book["Group", a] = f"=North!{a[0]}3+South!{a[0]}4+East!{a[0]}3"
    found = consolidation.findings(book)
    assert set(found) == set(keys)
    assert "different cell" in found["Group", "C3"]


def test_horizontal_repeat_with_wrong_line_down_a_column():
    book = rollup(transpose=True)
    keys = [("Group", f"C{r}") for r in (2, 3, 4)]
    for _, a in keys:
        r = int(a[1:])
        book["Group", a] = f"=North!C{r}+South!D{r}+East!C{r}"
    assert set(consolidation.findings(book)) == set(keys)


def test_sheet_left_out_between_agreeing_columns():
    book = rollup()
    keys = column(book, 3, lambda r, C: f"=North!{C}{r}+East!{C}{r}")
    found = consolidation.findings(book)
    assert set(found) == set(keys)
    assert "leaves out sheet South" in found["Group", "C2"]


def test_subset_at_the_edge_is_left_alone():
    book = rollup()
    column(book, 4, lambda r, C: f"=North!{C}{r}+East!{C}{r}")
    assert consolidation.findings(book) == {}


def test_subset_missing_several_sheets_and_weights_are_left_alone():
    regions = ["North", "South", "East", "West"]
    book = rollup(regions=regions)
    column(book, 3, lambda r, C: f"=North!{C}{r}+South!{C}{r}")
    assert consolidation.findings(book) == {}
    book = rollup()
    column(book, 3, lambda r, C: f"=0.5*North!{C}{r}+South!{C}{r}+East!{C}{r}")
    assert consolidation.findings(book) == {}


def test_typed_adjustment_row_and_fixed_pointer_change_are_benign():
    book = rollup()
    for C in "BCD":
        book["Group", f"{C}6"] = -25  # typed group-only adjustment under the grid
    assert consolidation.findings(book) == {}
    book = {("Rates", "B1"): 0.2, ("Rates", "B2"): 0.25}
    for r in range(1, 9):
        book["Log", f"A{r}"] = r
        book["Log", f"B{r}"] = "=Rates!$B$1" if r < 5 else "=Rates!$B$2"
    book["Log", "B2"] = "=Rates!$B$2"  # one early change is a choice, not a copy slip
    assert consolidation.findings(book) == {}


def test_offset_blocks_use_labels_to_find_a_misaligned_term():
    book = {}
    lines = ["Fuel", "Travel", "Rent", "Print", "Food"]
    for sheet, top in (("Actual", 1), ("Budget", 3), ("Variance", 1)):
        book[sheet, address(top, 1)] = "Line"
        book[sheet, address(top, 2)] = "Q1"
        book[sheet, address(top, 3)] = "Q2"
        for i, line in enumerate(lines):
            book[sheet, address(top + 1 + i, 1)] = line
            if sheet != "Variance":
                book[sheet, address(top + 1 + i, 2)] = 100 + i
                book[sheet, address(top + 1 + i, 3)] = 200 + i
    for i in range(5):
        for C in "BC":
            book["Variance", f"{C}{2 + i}"] = f"=Actual!{C}{2 + i}-Budget!{C}{4 + i}"
    for i in range(4):
        book["Variance", f"C{2 + i}"] = f"=Actual!C{2 + i}-Budget!C{5 + i}"
    found = consolidation.findings(book)
    assert set(found) == {("Variance", f"C{2 + i}") for i in range(4)}
    assert "labels" in found["Variance", "C3"]


def test_development_seed_precision():
    for seed in (50021,):
        for block in block_faults.generate(seed, 512):
            assert consolidation.findings(block.case.clean) == {}
            assert set(consolidation.findings(block.book)) <= set(block.keys)
