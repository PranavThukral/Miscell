from miscell import mapping
from miscell.formulas import address


def linked(rows=6, cols=4, make=lambda ref: f"={ref}*1.1"):
    """A Report sheet reading the same cell of a Data sheet across a grid."""
    book = {}
    for r in range(2, rows + 2):
        for c in range(2, cols + 2):
            book["Data", address(r, c)] = 10 * r + c
            book["Report", address(r, c)] = make(f"Data!{address(r, c)}")
    return book


def slip(book, cells, dr, dc, make=lambda ref: f"={ref}*1.1"):
    for r, c in cells:
        book["Report", address(r, c)] = make(f"Data!{address(r + dr, c + dc)}")
    return {("Report", address(r, c)) for r, c in cells}


def test_clean_mapping_has_no_findings():
    assert mapping.findings(linked()) == {}
    assert mapping.findings(linked(make=lambda ref: f"=B1+{ref}-Data!$A$1")) == {}


def test_column_slipped_onto_its_neighbour_is_found():
    book = linked()
    keys = slip(book, [(r, 3) for r in range(2, 8)], 0, 1)
    assert set(mapping.findings(book)) == keys


def test_row_slipped_inside_mixed_arithmetic_is_found():
    def make(ref):
        return f"=B1+{ref}*Rates!$B$2"

    book = linked(make=make)
    book["Rates", "B2"] = 0.2
    keys = slip(book, [(4, c) for c in range(2, 6)], 1, 0, make)
    assert set(mapping.findings(book)) == keys


def test_slip_along_a_framed_run_is_found():
    book = linked(rows=8)
    keys = slip(book, [(r, 3) for r in range(2, 10)], 1, 0)
    book["Data", "C10"] = 5  # the extra cell the slipped run now reads
    assert set(mapping.findings(book)) == keys


def test_single_cell_and_blank_targets_are_left_alone():
    book = linked()
    slip(book, [(3, 3)], 0, 1)
    assert mapping.findings(book) == {}
    book = linked()
    slip(book, [(r, 3) for r in range(2, 8)], 0, 1)
    for r in range(2, 8):
        del book["Data", address(r, 3)]
    assert mapping.findings(book) == {}


def test_periodic_blocks_lookups_and_subsets_are_valid():
    # Each quarter block skips a subtotal column on the source sheet.
    book = {}
    for r in range(2, 6):
        for c in range(2, 8):
            source = c + (c - 2) // 3
            book["Data", address(r, source)] = r * c
            book["Report", address(r, c)] = f"=Data!{address(r, source)}"
    assert mapping.findings(book) == {}
    # A fixed rate shared by every cell, and a subset of source rows.
    book = linked(make=lambda ref: f"={ref}*Rates!$C$3")
    book["Rates", "C3"] = 1.5
    for c in range(2, 6):
        del book["Report", address(4, c)]
    assert mapping.findings(book) == {}


def test_same_sheet_read_twice_does_not_look_shifted():
    book = linked(rows=7, make=lambda ref: f"={ref}")
    for r in range(2, 8):
        for c in range(2, 6):
            here, below = address(r, c), address(r + 1, c)
            book["Report", here] = f"=Data!{here}-Data!{below}"
    assert mapping.findings(book) == {}
